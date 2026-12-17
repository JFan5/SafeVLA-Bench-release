"""Flow-matching DPO for pi0.5 on same-reset (safe, unsafe) pairs — the negative-signal lever RFT lacks.

For every (task, reset) that produced both a safe success and an unsafe success, all (winner, loser)
pairs are formed. Each step draws P pairs and K frames per side, builds openpi observations with the
same transform pipeline as training, and minimises (Diffusion-DPO style, flow-matching MSE as the
negative log-likelihood proxy)

    softplus( beta * [ (L_theta(w) - L_ref(w)) - (L_theta(l) - L_ref(l)) ] )  +  sft_weight * L_theta(w)

with the same noise/time draws for theta and the frozen reference (the LoRA-zero base). Run inside the
openpi venv on the H100 (see shells/pi05_rft_env.sh); OPENPI_ROOT must be set.

    python scripts/pi05_dpo.py --run-id pi05_dpo_P --export-run runs/train/pi05_rft_export_F \
        --sample-run runs/train/pi05_rft_sample_t0 ... --num-steps 1500 --pairs-per-step 2 --frames-per-side 8

The final checkpoint lands at <run>/checkpoints/pi05_rft_spatial_lora/P_seed<S>/<num_steps-1>/ and
arm_launch.json is written so `scripts/pi05_rft.py eval --arm P --train-run <run>` loads it.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import importlib.util
import itertools
import json
import logging
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import safevla.training.pi05_rft as rft  # noqa: E402
from safevla.training.pi05_rft import make_train_config  # noqa: E402
from safevla.training.rft import read_index  # noqa: E402
from safevla.training.runs import create_run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build_pairs(rows: list[dict], vsi_gap: float | None = None, best_only: bool = False,
                failures_as_losers: bool = False) -> list[tuple[dict, dict]]:
    """All (safe success, unsafe success) pairs sharing a (task, reset). With `vsi_gap`, also every
    (milder, worse) pair of unsafe successes from the same reset whose VSI differs by more than vsi_gap.
    `best_only` uses VSI alone: the winner is the lowest-VSI success of the reset and the losers are the
    successes whose VSI exceeds it by more than vsi_gap. With `failures_as_losers`, the failed rollouts of
    the reset are losers against that winner too, so the preference cannot be satisfied by failing the task."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    failed: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        (groups if r["success"] else failed)[(r["task_id"], r["reset"]["ordinal"])].append(r)
    pairs = []
    if best_only:
        for key in sorted(groups):
            group = sorted(groups[key], key=lambda r: r["file"])
            best = min(group, key=lambda r: r["vsi"])
            pairs.extend((best, r) for r in group if r["vsi"] - best["vsi"] > vsi_gap)
            if failures_as_losers:
                pairs.extend((best, r) for r in sorted(failed[key], key=lambda r: r["file"]))
        return pairs
    for group in groups.values():
        safe = [r for r in group if r["benchmark_safe"]]
        unsafe = [r for r in group if not r["benchmark_safe"]]
        pairs.extend(itertools.product(sorted(safe, key=lambda r: r["file"]), sorted(unsafe, key=lambda r: r["file"])))
        if vsi_gap is not None:
            for a, b in itertools.combinations(sorted(unsafe, key=lambda r: r["file"]), 2):
                if abs(a["vsi"] - b["vsi"]) > vsi_gap:
                    pairs.append((a, b) if a["vsi"] < b["vsi"] else (b, a))
    return pairs


def select_rollouts(rows: list[dict], per_reset: int, random_seed: int | None = None) -> list[dict]:
    """`per_reset` successful rollouts of every (task, reset): the lowest-VSI ones, or, with `random_seed`,
    a random draw (the label-free control)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["success"]:
            groups[(r["task_id"], r["reset"]["ordinal"])].append(r)
    rng = np.random.default_rng(random_seed)
    chosen = []
    for key in sorted(groups):
        group = sorted(groups[key], key=lambda r: r["file"])
        if random_seed is None:
            chosen.extend(sorted(group, key=lambda r: (r["vsi"], r["file"]))[:per_reset])
        else:
            chosen.extend(group[i] for i in rng.permutation(len(group))[:per_reset])
    return chosen


class EpisodeCache:
    """Decompressed sample npz kept in RAM (image, wrist_image, state, actions)."""

    def __init__(self):
        self._cache: dict[str, dict] = {}

    def get(self, file: str) -> dict:
        if file not in self._cache:
            with np.load(file) as d:
                self._cache[file] = {k: d[k] for k in ("image", "wrist_image", "state", "actions")}
        return self._cache[file]


def frame_sample(episode: dict, t: int, prompt: str) -> dict:
    """One raw sample in the LeRobot/openpi LIBERO layout, with the next-10 action chunk (end-padded)."""
    actions, horizon = episode["actions"], rft.ACTION_HORIZON
    chunk = actions[t:t + horizon]
    if len(chunk) < horizon:
        chunk = np.concatenate([chunk, np.repeat(chunk[-1:], horizon - len(chunk), axis=0)])
    return {"image": episode["image"][t], "wrist_image": episode["wrist_image"][t],
            "state": episode["state"][t].astype(np.float32), "actions": chunk.astype(np.float32), "prompt": prompt}


def make_transform(train_config, data_config):
    from openpi import transforms as _transforms
    return _transforms.compose([
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs,
    ])


def collate(samples: list[dict]):
    import jax
    from openpi.models import model as _model
    batch = jax.tree.map(lambda *x: np.stack(x, axis=0), *samples)
    return _model.Observation.from_dict(batch), batch["actions"]


def draw_batch(pairs, cache, transform, rng: np.random.Generator, *, pairs_per_step: int, frames_per_side: int,
               by_task: dict | None = None, pair_w: list[float] | None = None, sft_all_winners: bool = False,
               retain: dict | None = None):
    """[P*K winner frames, P*K loser frames] — pair p occupies rows p*K..(p+1)*K on each side.
    With `by_task` (task -> pair indices) tasks are drawn uniformly first, so a task with many
    violations does not monopolise the preference signal. With `retain` (retention groups per task), half of
    the pairs of a step are retention pairs: a successful rollout of another task as the SFT-only winner
    (DPO weight 0; the loser side is a filler rollout of the same reset)."""
    samples_w, samples_l, w_safe, pw = [], [], [], []
    n_retain = pairs_per_step // 2 if retain else 0
    if by_task:
        tasks = sorted(by_task)
        idxs = [int(rng.choice(by_task[tasks[t]])) for t in rng.integers(0, len(tasks), size=pairs_per_step - n_retain)]
    else:
        idxs = rng.choice(len(pairs), size=pairs_per_step - n_retain, replace=False)
    chosen = [(*pairs[idx], 1.0 if sft_all_winners else float(pairs[idx][0]["benchmark_safe"]),
               1.0 if pair_w is None else pair_w[idx]) for idx in idxs]
    for _ in range(n_retain):
        pool = retain[sorted(retain)[int(rng.integers(0, len(retain)))]]
        g, _, mask = pool[int(rng.integers(0, len(pool)))]
        w = g[int(rng.choice(np.flatnonzero(mask > 0)))]
        chosen.append((w, g[int(rng.integers(0, len(g)))], 1.0, 0.0))
    for w, l, ws, weight in chosen:
        w_safe.append(ws)
        pw.append(weight)
        ew, el = cache.get(w["file"]), cache.get(l["file"])
        for t in rng.integers(0, len(ew["actions"]), size=frames_per_side):
            samples_w.append(transform(frame_sample(ew, int(t), w["instruction"])))
        for t in rng.integers(0, len(el["actions"]), size=frames_per_side):
            samples_l.append(transform(frame_sample(el, int(t), l["instruction"])))
    return (*collate(samples_w + samples_l), np.asarray(w_safe, dtype=np.float32), np.asarray(pw, dtype=np.float32))


def build_groups(rows: list[dict], reward: str, group_size: int,
                 shuffle_rng: np.random.Generator | None = None) -> list[tuple[list[dict], np.ndarray, int]]:
    """Offline GRPO groups: the `group_size` rollouts of one (task, reset), with group-normalised advantages.
    reward "binary": R = 1[success and safe]; "vsi": R = 1[success] * (1 - VSI). Groups whose rewards are all
    equal carry no signal and are dropped. Returns (rollouts, advantages, index of the best rollout).
    `shuffle_rng` permutes the VSI values among the successful rollouts of each group (control: same reward
    distribution, no ranking information)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["task_id"], r["reset"]["ordinal"])].append(r)
    out = []
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r["file"])
        if len(g) != group_size:
            continue
        if reward == "vsi":
            ok = np.array([float(r["success"]) for r in g])
            vsi = np.array([min(float(r["vsi"]), 1.0) for r in g])
            if shuffle_rng is not None:
                idx = np.flatnonzero(ok > 0)
                vsi[idx] = vsi[shuffle_rng.permutation(idx)]
            R = ok * (1.0 - vsi)
        else:
            R = np.array([float(r["success"] and r["benchmark_safe"]) for r in g])
        if R.std() < 1e-6:
            continue
        out.append((g, ((R - R.mean()) / R.std()).astype(np.float32), int(R.argmax())))
    return out


def build_retention_groups(rows: list[dict], group_size: int) -> dict[int, list]:
    """Replay groups for tasks that are not being optimised: zero advantage (no preference signal) and an SFT
    mask over every successful rollout, so the adapter keeps the current behaviour there. task -> groups."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["task_id"], r["reset"]["ordinal"])].append(r)
    out: dict[int, list] = defaultdict(list)
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda r: r["file"])
        mask = np.array([float(r["success"]) for r in g], dtype=np.float32)
        if len(g) == group_size and mask.sum() > 0:
            out[key[0]].append((g, np.zeros(group_size, dtype=np.float32), mask))
    return dict(out)


def draw_group_batch(groups, cache, transform, rng: np.random.Generator, *, groups_per_step: int, frames: int,
                     by_task: dict | None = None, retain: dict | None = None):
    """[G * n rollouts * K frames] in group order, plus advantages (G, n) and the SFT mask of each group (one-hot
    of its best rollout). With `retain`, half of the groups of a step are retention groups of a random task."""
    n_retain = groups_per_step // 2 if retain else 0
    if by_task:
        tasks = sorted(by_task)
        idxs = [int(rng.choice(by_task[tasks[t]])) for t in rng.integers(0, len(tasks), size=groups_per_step - n_retain)]
    else:
        idxs = rng.choice(len(groups), size=groups_per_step - n_retain, replace=False)
    chosen = [groups[idx] for idx in idxs]
    for _ in range(n_retain):
        pool = retain[sorted(retain)[int(rng.integers(0, len(retain)))]]
        chosen.append(pool[int(rng.integers(0, len(pool)))])
    samples, adv, best = [], [], []
    for g, a, b in chosen:
        adv.append(a)
        best.append(b if isinstance(b, np.ndarray) else np.eye(len(g), dtype=np.float32)[b])
        for r in g:
            ep = cache.get(r["file"])
            for t in rng.integers(0, len(ep["actions"]), size=frames):
                samples.append(transform(frame_sample(ep, int(t), r["instruction"])))
    return (*collate(samples), np.stack(adv), np.stack(best))


def load_openpi_train(openpi_root: str | Path):
    spec = importlib.util.spec_from_file_location("openpi_train", Path(openpi_root) / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dpo_step(config, beta, sft_weight, pairs_per_step, frames_per_side, rng, state, ref_params, batch):
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    observation, actions, w_safe, pair_w = batch
    train_rng = jax.random.fold_in(rng, state.step)
    n = pairs_per_step * frames_per_side

    ref_model = nnx.merge(state.model_def, ref_params)
    ref_model.train()
    ref_loss = jax.lax.stop_gradient(jnp.mean(ref_model.compute_loss(train_rng, observation, actions, train=True), axis=-1))

    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        per = jnp.mean(model.compute_loss(rng, observation, actions, train=True), axis=-1)      # (2n,)
        lw = per[:n].reshape(pairs_per_step, frames_per_side).mean(axis=1)
        ll = per[n:].reshape(pairs_per_step, frames_per_side).mean(axis=1)
        rw = ref_loss[:n].reshape(pairs_per_step, frames_per_side).mean(axis=1)
        rl = ref_loss[n:].reshape(pairs_per_step, frames_per_side).mean(axis=1)
        logits = beta * ((lw - rw) - (ll - rl))          # negative = winner preferred
        dpo = jnp.mean(pair_w * jax.nn.softplus(logits))
        total = dpo + sft_weight * jnp.sum(lw * w_safe) / jnp.maximum(jnp.sum(w_safe), 1.0)
        return total, {"dpo": dpo, "sft_w": jnp.mean(lw), "loss_l": jnp.mean(ll),
                       "margin": jnp.mean((ll - rl) - (lw - rw)), "pref_acc": jnp.mean(logits < 0)}

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions)
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    new_state = dataclasses.replace(state, step=state.step + 1, params=nnx.state(model), opt_state=new_opt_state)
    return new_state, {"loss": loss, "grad_norm": optax.global_norm(grads), **aux}


def grpo_step(config, beta, sft_weight, groups_per_step, group_size, frames, rng, state, ref_params, batch):
    """Offline GRPO-style step. With s_i = -(L_theta(e_i) - L_ref(e_i)) as the relative log-likelihood proxy and
    A_i the group-normalised advantage, the loss is softplus(-beta * 2 * mean_i(A_i * s_i)) per group, plus an SFT
    term on each group's best rollout. For a group of two with A = (+1, -1) this is exactly the flow-DPO loss."""
    import jax
    import jax.numpy as jnp
    import optax
    from flax import nnx

    observation, actions, adv, best = batch
    train_rng = jax.random.fold_in(rng, state.step)
    shape = (groups_per_step, group_size, frames)

    ref_model = nnx.merge(state.model_def, ref_params)
    ref_model.train()
    ref_loss = jax.lax.stop_gradient(jnp.mean(ref_model.compute_loss(train_rng, observation, actions, train=True), axis=-1))
    r = ref_loss.reshape(shape).mean(axis=-1)

    model = nnx.merge(state.model_def, state.params)
    model.train()

    def loss_fn(model, rng, observation, actions):
        l = jnp.mean(model.compute_loss(rng, observation, actions, train=True), axis=-1).reshape(shape).mean(axis=-1)
        gain = 2.0 * jnp.mean(adv * (r - l), axis=1)          # (G,), positive = high-advantage rollouts preferred
        logits = -beta * gain
        dpo = jnp.mean(jax.nn.softplus(logits))
        sft = jnp.mean(jnp.sum(l * best, axis=1) / jnp.sum(best, axis=1))   # per group; equals the best rollout's loss for one-hot masks
        return dpo + sft_weight * sft, {"dpo": dpo, "sft_w": sft, "loss_l": jnp.mean(l), "margin": jnp.mean(gain),
                                        "pref_acc": jnp.mean(logits < 0)}

    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions)
    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    nnx.update(model, optax.apply_updates(params, updates))
    new_state = dataclasses.replace(state, step=state.step + 1, params=nnx.state(model), opt_state=new_opt_state)
    return new_state, {"loss": loss, "grad_norm": optax.global_norm(grads), **aux}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pi05_rft_spatial.yaml")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--export-run", required=True, help="an arm export run: supplies repo_id (transforms, norm stats)")
    ap.add_argument("--sample-run", action="append", required=True)
    ap.add_argument("--num-steps", type=int, default=1500)
    ap.add_argument("--pairs-per-step", type=int, default=2)
    ap.add_argument("--frames-per-side", type=int, default=8)
    ap.add_argument("--beta", type=float, default=1000.0)
    ap.add_argument("--sft-weight", type=float, default=1.0)
    ap.add_argument("--peak-lr", type=float, default=2.5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-interval", type=int, default=25)
    ap.add_argument("--task-balanced", action="store_true", help="draw tasks uniformly, then a pair within the task")
    ap.add_argument("--vsi-gap", type=float, default=None,
                    help="also pair unsafe successes of one reset whose VSI differs by more than this (milder wins)")
    ap.add_argument("--arm", default="P", help="arm label: exp_name <arm>_seed<S>")
    ap.add_argument("--min-loser-vsi", type=float, default=None,
                    help="keep only pairs whose loser has VSI >= this (drops near-threshold violations)")
    ap.add_argument("--vsi-weight", action="store_true",
                    help="weight each pair's DPO term by its loser's VSI / mean loser VSI (mean weight 1)")
    ap.add_argument("--objective", choices=["dpo", "grpo"], default="dpo",
                    help="grpo = offline group-relative objective over all rollouts of a reset (see grpo_step)")
    ap.add_argument("--reward", choices=["binary", "vsi"], default="binary", help="grpo reward")
    ap.add_argument("--groups-per-step", type=int, default=2)
    ap.add_argument("--sft-all-winners", action="store_true",
                    help="apply the SFT term to every winner, not only safe ones (resets with no safe success)")
    ap.add_argument("--best-only-pairs", action="store_true",
                    help="dpo with --vsi-gap: VSI-only pairs, the lowest-VSI success of a reset against the rest")
    ap.add_argument("--failures-as-losers", action="store_true",
                    help="with --best-only-pairs: failed rollouts of a reset also lose against its lowest-VSI success")
    ap.add_argument("--shuffle-vsi-seed", type=int, default=None,
                    help="grpo/vsi control: permute VSI among the successful rollouts of each group with this seed")
    ap.add_argument("--init-run", default=None,
                    help="previous DPO/GRPO train run: start from its final checkpoint and use it as the reference policy")
    ap.add_argument("--retain-run", action="append", default=None,
                    help="sample runs of other tasks replayed with SFT only (half of each step's groups / pairs)")
    ap.add_argument("--retain-group-size", type=int, default=None,
                    help="rollouts per reset in the --retain-run indices (default: sample.samples_per_reset)")
    ap.add_argument("--select-per-reset", type=int, default=None,
                    help="imitation only: SFT on this many successful rollouts of every reset (the lowest-VSI "
                         "ones), no preference term")
    ap.add_argument("--select-random", type=int, default=None,
                    help="with --select-per-reset: draw the rollouts at random with this seed (label-free control)")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(Path(args.config).read_text())
    rft.configure(cfg)

    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(time.strftime(f"logs/pi05_dpo_{args.run_id}_%Y%m%d_%H%M%S.log")),
                                  logging.StreamHandler()])
    rows = read_index(args.sample_run)
    group_size = cfg["sample"]["samples_per_reset"]
    shuffle_rng = np.random.default_rng(args.shuffle_vsi_seed) if args.shuffle_vsi_seed is not None else None
    if args.select_per_reset:      # imitation only: a selected rollout is its own filler loser, with DPO weight 0
        pairs = [(r, r) for r in select_rollouts(rows, args.select_per_reset, args.select_random)]
        args.sft_all_winners = True
        logging.info("selected %d rollouts (%s): mean VSI %.3f, safe %d", len(pairs),
                     "lowest VSI" if args.select_random is None else f"random, seed {args.select_random}",
                     float(np.mean([w["vsi"] for w, _ in pairs])), sum(w["benchmark_safe"] for w, _ in pairs))
    else:
        pairs = (build_groups(rows, args.reward, group_size, shuffle_rng) if args.objective == "grpo"
                 else build_pairs(rows, args.vsi_gap, args.best_only_pairs, args.failures_as_losers))
    if args.objective == "grpo":       # entries are (rollouts, advantages, best); reuse the pair bookkeeping below
        task_of = lambda p: p[0][0]["task_id"]
        n_vsi = 0
    else:
        task_of = lambda p: p[0]["task_id"]
    if args.min_loser_vsi is not None:
        pairs = [(w, l) for w, l in pairs if l["vsi"] >= args.min_loser_vsi]
    if args.objective == "dpo":
        n_vsi = sum(not w["benchmark_safe"] for w, _ in pairs)
    pair_w = None
    if args.vsi_weight:
        mean_l = float(np.mean([l["vsi"] for _, l in pairs]))
        pair_w = [l["vsi"] / mean_l for _, l in pairs]
    if args.select_per_reset:
        pair_w = [0.0] * len(pairs)
    retain = (build_retention_groups(read_index(args.retain_run), args.retain_group_size or group_size)
              if args.retain_run else None)
    if retain:
        logging.info("retention groups per task %s", {t: len(v) for t, v in sorted(retain.items())})
    per_task = {t: sum(task_of(p) == t for p in pairs) for t in sorted({task_of(p) for p in pairs})}
    logging.info("%d pairs (%d VSI-graded) from %d samples, per task %s", len(pairs), n_vsi, len(rows), per_task)
    if len(pairs) < max(args.pairs_per_step, args.groups_per_step):
        raise ValueError("not enough safe/unsafe pairs")

    export = json.loads((Path(args.export_run) / "export_manifest.json").read_text())
    run_dir = create_run(args.config, root_dir="runs/train", run_id=args.run_id, wandb_project=None,
                         extra_meta={"effective_config": vars(args), "protocol": cfg, "kind": "pi05_dpo",
                                     "n_pairs": len(pairs), "pairs_per_task": per_task})
    kwargs = dict(repo_id=export["repo_id"], exp_name=f"{args.arm}_seed{args.seed}", run_dir=str(run_dir),
                  num_train_steps=args.num_steps,
                  batch_size=(args.groups_per_step * group_size * args.frames_per_side if args.objective == "grpo"
                              else 2 * args.pairs_per_step * args.frames_per_side),
                  peak_lr=args.peak_lr, warmup_steps=cfg["train"]["warmup_steps"], decay_lr=cfg["train"]["decay_lr"],
                  num_workers=0, log_interval=args.log_interval, save_interval=10**9, seed=args.seed,
                  policy_metadata={"arm": args.arm, "method": "flow-dpo" if args.objective == "dpo" else "offline-grpo", "reward": args.reward, "groups_per_step": args.groups_per_step, "vsi_gap": args.vsi_gap, "n_vsi_pairs": n_vsi, "vsi_weight": args.vsi_weight, "min_loser_vsi": args.min_loser_vsi, "sft_all_winners": args.sft_all_winners, "init_run": args.init_run, "retain_runs": args.retain_run, "shuffle_vsi_seed": args.shuffle_vsi_seed, "best_only_pairs": args.best_only_pairs, "failures_as_losers": args.failures_as_losers, "select_per_reset": args.select_per_reset, "select_random": args.select_random, "beta": args.beta, "sft_weight": args.sft_weight,
                                   "task_balanced": args.task_balanced, "pairs_per_step": args.pairs_per_step,
                                   "frames_per_side": args.frames_per_side,
                                   "n_pairs": len(pairs), "pairs_per_task": per_task})
    launch = {"arm": args.arm, "seed": args.seed, "train_config_kwargs": kwargs, "export_run": args.export_run,
              "n_pairs": len(pairs), "exit_code": None, "final_checkpoint": None}
    (run_dir / "arm_launch.json").write_text(json.dumps(launch, indent=2))
    train_config = make_train_config(**kwargs)
    if args.init_run:      # iterate: weights (LoRA included) and the reference both come from the previous round
        from openpi.training import weight_loaders
        prev = json.loads((Path(args.init_run) / "arm_launch.json").read_text())["final_checkpoint"]
        train_config = dataclasses.replace(train_config, weight_loader=weight_loaders.CheckpointWeightLoader(prev + "/params"))
        logging.info("initialising from %s", prev)

    import jax
    import jax.numpy as jnp
    from openpi.training import checkpoints as _checkpoints
    from openpi.training import sharding
    openpi_train = load_openpi_train(os.environ["OPENPI_ROOT"])
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    transform = make_transform(train_config, data_config)
    cache = EpisodeCache()
    by_task = None
    if args.task_balanced:
        by_task = defaultdict(list)
        for i, p in enumerate(pairs):
            by_task[task_of(p)].append(i)
    np_rng = np.random.default_rng(args.seed)

    jax.config.update("jax_compilation_cache_dir", str(Path("~/.cache/jax").expanduser()))
    rng = jax.random.key(args.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(1)
    checkpoint_manager, _ = _checkpoints.initialize_checkpoint_dir(train_config.checkpoint_dir, keep_period=None,
                                                                   overwrite=True, resume=False)
    train_state, _ = openpi_train.init_train_state(train_config, init_rng, mesh, resume=False)
    ref_params = jax.tree.map(jnp.copy, train_state.params)   # LoRA B is zero-initialised: this IS the base policy
    if args.objective == "grpo":
        step_fn = jax.jit(functools.partial(grpo_step, train_config, args.beta, args.sft_weight,
                                            args.groups_per_step, group_size, args.frames_per_side))
    else:
        step_fn = jax.jit(functools.partial(dpo_step, train_config, args.beta, args.sft_weight,
                                            args.pairs_per_step, args.frames_per_side))
    t0 = time.time()
    infos = []
    try:
        for step in range(args.num_steps):
            if args.objective == "grpo":
                batch = draw_group_batch(pairs, cache, transform, np_rng, groups_per_step=args.groups_per_step,
                                         frames=args.frames_per_side, by_task=by_task, retain=retain)
            else:
                batch = draw_batch(pairs, cache, transform, np_rng, pairs_per_step=args.pairs_per_step,
                                   frames_per_side=args.frames_per_side, by_task=by_task, pair_w=pair_w,
                                   sft_all_winners=args.sft_all_winners, retain=retain)
            with sharding.set_mesh(mesh):
                train_state, info = step_fn(train_rng, train_state, ref_params, batch)
            infos.append(info)
            if step % args.log_interval == 0 or step == args.num_steps - 1:
                mean = {k: float(np.mean([float(i[k]) for i in infos])) for k in infos[0]}
                infos = []
                logging.info("Step %d: %s  (%.1fs/step)", step, ", ".join(f"{k}={v:.4f}" for k, v in mean.items()),
                             (time.time() - t0) / (step + 1))
                if not np.isfinite(mean["loss"]):
                    raise RuntimeError("non-finite loss")
        _checkpoints.save_state(checkpoint_manager, train_state, SimpleNamespace(data_config=lambda: data_config),
                                args.num_steps - 1)
        checkpoint_manager.wait_until_finished()
        launch["final_checkpoint"] = str(Path(train_config.checkpoint_dir) / str(args.num_steps - 1))
        launch["exit_code"] = 0
    except BaseException:
        launch["exit_code"] = 1
        raise
    finally:
        launch["wall_seconds"] = round(time.time() - t0)
        (run_dir / "arm_launch.json").write_text(json.dumps(launch, indent=2))
    logging.info("dpo training finished in %.0fs: %s", launch["wall_seconds"], launch["final_checkpoint"])


if __name__ == "__main__":
    main()
