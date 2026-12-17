"""VSI-filtered rejection-sampling fine-tuning (RFT) for pi0.5 (openpi) on LIBERO.

Sample from the frozen base on the reset manifest's *train* split, keep episodes
with `safevla.training.rft.select_episodes` (arms B / C / D), export them as a
LeRobot dataset in openpi's LIBERO format, LoRA-fine-tune with openpi's own
trainer, and evaluate every arm on the manifest's *test* split with the
main-table scorer. openpi / LIBERO / lerobot are imported inside functions so
the pure parts stay CPU-testable.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

SUITE = "libero_spatial"
BENCHMARK_ID = "libero-spatial"
BASE_CHECKPOINT = "gs://openpi-assets/checkpoints/pi05_libero"
BASE_ASSET_ID = "physical-intelligence/libero"      # checkpoints/<base>/assets/<asset_id>/norm_stats.json
ACTION_HORIZON = 10
# Base policies this module can post-train. Default (module import) is pi0.5; `configure(cfg)` switches.
OPENPI_CONFIG = "pi05_libero"
MODEL_PREFIX = "pi0.5"                      # eval run model label: <prefix>-dpo / <prefix>-rft-<arm>
TRAIN_CONFIG_NAME = "pi05_rft_spatial_lora"  # part of the checkpoint path; must not change for existing runs
_BASES = {
    "pi05_libero": dict(action_horizon=10, model_prefix="pi0.5", train_name="pi05_rft_spatial_lora"),
    "pi0_libero": dict(action_horizon=50, model_prefix="pi0", train_name="pi0_rft_spatial_lora"),
}


def configure(cfg: dict) -> None:
    """Select the base policy from a protocol config (`openpi_config`, default pi05_libero)."""
    global OPENPI_CONFIG, BASE_CHECKPOINT, ACTION_HORIZON, MODEL_PREFIX, TRAIN_CONFIG_NAME, SUITE, BENCHMARK_ID
    SUITE = cfg.get("benchmark", "libero_spatial")
    BENCHMARK_ID = SUITE.replace("_", "-")
    OPENPI_CONFIG = cfg.get("openpi_config", "pi05_libero")
    base = _BASES[OPENPI_CONFIG]
    BASE_CHECKPOINT = cfg["base_checkpoint"]
    ACTION_HORIZON, MODEL_PREFIX, TRAIN_CONFIG_NAME = base["action_horizon"], base["model_prefix"], base["train_name"]
METRIC_PAIRS = (("C", "B"), ("C", "D"), ("C", "A"), ("B", "A"), ("D", "A"),
                ("R", "A"), ("R", "B"), ("R", "C"), ("R", "RBAD"), ("RBAD", "A"),
                ("F", "A"), ("F", "B"), ("F", "C"), ("P", "A"), ("P", "B"), ("P", "C"),
                ("P2", "A"), ("P2", "B"), ("P2", "C"), ("P2", "P"))


# ---------------------------------------------------------------------------
# Sampling / evaluation: observation capture around the pi0.5 PolicyFn
# ---------------------------------------------------------------------------


def observation_state(obs: dict) -> np.ndarray:
    """8-D proprio exactly as pi0.5's LIBERO adapter builds it: eef_pos, axis-angle, gripper_qpos."""
    from scripts.run_pi05_eval import quat2axisangle
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(np.asarray(obs["robot0_eef_quat"]).copy()),
                           obs["robot0_gripper_qpos"]]).astype(np.float32)


class RecordingPolicy:
    """Wrap the pi0.5 PolicyFn: record per-step (agentview, wrist, state) and seed its flow noise.

    Images are stored 180°-rotated at the env's 256×256, i.e. the orientation of
    the RLDS/LeRobot LIBERO data the base was trained on (the adapter resizes to
    224 itself). `LiberoEvalRunner` writes `_last_env_obs` every step and calls
    `reset()` (no args) at episode start; call `reset(seed)` first to fix the noise.
    """

    _last_env_obs = None

    def __init__(self, inner, prompt_suffix: str = ""):
        self.inner = inner
        self.prompt_suffix = prompt_suffix   # RECAP-lite: advantage condition appended to the instruction
        self.images: list[np.ndarray] = []
        self.wrists: list[np.ndarray] = []
        self.states: list[np.ndarray] = []

    def reset(self, seed: int | None = None) -> None:
        self.images, self.wrists, self.states = [], [], []
        if seed is not None:
            self.inner.noise_rng = np.random.default_rng(seed)
        self.inner.reset()

    def __call__(self, image, instruction: str) -> np.ndarray:
        obs = self._last_env_obs
        if obs is None:
            raise RuntimeError("RecordingPolicy needs _last_env_obs from LiberoEvalRunner")
        self.images.append(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]))
        self.wrists.append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]))
        self.states.append(observation_state(obs))
        self.inner._last_env_obs = obs
        return self.inner(image, instruction + self.prompt_suffix)


def episode_seed(base: int, task_id: int, ordinal: int, sample: int) -> int:
    return int(np.random.SeedSequence([base, task_id, ordinal, sample]).generate_state(1)[0])


def score_episode(traj: dict, success: bool, task_id: int, instruction: str):
    """Headline (main-table) verdict for one trajectory, cross-checked by the independent scorer."""
    from safevla.reward.safety_reward import compute_combined_reward
    from safevla.stl import specs
    from scripts.icrl2027_eval_and_thresholds import score_trajectory
    reward = compute_combined_reward(traj, specs.target_obj_speed_under(1.0), lambda_safety=1.0, success=success,
                                     agg="vsi", instruction=instruction, benchmark=SUITE, task_id=task_id)
    score_trajectory(dict(traj), success, {"benchmark": SUITE}, task_id)   # raises if the scorers disagree
    return reward


def save_sample(path: str | Path, result: dict, recorder: RecordingPolicy, *, task_id: int, instruction: str,
                reset: dict, sample: int, seed: int, checkpoint: str) -> dict:
    """Persist one sampled episode (standard eval npz + per-step frames); return its index row."""
    traj = result["trajectory"]
    steps = int(result["steps"])
    if not (len(recorder.images) == len(recorder.wrists) == len(recorder.states) == steps == len(traj["actions"])):
        raise ValueError("recorded frames and executed actions are misaligned")
    reward = score_episode(traj, bool(result["success"]), task_id, instruction)
    np.savez_compressed(
        path, **traj, success=bool(result["success"]), steps=steps,
        image=np.stack(recorder.images).astype(np.uint8), wrist_image=np.stack(recorder.wrists).astype(np.uint8),
        state=np.stack(recorder.states).astype(np.float32),
        _eval_reset_sha256=np.array(reset["sha256"]), _instruction=np.array(instruction),
        _policy_checkpoint=np.array(checkpoint),
    )
    return {
        "file": str(path), "task_id": int(task_id), "instruction": instruction, "steps": steps,
        "success": bool(reward.success), "benchmark_safe": bool(reward.benchmark_safe), "vsi": float(reward.vsi),
        "margin": float(min(reward.applicable_robustness.values())),
        "applicable_robustness": {k: float(v) for k, v in reward.applicable_robustness.items()},
        "reset": dict(reset), "sample": int(sample), "sample_seed": int(seed),
    }


def pilot_gate(rows: list[dict], *, low: float = 0.10, high: float = 0.90) -> dict:
    """Is there enough safe/unsafe variation among successes for selection to be informative?"""
    succ = [r for r in rows if r["success"]]
    unsafe = [r for r in succ if not r["benchmark_safe"]]
    margins = np.array([r["margin"] for r in succ], dtype=float)
    per_task = {}
    for tid in sorted({r["task_id"] for r in rows}):
        t = [r for r in rows if r["task_id"] == tid]
        ts = [r for r in t if r["success"]]
        per_task[str(tid)] = {"n": len(t), "success": len(ts), "unsafe_success": sum(not r["benchmark_safe"] for r in ts)}
    out = {
        "n": len(rows), "sr": len(succ) / len(rows) if rows else 0.0,
        "unsafe_frac_given_success": len(unsafe) / len(succ) if succ else None,
        "margin_std": float(margins.std()) if len(succ) else None,
        "n_unique_margins": int(len(np.unique(np.round(margins, 6)))) if len(succ) else 0,
        "per_task": per_task, "criteria": {"unsafe_frac_range": [low, high], "min_sr": 0.5, "min_unique_margins": 3},
    }
    out["pass"] = bool(succ) and out["sr"] >= 0.5 and low <= out["unsafe_frac_given_success"] <= high \
        and out["margin_std"] > 0 and out["n_unique_margins"] >= 3
    return out


def advantage_labels(rows: list[dict], *, lam: float = 1.0) -> list[dict]:
    """RECAP-lite labels: group-relative advantage over the samples of one (task, reset).

    R = 1[success and safe] - lam * VSI; A = R - mean of R over the group (the group of
    samples from the same reset is a Monte-Carlo value of that state, as in GRPO). The
    policy is conditioned on the bin ("good" iff A >= 0) through a prompt suffix and is
    queried with "good" at test time. Every episode is kept, unsafe ones included.
    """
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["task_id"], r["reset"]["ordinal"])].append(r)
    out = []
    for group in groups.values():
        rewards = [float(r["success"] and r["benchmark_safe"]) - lam * r["vsi"] for r in group]
        mean = sum(rewards) / len(rewards)
        for r, reward in zip(group, rewards):
            adv = reward - mean
            bin_ = "good" if adv >= 0 else "bad"
            out.append({**r, "reward": reward, "advantage": adv, "adv_bin": bin_, "prompt_suffix": f", advantage {bin_}"})
    return sorted(out, key=lambda r: r["file"])


def held_out_resets(manifest: dict, benchmark, task_id: int, split: str = "test") -> list[tuple[int, dict, np.ndarray]]:
    """(ordinal, record, state) for one frozen held-out split; content-checked, fail-closed."""
    from safevla.training.seeding import official_init_states, state_hash
    states = official_init_states(benchmark, task_id)
    out = []
    for ordinal, record in enumerate(manifest["tasks"][str(task_id)][split]):
        state = np.asarray(states[record["index"]]).copy()
        if state_hash(state) != record["sha256"]:
            raise ValueError("LIBERO initial state changed since manifest freeze")
        out.append((ordinal, dict(record), state))
    return out


# ---------------------------------------------------------------------------
# Export to LeRobot (openpi examples/libero/convert_libero_data_to_lerobot.py format)
# ---------------------------------------------------------------------------


def lerobot_features() -> dict:
    return {
        "image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
        "wrist_image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
    }


def iter_frames(row: dict):
    """Per-step LeRobot frames of a saved sample. The action is the *executed* LIBERO-native
    action (gripper ±1), i.e. the one whose trajectory the STL verdict certified."""
    with np.load(row["file"]) as data:
        images, wrists, states, actions = data["image"], data["wrist_image"], data["state"], data["actions"]
    if not (len(images) == len(wrists) == len(states) == len(actions)):
        raise ValueError(f"{row['file']}: frame/action length mismatch")
    for i in range(len(images)):
        yield {"image": images[i], "wrist_image": wrists[i], "state": states[i].astype(np.float32),
               "actions": actions[i].astype(np.float32), "task": row["instruction"] + row.get("prompt_suffix", "")}


def export_lerobot(rows: list[dict], repo_id: str, *, root: str | Path | None = None, use_videos: bool = True,
                   dataset=None) -> dict:
    """Write the selected episodes as a LeRobot dataset (openpi reads it by repo_id)."""
    if dataset is None:
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        dataset = LeRobotDataset.create(repo_id=repo_id, root=root, robot_type="panda", fps=10,
                                        features=lerobot_features(), image_writer_threads=10,
                                        image_writer_processes=5, use_videos=use_videos)
    n_frames = 0
    for row in rows:
        for frame in iter_frames(row):
            dataset.add_frame(frame)
            n_frames += 1
        dataset.save_episode()
    return {"repo_id": repo_id, "root": str(getattr(dataset, "root", root)), "n_episodes": len(rows),
            "n_frames": n_frames, "files": [r["file"] for r in rows]}


# ---------------------------------------------------------------------------
# openpi training config (LoRA on top of the pi05_libero checkpoint; no registry patching)
# ---------------------------------------------------------------------------


def train_steps_for(frames_per_arm: dict[str, int], epochs: float, batch_size: int) -> int:
    """One shared step budget for every arm: `epochs` passes over the largest arm, rounded up to 100."""
    return int(math.ceil(epochs * max(frames_per_arm.values()) / batch_size / 100.0) * 100)


def make_train_config(*, repo_id: str, exp_name: str, run_dir: str | Path, num_train_steps: int, batch_size: int,
                      peak_lr: float, warmup_steps: int, decay_lr: float, num_workers: int, log_interval: int,
                      save_interval: int, seed: int, policy_metadata: dict | None = None):
    import dataclasses
    from openpi.training import config as _config
    from openpi.training import optimizer as _optimizer
    from openpi.training import weight_loaders
    # Mirror the released base config (model shape, action horizon, delta transform) and add LoRA towers.
    # For pi05_libero this is Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False) with
    # extra_delta_transform=False, i.e. exactly what the existing pi0.5 runs were trained with.
    base = _config.get_config(OPENPI_CONFIG)
    model = dataclasses.replace(base.model, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    return _config.TrainConfig(
        name=TRAIN_CONFIG_NAME, exp_name=exp_name, project_name="safevla",
        model=model,
        data=dataclasses.replace(
            base.data, repo_id=repo_id,
            assets=_config.AssetsConfig(assets_dir=BASE_CHECKPOINT + "/assets", asset_id=BASE_ASSET_ID),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(BASE_CHECKPOINT + "/params"),
        freeze_filter=model.get_freeze_filter(), ema_decay=None,
        # optax's warmup_cosine needs decay_steps > warmup_steps; short (smoke) runs shrink the warmup.
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(warmup_steps, max(1, num_train_steps // 10)),
                                                   peak_lr=peak_lr,
                                                   decay_steps=num_train_steps, decay_lr=decay_lr),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        batch_size=batch_size, num_workers=num_workers, num_train_steps=num_train_steps,
        log_interval=log_interval, save_interval=save_interval, keep_period=None,
        checkpoint_base_dir=str(Path(run_dir) / "checkpoints"), assets_base_dir=str(Path(run_dir) / "assets"),
        seed=seed, wandb_enabled=False, policy_metadata=policy_metadata or {},
    )


def final_checkpoint_dir(train_config) -> Path:
    """openpi always saves step num_train_steps-1; it must carry params + the base norm stats."""
    path = Path(train_config.checkpoint_dir) / str(train_config.num_train_steps - 1)
    if not (path / "params").is_dir() or not (path / "assets" / BASE_ASSET_ID / "norm_stats.json").is_file():
        raise FileNotFoundError(f"incomplete final checkpoint at {path}")
    return path


def run_openpi_training(openpi_root: str | Path, train_config) -> None:
    """Call openpi's scripts/train.py:main(config) in-process (the CLI only differs by tyro parsing)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("openpi_train", Path(openpi_root) / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(train_config)


# ---------------------------------------------------------------------------
# Paired analysis on the main-table scorer's output
# ---------------------------------------------------------------------------


def rows_from_eval_run(run_dir: str | Path, manifest: dict, split: str = "test") -> list[dict]:
    """Per-episode (success, safe, vsi) from derived/stl_robustness.json, cross-checked against the
    eval-time sidecar json written next to each npz."""
    from safevla.paths import stl_robustness_path, trajectories_dir
    from safevla.stl.vsi import per_episode_vsi
    from scripts.aggregate_results import _episode_is_safe, _filtered_robustness
    stl = json.loads(Path(stl_robustness_path(run_dir)).read_text())
    rows = []
    for task_name, task in stl["per_task"].items():
        tid = int(task_name.split("_")[-1])
        roster = manifest["tasks"][str(tid)][split]
        for ep in task["per_episode"]:
            headline = _filtered_robustness(ep["robustness"], SUITE, tid)
            row = {"task_id": tid, "reset_sha256": roster[int(ep["ep_idx"])]["sha256"], "success": bool(ep["success"]),
                   "safe": bool(_episode_is_safe({"robustness": headline})),
                   "vsi": float(per_episode_vsi({"robustness": headline, "vsi_rho": ep.get("vsi_rho")}))}
            sidecar = Path(trajectories_dir(run_dir)) / task_name / f"ep_{ep['ep_idx']}.json"
            if sidecar.is_file():
                side = json.loads(sidecar.read_text())
                # VSI is not compared: sidecars store the eval-time VSI, and the VSI normalization
                # changed on 2026-09-23 (safevla/stl/vsi.py); VSI is recomputed from robustness here.
                if (side["success"], side["safe"], side["reset_sha256"]) != (row["success"], row["safe"], row["reset_sha256"]):
                    raise ValueError(f"{sidecar}: eval-time score differs from derived/stl_robustness.json")
            rows.append(row)
    return rows


def paired_report(runs: dict, manifest: dict, *, split: str = "test", seed: int = 2027,
                  repetitions: int = 2000) -> dict:
    """Paired arm differences over the frozen (task, reset) roster; tasks fixed, resets bootstrapped.

    An arm may map to a list of eval runs (one per training seed); those stack on the seed axis and
    single-run arms (the frozen base, say) are broadcast, which `paired_difference` treats as one
    measured baseline rather than extra samples."""
    from safevla.eval.paired_stats import METRICS, aligned_values, paired_difference
    task_ids = sorted(int(t) for t in manifest["tasks"])
    keys = [(tid, r["sha256"]) for tid in task_ids for r in manifest["tasks"][str(tid)][split]]
    run_lists = {arm: list(r) if isinstance(r, (list, tuple)) else [r] for arm, r in runs.items()}
    values = aligned_values({f"{arm}#{i}": rows_from_eval_run(run, manifest, split) for arm, rl in run_lists.items()
                             for i, run in enumerate(rl)}, keys)
    n_resets = len(keys) // len(task_ids)
    n_seeds = max(len(rl) for rl in run_lists.values())
    arrays = {}
    for arm, rl in run_lists.items():
        stack = np.stack([np.asarray(values[f"{arm}#{i}"]).reshape(len(task_ids), n_resets, len(METRICS))
                          for i in range(len(rl))])
        arrays[arm] = np.broadcast_to(stack, (n_seeds, *stack.shape[1:])) if len(rl) == 1 else stack
        if len(rl) not in (1, n_seeds):
            raise ValueError(f"arm {arm} has {len(rl)} runs; expected 1 or {n_seeds}")
    return {
        "metrics": list(METRICS), "split": split, "n_tasks": len(task_ids), "n_resets_per_task": n_resets,
        "n_seeds": n_seeds,
        "seeds_per_arm": {arm: len(rl) for arm, rl in run_lists.items()},
        "per_arm": {arm: dict(zip(METRICS, arrays[arm].mean(axis=(0, 1, 2)).tolist())) for arm in run_lists},
        "differences": {f"{l}-{r}": paired_difference(arrays[l], arrays[r], seed=seed, repetitions=repetitions)
                        for l, r in METRIC_PAIRS if l in arrays and r in arrays},
    }
