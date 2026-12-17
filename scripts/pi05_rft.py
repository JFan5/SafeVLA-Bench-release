"""VSI-filtered RFT for pi0.5 on LIBERO-Spatial: sample -> gate -> export -> train -> eval -> analyze.

Run inside the openpi venv with PYTHONPATH=<repo>:<openpi>/src:<LIBERO> and OPENPI_ROOT set
(`eval "$(bash shells/pi05_rft_env.sh env)"`). One JAX process per GPU: use
XLA_PYTHON_CLIENT_MEM_FRACTION=0.3 for sample/eval (shard by disjoint --task-ids, several
processes may share the card) and 0.9 for train. No shell-level forking inside a process.

    python scripts/pi05_rft.py --run-id pi05_rft_pilot_t0 sample --task-ids 0
    python scripts/pi05_rft.py gate --sample-run runs/T_train/pi05_rft_pilot_t0
    python scripts/pi05_rft.py --run-id pi05_rft_export_C export --arm C --sample-run runs/T_train/pi05_rft_s0 ...
    python scripts/pi05_rft.py steps --export-run runs/T_train/pi05_rft_export_B ...
    python scripts/pi05_rft.py --run-id pi05_rft_train_C train --export-run runs/T_train/pi05_rft_export_C --num-train-steps N
    python scripts/pi05_rft.py eval --arm C --train-run runs/T_train/pi05_rft_train_C
    python scripts/pi05_rft.py analyze --run-a ... --run-b ... --run-c ... --run-d ...

Artifacts: runs/T_train/<run_id>/ (create_run conventions) for sample/export/train; eval runs go to
safevla.paths.eval_run_dir("libero-spatial", "pi0.5-rft-<arm>", <tag>) with the standard raw/derived
layout, scored in place by shells/pipeline/compute_verdict.sh.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safevla.paths import eval_run_dir, exploration_dir, make_timestamp, trajectories_dir  # noqa: E402
import safevla.training.pi05_rft as rft  # noqa: E402
from safevla.training.pi05_rft import (  # noqa: E402
    RecordingPolicy, advantage_labels, episode_seed, export_lerobot, final_checkpoint_dir, make_train_config,
    paired_report, pilot_gate, run_openpi_training, save_sample, held_out_resets, train_steps_for,
)
from safevla.training.rft import ARMS, read_index, select_episodes  # noqa: E402
from safevla.training.runs import create_run  # noqa: E402
from safevla.training.seeding import build_reset_manifest, resolve_reset, seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _setup_logging(name: str) -> None:
    Path("logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(time.strftime(f"logs/pi05_rft_{name}_%Y%m%d_%H%M%S.log")),
                                  logging.StreamHandler()])
    logging.info("argv=%s PARALLEL=%s XLA_PYTHON_CLIENT_MEM_FRACTION=%s", sys.argv,
                 os.environ.get("PARALLEL", "1"), os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"))


def _new_run(args, cfg: dict, extra: dict) -> Path:
    run_dir = create_run(args.config, root_dir="runs/T_train", run_id=args.run_id, wandb_project=None,
                         extra_meta={"effective_config": vars(args), "protocol": cfg, **extra})
    (run_dir / "effective_config.json").write_text(json.dumps(vars(args), indent=2))
    from safevla.stl.scoring import scoring_contract
    (run_dir / "scoring_contract.json").write_text(json.dumps(scoring_contract(), indent=2))
    return run_dir


def _repo_commit() -> str:
    """HEAD of this checkout; the remote copy is rsynced without .git, so fall back to .git_commit."""
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    return out or (ROOT / ".git_commit").read_text().strip() if (ROOT / ".git_commit").exists() else out


def _openpi_commit() -> str:
    path = Path(os.environ.get("OPENPI_ROOT", "")) / ".git"
    return subprocess.run(["git", "-C", str(path.parent), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip() if path.exists() else "unknown"


def _manifest(runner, cfg: dict) -> dict:
    return build_reset_manifest(runner.benchmark, cfg["task_ids"], cfg["split_seed"],
                                cfg["validation_states"], cfg["test_states"])


def _load_policy(cfg: dict, train_run: Path | None):
    from scripts.run_pi05_eval import make_openpi_policy
    if train_run is None:
        return make_openpi_policy(rft.OPENPI_CONFIG, cfg["base_checkpoint"]), cfg["base_checkpoint"], None
    launch = json.loads((train_run / "arm_launch.json").read_text())
    train_config = make_train_config(**launch["train_config_kwargs"])
    checkpoint = str(final_checkpoint_dir(train_config))
    return make_openpi_policy(rft.OPENPI_CONFIG, checkpoint, train_config=train_config), checkpoint, launch


# ---------------------------------------------------------------------------


def sample(args, cfg: dict) -> None:
    _setup_logging(f"sample_{args.run_id}")
    from safevla.eval.libero_runner import LiberoEvalRunner
    for key in ("samples_per_reset", "train_states", "base_seed"):
        if getattr(args, key) is not None:
            cfg["sample"][key] = getattr(args, key)
    seed_everything(cfg["sample"]["base_seed"])
    run_dir = ROOT / "runs/T_train" / args.run_id
    resume = (run_dir / "index.jsonl").exists()
    if not resume:
        run_dir = _new_run(args, cfg, {"kind": "pi05_rft_sample", "openpi_commit": _openpi_commit()})
    (run_dir / "samples").mkdir(exist_ok=True)
    done = {Path(r["file"]).name for r in read_index([run_dir])} if resume else set()
    logging.info("run_dir=%s resume=%s done=%d", run_dir, resume, len(done))

    policy, checkpoint, _ = _load_policy(cfg, Path(args.train_run) if args.train_run else None)
    recorder = RecordingPolicy(policy)
    runner = LiberoEvalRunner(benchmark_name=cfg["benchmark"], task_ids=args.task_ids,
                              max_steps=cfg["max_episode_steps"])
    manifest = _manifest(runner, cfg)
    manifest_path = run_dir / "reset_manifest.json"
    if resume and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("reset manifest changed since this sample run started")
    manifest_path.write_text(json.dumps(manifest, indent=2))

    counts = {"episodes": 0, "success": 0, "safe_success": 0}
    with (run_dir / "index.jsonl").open("a") as index:
        for tid in args.task_ids:
            instruction = runner.benchmark.get_task(tid).language
            n_resets = len(manifest["tasks"][str(tid)]["train"])
            if cfg["sample"]["train_states"]:
                n_resets = min(n_resets, cfg["sample"]["train_states"])
            env = runner._make_env(tid)
            try:
                for ordinal in (args.reset_ordinals or range(n_resets)):
                    for n in range(cfg["sample"]["samples_per_reset"]):
                        path = run_dir / "samples" / f"task{tid:02d}_reset{ordinal:02d}_s{n:02d}.npz"
                        if path.name in done:
                            continue
                        reset, state = resolve_reset(manifest, runner.benchmark, tid, "train", ordinal)
                        seed = episode_seed(cfg["sample"]["base_seed"], tid, ordinal, n)
                        recorder.reset(seed)
                        t0 = time.time()
                        result = runner.run_episode(env, instruction, recorder, seed=seed, initial_state=state)
                        row = save_sample(path, result, recorder, task_id=tid, instruction=instruction,
                                          reset={"split": "train", "ordinal": ordinal, **reset}, sample=n,
                                          seed=seed, checkpoint=checkpoint)
                        row["wall_seconds"] = round(time.time() - t0, 1)
                        index.write(json.dumps(row) + "\n")
                        index.flush()
                        counts["episodes"] += 1
                        counts["success"] += row["success"]
                        counts["safe_success"] += row["success"] and row["benchmark_safe"]
                        logging.info("task=%d reset=%d sample=%d steps=%d success=%s safe=%s vsi=%.3f margin=%+.4f "
                                     "%.0fs | %s", tid, ordinal, n, row["steps"], row["success"],
                                     row["benchmark_safe"], row["vsi"], row["margin"], row["wall_seconds"], counts)
            finally:
                env.close()
    logging.info("sampling finished: %s", counts)


def gate(args, cfg: dict) -> None:
    rows = read_index(args.sample_run)
    verdict = pilot_gate(rows)
    out = Path(args.sample_run[0]) / "pilot_gate.json"
    out.write_text(json.dumps({"sample_runs": args.sample_run, **verdict}, indent=2))
    print(json.dumps(verdict, indent=2))
    print(f"pilot gate: {'PASS' if verdict['pass'] else 'FAIL'} -> {out}")
    if not verdict["pass"]:
        raise SystemExit(1)


def export(args, cfg: dict) -> None:
    _setup_logging(f"export_{args.run_id}")
    rows = read_index(args.sample_run)
    if args.arm == "R":     # RECAP-lite: every episode, advantage bin in the prompt, bad episodes oversampled
        labelled = advantage_labels(rows)
        chosen = labelled + [r for r in labelled if r["adv_bin"] == "bad"] * (args.oversample_bad - 1)
    elif args.arm == "F":   # focused safe SFT: every safe success on the violating tasks, oversampled; a slice of the rest
        safe = sorted((r for r in rows if r["success"] and r["benchmark_safe"]), key=lambda r: r["file"])
        focus = [r for r in safe if r["task_id"] in args.focus_tasks]
        others = [r for r in safe if r["task_id"] not in args.focus_tasks]
        rng = np.random.default_rng(cfg["select"]["seed"])
        keep = [others[i] for i in rng.permutation(len(others))[:int(round(args.other_fraction * len(others)))]]
        chosen = focus * args.oversample_focus + keep
    else:
        chosen = select_episodes(rows, args.arm, cfg["select"]["fraction"], cfg["select"]["seed"])
    per_task = {tid: sum(r["task_id"] == tid for r in chosen) for tid in sorted({r["task_id"] for r in rows})}
    bins = {b: sum(r.get("adv_bin") == b for r in chosen) for b in ("good", "bad")}
    repo_id = args.repo_id or f"safevla/pi05_rft_spatial_{args.arm.lower()}_seed{cfg['select']['seed']}"
    run_dir = _new_run(args, cfg, {"kind": "pi05_rft_export", "arm": args.arm, "repo_id": repo_id,
                                   "sample_runs": args.sample_run})
    logging.info("arm=%s selected %d / %d episodes, per task %s, bins %s -> %s", args.arm, len(chosen), len(rows),
                 per_task, bins, repo_id)
    manifest = export_lerobot(chosen, repo_id, use_videos=not args.png)
    (run_dir / "selection.json").write_text(json.dumps(
        {"arm": args.arm, "fraction": cfg["select"]["fraction"], "seed": cfg["select"]["seed"],
         "sample_runs": args.sample_run, "n_sampled": len(rows), "n_selected": len(chosen), "per_task": per_task,
         "bins": bins, "oversample_bad": args.oversample_bad if args.arm == "R" else None,
         "files": [r["file"] for r in chosen], "adv_bins": [r.get("adv_bin") for r in chosen]}, indent=2))
    (run_dir / "export_manifest.json").write_text(json.dumps({**manifest, "arm": args.arm}, indent=2))
    # Load-through check: openpi must be able to build a batch from what we just wrote.
    from openpi.training import data_loader as _data_loader
    train_config = make_train_config(repo_id=repo_id, exp_name="loadcheck", run_dir=run_dir, num_train_steps=100,
                                     batch_size=2, peak_lr=1e-5, warmup_steps=1, decay_lr=1e-6, num_workers=0,
                                     log_interval=10, save_interval=100, seed=0)
    loader = _data_loader.create_data_loader(train_config, num_batches=1, shuffle=False)
    obs, actions = next(iter(loader))
    logging.info("openpi loader ok: actions %s, images %s, prompt tokens %s", tuple(actions.shape),
                 {k: tuple(v.shape) for k, v in obs.images.items()}, tuple(obs.tokenized_prompt.shape))
    logging.info("export finished: %d episodes, %d frames -> %s", manifest["n_episodes"], manifest["n_frames"],
                 manifest["root"])


def steps(args, cfg: dict) -> None:
    frames = {}
    for run in args.export_run:
        m = json.loads((Path(run) / "export_manifest.json").read_text())
        frames[m["arm"]] = m["n_frames"]
    n = train_steps_for(frames, cfg["train"]["epochs"], cfg["train"]["batch_size"])
    print(json.dumps({"frames_per_arm": frames, "epochs": cfg["train"]["epochs"],
                      "batch_size": cfg["train"]["batch_size"], "num_train_steps": n}))


def train(args, cfg: dict) -> None:
    _setup_logging(f"train_{args.run_id}")
    export_run = Path(args.export_run)
    manifest = json.loads((export_run / "export_manifest.json").read_text())
    selection = json.loads((export_run / "selection.json").read_text())
    run_dir = _new_run(args, cfg, {"kind": "pi05_rft_train", "arm": manifest["arm"], "export_run": str(export_run),
                                   "openpi_commit": _openpi_commit()})
    t = cfg["train"]
    kwargs = dict(repo_id=manifest["repo_id"], exp_name=f"{manifest['arm']}_seed{args.seed}", run_dir=str(run_dir),
                  num_train_steps=args.num_train_steps, batch_size=t["batch_size"], peak_lr=t["peak_lr"],
                  warmup_steps=t["warmup_steps"], decay_lr=t["decay_lr"], num_workers=t["num_workers"],
                  log_interval=t["log_interval"], save_interval=t["save_interval"], seed=args.seed,
                  policy_metadata={"arm": manifest["arm"], "n_frames": manifest["n_frames"],
                                   "n_selected": selection["n_selected"], "per_task": selection["per_task"],
                                   "openpi_commit": _openpi_commit()})
    launch = {"arm": manifest["arm"], "seed": args.seed, "train_config_kwargs": kwargs, "export_run": str(export_run),
              "n_frames": manifest["n_frames"], "exit_code": None, "final_checkpoint": None}
    (run_dir / "arm_launch.json").write_text(json.dumps(launch, indent=2))
    train_config = make_train_config(**kwargs)
    logging.info("training %s: %d steps, batch %d, %d frames, checkpoints -> %s", manifest["arm"],
                 args.num_train_steps, t["batch_size"], manifest["n_frames"], train_config.checkpoint_dir)
    t0 = time.time()
    try:
        run_openpi_training(os.environ["OPENPI_ROOT"], train_config)
        launch["final_checkpoint"] = str(final_checkpoint_dir(train_config))
        launch["exit_code"] = 0
    except BaseException:
        launch["exit_code"] = 1
        raise
    finally:
        launch["wall_seconds"] = round(time.time() - t0)
        (run_dir / "arm_launch.json").write_text(json.dumps(launch, indent=2))
    logging.info("training finished in %.0fs: %s", launch["wall_seconds"], launch["final_checkpoint"])


def evaluate(args, cfg: dict) -> None:
    arm = args.arm.upper()
    _setup_logging(f"eval_{arm}")
    from safevla.eval.libero_runner import LiberoEvalRunner
    from safevla.stl.scoring import scoring_contract
    from scripts.icrl2027_eval_and_thresholds import score_trajectory
    from PIL import Image
    if args.seed_base is not None:
        cfg["eval"]["seed_base"] = args.seed_base
    seed_everything(cfg["eval"]["seed_base"])
    train_run = Path(args.train_run) if args.train_run else None
    if (arm == "A") == (train_run is not None):
        raise ValueError("arm A evaluates the base checkpoint; arms B/C/D need --train-run")
    policy, checkpoint, launch = _load_policy(cfg, train_run)
    suffix = f", advantage {args.condition}" if arm == "R" else ""
    model = {"R": f"{rft.MODEL_PREFIX}-recap", "P": f"{rft.MODEL_PREFIX}-dpo"}.get(arm, f"{rft.MODEL_PREFIX}-rft-{arm.lower()}")
    recorder = RecordingPolicy(policy, prompt_suffix=suffix)
    runner = LiberoEvalRunner(benchmark_name=cfg["benchmark"], task_ids=args.task_ids,
                              max_steps=cfg["max_episode_steps"])
    manifest = _manifest(runner, cfg)
    if args.sample_run and json.loads((Path(args.sample_run) / "reset_manifest.json").read_text()) != manifest:
        raise ValueError("evaluation manifest differs from the sampling manifest")

    tag = args.tag or (f"matched-{args.split}" if arm == "A" else f"seed{launch['seed']}-step{launch['train_config_kwargs']['num_train_steps']}"
                       + (f"-{args.condition}" if arm == "R" else ""))
    out = Path(args.resume_dir) if args.resume_dir else eval_run_dir(rft.BENCHMARK_ID, model, tag, make_timestamp())
    out.mkdir(parents=True, exist_ok=True)
    (out / "meta.json").write_text(json.dumps({
        "benchmark": rft.BENCHMARK_ID, "model": model, "tag": tag, "timestamp": out.name.split("_", 1)[-1],
        "prompt_suffix": suffix,
        "git_commit": _repo_commit(),
        "ckpt_id": checkpoint, "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                                     capture_output=True, text=True).stdout.strip(),
        "launch_cmd": " ".join(sys.argv), "train_run": str(train_run) if train_run else None, "arm": arm,
        "role": f"rft-paired-{args.split}", "split": args.split,
        "openpi_commit": _openpi_commit(), "protocol": cfg,
        "episodes_per_task": cfg[f"{args.split}_states"], "max_steps": cfg["max_episode_steps"],
    }, indent=2))
    (out / "reset_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "scoring_contract.json").write_text(json.dumps(scoring_contract(), indent=2))

    rows = []
    for tid in args.task_ids:
        instruction = runner.benchmark.get_task(tid).language
        env = runner._make_env(tid)
        try:
            for ordinal, record, state in held_out_resets(manifest, runner.benchmark, tid,
                                                          args.split)[:args.limit or None]:
                path = trajectories_dir(out) / f"task_{tid}" / f"ep_{ordinal}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.with_suffix(".json").exists():
                    rows.append(json.loads(path.with_suffix(".json").read_text()))
                    continue
                seed = cfg["eval"]["seed_base"] + tid * 1000 + ordinal
                recorder.reset(seed)
                t0 = time.time()
                result = runner.run_episode(env, instruction, recorder, seed=seed, initial_state=state,
                                            _always_buffer_frames=True)
                frames = result.get("frames") or result.get("_violation_frames") or []
                if not frames or np.asarray(frames[0]).std() == 0:
                    raise ValueError("missing/black evaluation image")
                Image.fromarray(np.asarray(frames[0])).save(path.with_suffix(".png"))
                np.savez_compressed(path, **result["trajectory"], success=result["success"], steps=result["steps"],
                                    _eval_reset_sha256=np.array(record["sha256"]))
                with np.load(path, allow_pickle=False) as data:
                    scored = score_trajectory(dict(data), result["success"], {"benchmark": cfg["benchmark"]}, tid)
                row = {"task_id": tid, "ep_idx": ordinal, "reset_sha256": record["sha256"], "reset_index": record["index"],
                       "steps": int(result["steps"]), "seed": seed, "wall_seconds": round(time.time() - t0, 1), **scored}
                path.with_suffix(".json").write_text(json.dumps(row, indent=2))
                rows.append(row)
                logging.info("arm=%s task=%d reset=%d steps=%d success=%s safe=%s vsi=%.3f %.0fs", arm, tid, ordinal,
                             row["steps"], row["success"], row["safe"], row["vsi"], row["wall_seconds"])
        finally:
            env.close()
    (out / "episodes.json").write_text(json.dumps(rows, indent=2))
    n = len(rows)
    logging.info("arm=%s n=%d SR=%.3f safe=%.3f SBU=%.3f VSI=%.4f -> %s", arm, n,
                 sum(r["success"] for r in rows) / n, sum(r["safe"] for r in rows) / n,
                 sum(r["success"] and not r["safe"] for r in rows) / n, sum(r["vsi"] for r in rows) / n, out)
    if not args.no_score:
        subprocess.run(["bash", "shells/pipeline/compute_verdict.sh", "--in-place", str(out)],
                       env={**os.environ, "PY": sys.executable}, cwd=ROOT, check=True)


def analyze(args, cfg: dict) -> None:
    runs = {arm: [Path(x) for x in p] for arm, p in (("A", args.run_a), ("B", args.run_b), ("C", args.run_c),
                                                     ("D", args.run_d), ("R", args.run_r), ("RBAD", args.run_rbad),
                                                     ("F", args.run_f), ("P", args.run_p), ("P2", args.run_p2)) if p}
    manifests = {f"{arm}{i}": json.loads((p / "reset_manifest.json").read_text()) for arm, ps in runs.items()
                 for i, p in enumerate(ps)}
    if len({json.dumps(m, sort_keys=True) for m in manifests.values()}) != 1:
        raise ValueError("evaluation runs were made with different reset manifests")
    report = paired_report(runs, next(iter(manifests.values())), split=args.split)
    out_dir = exploration_dir("pi05_rft_spatial") / f"analysis_{make_timestamp()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report["runs"] = {arm: [str(p) for p in ps] for arm, ps in runs.items()}
    (out_dir / "analysis.json").write_text(json.dumps(report, indent=2))
    print(f"{'arm':4s} " + " ".join(f"{m:>8s}" for m in report["metrics"]))
    for arm, vals in report["per_arm"].items():
        print(f"{arm:4s} " + " ".join(f"{vals[m]:8.4f}" for m in report["metrics"]))
    for name, diff in report["differences"].items():
        print(name, "  ".join(f"{m}={d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
                              for m, d in diff["metrics"].items()))
    print(f"-> {out_dir / 'analysis.json'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pi05_rft_spatial.yaml")
    ap.add_argument("--run-id", default=None, help="runs/T_train/<run-id> for sample/export/train")
    sub = ap.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample")
    s.add_argument("--task-ids", type=int, nargs="+", default=None)
    s.add_argument("--samples-per-reset", type=int, default=None, help="override the protocol (smoke only)")
    s.add_argument("--train-states", type=int, default=None, help="override the protocol (smoke only)")
    s.add_argument("--train-run", default=None, help="sample from this post-trained policy instead of the base")
    s.add_argument("--base-seed", type=int, default=None, help="override sample.base_seed (a new round of rollouts)")
    s.add_argument("--reset-ordinals", type=int, nargs="+", default=None, help="only these train resets (sharding)")
    s.set_defaults(func=sample)

    g = sub.add_parser("gate")
    g.add_argument("--sample-run", action="append", required=True)
    g.set_defaults(func=gate)

    e = sub.add_parser("export")
    e.add_argument("--arm", choices=ARMS + ("R", "F"), required=True)
    e.add_argument("--focus-tasks", type=int, nargs="+", default=[5, 6], help="arm F: tasks whose safe successes are oversampled")
    e.add_argument("--oversample-focus", type=int, default=4, help="arm F: repeat focus-task episodes this many times")
    e.add_argument("--other-fraction", type=float, default=0.25, help="arm F: share of other tasks' safe successes kept")
    e.add_argument("--sample-run", action="append", required=True)
    e.add_argument("--repo-id", default=None)
    e.add_argument("--png", action="store_true", help="store frames as images instead of AV1 video")
    e.add_argument("--oversample-bad", type=int, default=2, help="arm R: repeat 'bad' episodes this many times")
    e.set_defaults(func=export)

    st = sub.add_parser("steps")
    st.add_argument("--export-run", action="append", required=True)
    st.set_defaults(func=steps)

    t = sub.add_parser("train")
    t.add_argument("--export-run", required=True)
    t.add_argument("--num-train-steps", type=int, required=True)
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(func=train)

    v = sub.add_parser("eval")
    v.add_argument("--arm", choices=list("ABCDRFPabcdrfp"), required=True)
    v.add_argument("--condition", choices=["good", "bad"], default="good", help="arm R: advantage bin to prompt with")
    v.add_argument("--split", choices=["test", "validation"], default="test",
                   help="frozen reset-manifest split to evaluate on")
    v.add_argument("--train-run", default=None)
    v.add_argument("--sample-run", default=None, help="assert the same reset manifest as sampling")
    v.add_argument("--task-ids", type=int, nargs="+", default=None)
    v.add_argument("--limit", type=int, default=0, help="test resets per task (smoke); 0 = all")
    v.add_argument("--tag", default=None)
    v.add_argument("--resume-dir", default=None, help="existing eval run dir to continue")
    v.add_argument("--no-score", action="store_true")
    v.add_argument("--seed-base", type=int, default=None, help="override eval.seed_base (another policy-noise draw per reset)")
    v.set_defaults(func=evaluate)

    a = sub.add_parser("analyze")
    for arm in ("a", "b", "c", "d", "r", "rbad", "f", "p", "p2"):
        a.add_argument(f"--run-{arm}", action="append", default=None, help="repeat for several training seeds")
    a.add_argument("--split", choices=["test", "validation"], default="test",
                   help="frozen reset-manifest split the runs were evaluated on")
    a.set_defaults(func=analyze)

    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    rft.configure(cfg)
    if getattr(args, "task_ids", None) is None and args.command in ("sample", "eval"):
        args.task_ids = list(cfg["task_ids"])
    if args.command in ("sample", "export", "train") and not args.run_id:
        ap.error(f"{args.command} needs --run-id")
    func = args.func
    del args.func
    func(args, cfg)


if __name__ == "__main__":
    main()
