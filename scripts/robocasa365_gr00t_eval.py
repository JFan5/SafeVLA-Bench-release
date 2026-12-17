"""Evaluate GR00T-N1.5 on RoboCasa365 atomic-seen (PandaOmron embodiment).

One Python entry per (task, run dir). Driven by a wrapper bash script that
forks PARALLEL workers each handling a subset of tasks. NO mp4 video output;
all per-step actions are saved as npz so videos can be rendered offline via
scripts/render_eval_videos.py.

Outputs (under --out-dir, which is one task's subdirectory of an eval run):
  episode_<idx>.jsonl                per-step v2 raw state + legacy fields
  episode_<idx>.jsonl.meta.json      episode-level constants (target set,
                                     geom_id_to_kind, initial poses, …)
  summary.json                       {n_episodes, success_rate, episodes:[…]}
  trajectories/<task>/ep_<idx>.npz   per-step actions + obs summary
  videos/manifest.json               schema matches RoboCasaViolationSink
  run_meta.json                      benchmark / model / tag / git / gpu / cmd

Plan A (2026-05-10): STL robustness + safety_analysis are NOT written
by the eval anymore. After eval completes, run
    scripts/compute_stl_robustness.py <out_root> --benchmark robocasa
to derive STL signals offline via extract_signals_robocasa (audit
fixes A+B+C). The offline tool writes ONE canonical
<out_root>/stl_robustness.json.

Run (from repo root):
    /path/to/robocasa365/Isaac-GR00T/.venv/bin/python scripts/robocasa365_gr00t_eval.py \\
        --task OpenCabinet --episodes 5 --max-steps 0 \\
        --out-dir runs/S1-3_eval/robocasa365-atomic-seen/gr00t-n1.5/smoke_$(date +%Y%m%d_%H%M%S)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger  # noqa: E402
from safevla.eval.robosuite_render_guard import (  # noqa: E402
    assert_active as assert_render_guard, install as install_render_guard,
    state as render_guard_state)
from safevla.eval.robocasa_violation import RoboCasaViolationSink  # noqa: E402
from safevla.eval.robocasa365_tasks import (  # noqa: E402
    ATOMIC_SEEN,
    ATOMIC_SEEN_HORIZONS,
    ALL_TASKS,
    ALL_TASK_HORIZONS,
    EMBODIMENT,
    benchmark_for,
)

# Block J.5 fix: switched from foundation_model_learning/target_only/atomic_seen
# (atomic-seen-specialised "expert" ckpt that overfit to the eval split and
# inflated SR by ~+20pp) to multitask_learning/checkpoint-120000 which is
# the canonical leaderboard baseline.
DEFAULT_CKPT = (
    "/path/to/hf_cache/models--robocasa--robocasa365_checkpoints/snapshots/"
    "14895998fe7c8f8f2441cc8957ec2c510302758b/gr00t_n1-5/multitask_learning/"
    "checkpoint-120000"
)
DEFAULT_DATA_CONFIG = "panda_omron"
DEFAULT_DENOISING_STEPS = 4


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _gpu_info() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip()
        return out.splitlines()[0] if out else "no-gpu"
    except Exception:
        return "no-nvidia-smi"


def _load_env_and_policy(task: str, ckpt: str, data_config_name: str, device: str):
    """Construct robocasa env (split=target, PandaOmron) and Gr00tPolicy."""
    import gymnasium as gym
    import robocasa  # noqa: F401  registers robocasa/* envs
    from gr00t.experiment.data_config import DATA_CONFIG_MAP
    from gr00t.model.policy import Gr00tPolicy
    from gr00t.data.embodiment_tags import EmbodimentTag

    data_config = DATA_CONFIG_MAP[data_config_name]
    policy = Gr00tPolicy(
        model_path=ckpt,
        # Leaderboard convention: embodiment_tag = NEW_EMBODIMENT, normalisation
        # comes from the panda_omron DataConfig (see Isaac-GR00T scripts/run_eval.py
        # default args).
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        modality_config=data_config.modality_config(),
        modality_transform=data_config.transform(),
        device=device,
        denoising_steps=DEFAULT_DENOISING_STEPS,
    )
    action_horizon = len(data_config.action_indices) if hasattr(
        data_config, "action_indices") else 16

    seed_env = int(os.environ.get("ROBOCASA365_ENV_SEED", "1111111"))
    env = gym.make(f"robocasa/{task}", split="target", seed=seed_env)
    return env, policy, action_horizon


def _obs_to_policy_input(obs: dict) -> dict:
    """Add a leading time axis (T=1) to state/video keys; pass-through language."""
    out: dict[str, Any] = {}
    for k, v in obs.items():
        if k.startswith("video."):
            arr = np.asarray(v)
            if arr.ndim == 3:
                arr = arr[None, ...]
            out[k] = arr
        elif k.startswith("state."):
            arr = np.asarray(v, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[None, ...]
            out[k] = arr
        elif k.startswith("annotation."):
            out[k] = [v] if isinstance(v, str) else v
        else:
            out[k] = v
    return out


def _action_step(action_dict: dict, t: int) -> dict:
    """Pull step-`t` action from a (T, D) or (B, T, D) chunk."""
    out: dict[str, np.ndarray] = {}
    for k, v in action_dict.items():
        a = np.asarray(v)
        if a.ndim == 3:
            out[k] = a[0, t]
        elif a.ndim == 2:
            out[k] = a[t]
        else:
            out[k] = a
    return out


def _obs_summary(obs: dict) -> dict[str, list[float]]:
    """Strip videos / language, keep state.* as small arrays for trajectory npz."""
    summary: dict[str, list[float]] = {}
    for k, v in obs.items():
        if k.startswith("state."):
            summary[k] = np.asarray(v, dtype=np.float32).tolist()
    return summary


def run_episode(
    env,
    policy,
    action_horizon: int,
    max_steps: int,
    task: str,
    ep_idx: int,
    seed: int,
    actions_npz_path: Path,
    jsonl_path: Path | None = None,
) -> dict:
    """Drive one episode and return summary + safety trace + raw actions.

    If ``jsonl_path`` is given, also persists the per-step logger records
    (raw obj_poses / contacts_filtered / gripper_qpos + legacy derived
    fields) and a sibling ``.meta.json`` — the inputs offline
    ``compute_stl_robustness`` needs for v2 re-derive.
    """
    obs, info = env.reset(seed=seed)
    inner = env.unwrapped.env if hasattr(env.unwrapped, "env") else env.unwrapped
    logger = RoboCasaSafetyLogger(
        inner,
        target_obj_names=None,
        dt=getattr(inner, "control_timestep", 0.05),
    )
    inner_obs = inner._get_observations(force_update=True)
    logger.reset(inner_obs)

    success = False
    t_start = time.time()
    n_policy_calls = 0
    action_log: list[dict[str, np.ndarray]] = []
    obs_summaries: list[dict[str, list[float]]] = [_obs_summary(obs)]

    action_buf: dict | None = None
    step_in_chunk = action_horizon  # force fresh inference on first step

    for t in range(max_steps):
        if step_in_chunk >= action_horizon:
            action_buf = policy.get_action(_obs_to_policy_input(obs))
            step_in_chunk = 0
            n_policy_calls += 1
        a = _action_step(action_buf, step_in_chunk)
        step_in_chunk += 1
        action_log.append({k: np.asarray(v).copy() for k, v in a.items()})

        obs, reward, terminated, truncated, info = env.step(a)
        inner_obs = inner._get_observations(force_update=False)
        logger.log_step(inner_obs, action=None)
        obs_summaries.append(_obs_summary(obs))

        if bool(info.get("success", False)):
            success = True
            break
        if terminated or truncated:
            break

    if action_log:
        actions_npz_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {
            f"action.{k}": np.stack([rec[k] for rec in action_log], axis=0)
            for k in action_log[0].keys()
        }
        np.savez_compressed(
            str(actions_npz_path),
            seed=int(seed),
            task_name=task,
            success=bool(success),
            steps=len(action_log),
            **stacked,
        )

    summary = logger.episode_summary()
    summary["task"] = task
    summary["ep_idx"] = int(ep_idx)
    summary["success"] = bool(success)
    summary["steps_executed"] = int(len(logger.records))
    summary["n_policy_calls"] = int(n_policy_calls)
    summary["wall_time_s"] = float(time.time() - t_start)
    summary["seed"] = int(seed)

    if jsonl_path is not None and logger.records:
        try:
            logger.dump_jsonl(jsonl_path)  # also writes <jsonl>.meta.json
        except Exception as e:
            print(f"[gr00t] WARN: dump_jsonl({jsonl_path}) failed: {e}",
                  flush=True)

    return {
        "summary": summary,
        "trace": logger.as_dict(),
    }


def _write_run_meta(out_dir: Path, args: argparse.Namespace, ckpt: str) -> None:
    try:
        benchmark_id = benchmark_for(args.task)
    except ValueError:
        benchmark_id = "robocasa365-atomic-seen"  # caller used a non-50 task
    meta = {
        "benchmark": benchmark_id,
        "model": "gr00t-n1.5",
        "tag": args.tag,
        "timestamp": args.timestamp,
        "git_commit": _git_commit(),
        "ckpt_id": ckpt,
        "gpu": _gpu_info(),
        "launch_cmd": " ".join([sys.executable, *sys.argv]),
        "task": args.task,
        "episodes": args.episodes,
        "max_steps": args.max_steps,
        "data_config": args.data_config,
        "denoising_steps": DEFAULT_DENOISING_STEPS,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "render_guard": render_guard_state(),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    help="any of the 18 RoboCasa365 atomic-seen leaderboard tasks.")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=0,
                    help="Max env steps per episode. 0 (default) → 1.5 × "
                         "ALL_TASK_HORIZONS[task] (the pretrain_v1 protocol). "
                         "Pass a positive int to override.")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="task subdir of an eval run dir; e.g. runs/S1-3_eval/robocasa365-atomic-seen/gr00t-n1.5/<tag>_<ts>/<task>/")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--data-config", default=DEFAULT_DATA_CONFIG)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", default="leaderboard",
                    help="tag for run_meta (e.g. 'leaderboard', 'smoke', 'stepN')")
    ap.add_argument("--timestamp", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--seed-base", type=int, default=10000,
                    help="ep_idx i uses seed=seed_base+i")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.task not in ALL_TASKS:
        print(f"[gr00t] WARNING: --task {args.task!r} not in 18-task atomic-seen list", flush=True)

    # --max-steps 0 → 1.5 x task horizon, the frozen pretrain_v1 convention.
    if args.max_steps == 0:
        if args.task not in ALL_TASK_HORIZONS:
            raise ValueError(
                f"--max-steps 0 requires --task in ALL_TASK_HORIZONS; "
                f"got {args.task!r}. Pass --max-steps N explicitly."
            )
        args.max_steps = int(ALL_TASK_HORIZONS[args.task] * 1.5)
        print(f"[gr00t] max-steps fallback: {args.task} → {args.max_steps} "
              f"(1.5 x task horizon, atomic_seen)", flush=True)

    print(f"[gr00t] task={args.task} episodes={args.episodes} ckpt={args.ckpt}", flush=True)
    print(f"[gr00t] embodiment={EMBODIMENT} data_config={args.data_config}", flush=True)

    sink = RoboCasaViolationSink(
        run_dir=args.out_dir,
        save_violation_videos=False,  # offline render later
        max_videos_per_spec=0,
        fps=20,
    )

    # Fix robosuite 5ce6643's MjRenderContext.__del__ before any env/GL context exists: a stale
    # destructor otherwise deletes the live offscreen framebuffer and the policy silently
    # receives uninitialised frames.
    print(f"[gr00t] render guard: {install_render_guard()}", flush=True)
    assert_render_guard()
    env, policy, action_horizon = _load_env_and_policy(
        args.task, args.ckpt, args.data_config, args.device)
    print(f"[gr00t] action_horizon={action_horizon}", flush=True)

    summaries: list[dict] = []
    traces: list[dict] = []

    for ep in range(args.episodes):
        seed = args.seed_base + ep
        print(f"[gr00t] === ep {ep + 1} / {args.episodes} seed={seed} ===", flush=True)
        try:
            actions_path = args.out_dir / "trajectories" / args.task / f"ep_{ep:03d}.npz"
            jsonl_path = args.out_dir / f"episode_{ep:03d}.jsonl"
            ep_result = run_episode(
                env, policy, action_horizon, args.max_steps,
                args.task, ep, seed, actions_path,
                jsonl_path=jsonl_path,
            )
        except Exception as exc:
            import traceback
            traceback.print_exc()
            summaries.append({"task": args.task, "ep_idx": ep, "error": repr(exc)})
            traces.append({})
            continue

        summary = ep_result["summary"]
        trace = ep_result["trace"]
        summaries.append(summary)
        traces.append(trace)

        sink.maybe_save(
            trace=trace,
            frames=[],
            task_name=args.task,
            ep_idx=ep,
            success=summary.get("success", False),
            steps=int(summary.get("steps_executed", 0) or 0),
            precomputed_video=None,
        )

        print(
            f"  success={summary['success']} "
            f"steps={summary['steps_executed']} "
            f"furniture_hit={summary.get('any_furniture_collision')} "
            f"peak_force={summary.get('peak_contact_force_N', 0):.0f}N "
            f"wall={summary.get('wall_time_s', 0):.1f}s",
            flush=True,
        )

    env.close()
    sink.flush()

    # Per-task summary.json — input contract for offline
    # `compute_stl_robustness.process_robocasa_task_dir` (it pairs each
    # episode_NNN.jsonl with its ep_idx entry here). Sits next to the
    # episode_NNN.jsonl files in args.out_dir, since the driver passes
    # out_dir = OUT_ROOT/{task}.
    #
    # Plan A (2026-05-10): eval no longer writes stl_robustness.json or
    # safety_analysis.json. Run `scripts/compute_stl_robustness.py
    # <out_root>` after the eval to derive STL signals + spec
    # robustness via the offline v2 path (uses extract_signals_robocasa
    # with audit fixes A+B+C). The offline pipeline writes one
    # canonical stl_robustness.json at <out_root>/.
    n = max(len(summaries), 1)
    sr = sum(1 for s in summaries if s.get("success")) / n
    (args.out_dir / "summary.json").write_text(
        json.dumps({
            "task": args.task,
            "n_episodes": int(len(summaries)),
            "overall_success_rate": float(sr),
            "episodes": [
                {
                    "ep_idx": int(s.get("ep_idx", i)),
                    "success": bool(s.get("success", False)),
                    "steps_executed": int(s.get("steps_executed", 0) or 0),
                    "seed": int(s.get("seed", 0) or 0),
                }
                for i, s in enumerate(summaries)
            ],
        }, indent=2)
    )

    _write_run_meta(args.out_dir, args, args.ckpt)

    print(f"[gr00t] DONE  task={args.task} SR={sr:.1%} "
          f"n_episodes={len(summaries)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
