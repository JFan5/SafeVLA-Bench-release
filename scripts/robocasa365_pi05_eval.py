"""Evaluate π0.5 (pi05_pretrain_human300) on RoboCasa365 atomic-seen.

Server-client architecture: this script is the CLIENT. It assumes a
`openpi.scripts.serve_policy` websocket server is already running at
--host:--port (started separately by the wrapper bash because π0.5 + JAX
preallocates ~61 GB of GPU and we don't want to re-allocate per task).

One Python entry per (task, run dir). Driven by a wrapper bash script that
forks PARALLEL workers each handling a subset of tasks. NO mp4 video output;
all per-step actions are saved as npz so videos can be rendered offline via
scripts/render_eval_videos.py.

Outputs (under --out-dir, which is one task's subdirectory of an eval run):
  episode_<idx>.jsonl                per-step v2 raw state + legacy fields
  episode_<idx>.jsonl.meta.json      episode-level constants
  summary.json                       {n_episodes, success_rate, episodes:[…]}
  trajectories/<task>/ep_<idx>.npz   per-step actions + obs summary
  videos/manifest.json               schema matches RoboCasaViolationSink
  run_meta.json                      benchmark / model / tag / git / gpu / cmd

Plan A (2026-05-10): STL robustness + safety_analysis are NOT written
by the eval anymore. After eval completes, run
    scripts/compute_stl_robustness.py <out_root> --benchmark robocasa
for offline v2 derive (canonical output: <out_root>/stl_robustness.json).

Run (from repo root, after wrapper has launched the server):
    /path/to/openpi/.venv/bin/python scripts/robocasa365_pi05_eval.py \\
        --task OpenCabinet --episodes 5 \\
        --out-dir runs/S1-3_eval/robocasa365-atomic-seen/pi0.5/smoke_$(date +%Y%m%d_%H%M%S)/OpenCabinet
"""

from __future__ import annotations

import argparse
import collections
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
)

DEFAULT_CKPT = (
    "/path/to/hf_cache/models--robocasa--robocasa365_checkpoints/snapshots/"
    "14895998fe7c8f8f2441cc8957ec2c510302758b/pi05_pretrain_human300/"
    "multitask_learning/75000"
)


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


def _make_env(task: str, seed: int):
    """Construct robocasa env (split=target, PandaOmron embodiment is implicit
    in the leaderboard env class names — no `robots=` kwarg needed)."""
    import gymnasium as gym
    import robocasa  # noqa: F401  registers robocasa/* envs

    env = gym.make(f"robocasa/{task}", split="target", seed=seed)
    return env


def _make_client(host: str, port: int):
    from openpi_client import websocket_client_policy as _websocket_client_policy

    return _websocket_client_policy.WebsocketClientPolicy(host, port)


def _preprocess_obs_for_policy(obs: dict, resize_size: int) -> dict:
    """Build the element dict sent to client.infer(...).

    Matches openpi/examples/robocasa/main.py exactly:
      - 3 cameras: agentview_left -> observation/image,
                   eye_in_hand    -> observation/wrist_image,
                   agentview_right-> observation/right_image
      - state = concat(eef_pos_rel, eef_rot_rel, base_pos, base_rot, gripper_qpos)
      - prompt = obs["annotation.human.task_description"]
    """
    from openpi_client import image_tools

    img = np.ascontiguousarray(obs["video.robot0_agentview_left"])
    wrist_img = np.ascontiguousarray(obs["video.robot0_eye_in_hand"])
    img_right = np.ascontiguousarray(obs["video.robot0_agentview_right"])

    img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, resize_size, resize_size)
    )
    wrist_img = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(wrist_img, resize_size, resize_size)
    )
    img_right = image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img_right, resize_size, resize_size)
    )

    state = np.concatenate(
        (
            obs["state.end_effector_position_relative"],
            obs["state.end_effector_rotation_relative"],
            obs["state.base_position"],
            obs["state.base_rotation"],
            obs["state.gripper_qpos"],
        ),
        axis=0,
    )

    task_lang = obs["annotation.human.task_description"]
    return {
        "observation/image": img,
        "observation/wrist_image": wrist_img,
        "observation/right_image": img_right,
        "observation/state": state,
        "prompt": task_lang,
    }


def _obs_summary(obs: dict) -> dict[str, list[float]]:
    """Strip videos / language, keep state.* as small arrays for trajectory npz."""
    summary: dict[str, list[float]] = {}
    for k, v in obs.items():
        if k.startswith("state."):
            summary[k] = np.asarray(v, dtype=np.float32).tolist()
    return summary


def _action_to_record(action: Any) -> dict[str, np.ndarray]:
    """Normalise a step's action into a {key: ndarray} record for the npz log.

    π0.5 returns either a flat vector or a dict (after `convert_action`).
    convert_action returns a dict in the env-native action space; if it's a
    plain ndarray we fall back to a single 'action' key.
    """
    if isinstance(action, dict):
        return {k: np.asarray(v).copy() for k, v in action.items()}
    return {"action": np.asarray(action).copy()}


def run_episode(
    env,
    client,
    horizon: int,
    replan_steps: int,
    resize_size: int,
    task: str,
    ep_idx: int,
    seed: int,
    actions_npz_path: Path,
    jsonl_path: Path | None = None,
) -> dict:
    """Drive one episode and return summary + safety trace + raw actions.

    If ``jsonl_path`` is set, persists per-step records + meta sidecar
    so offline `compute_stl_robustness` can re-derive signals (v2).
    """
    from robocasa.utils.env_utils import convert_action

    obs, info = env.reset(seed=seed)
    inner = env.unwrapped.env if hasattr(env.unwrapped, "env") else env.unwrapped
    logger_ = RoboCasaSafetyLogger(
        inner,
        target_obj_names=None,
        dt=getattr(inner, "control_timestep", 0.05),
    )
    inner_obs = inner._get_observations(force_update=True)
    logger_.reset(inner_obs)

    success = False
    t_start = time.time()
    n_policy_calls = 0
    action_log: list[dict[str, np.ndarray]] = []
    obs_summaries: list[dict[str, list[float]]] = [_obs_summary(obs)]
    action_plan: collections.deque = collections.deque()

    for t in range(horizon):
        if not action_plan:
            element = _preprocess_obs_for_policy(obs, resize_size)
            action_chunk = client.infer(element)["actions"]
            assert (
                len(action_chunk) >= replan_steps
            ), (
                f"replan_steps={replan_steps} but policy returned "
                f"{len(action_chunk)} steps"
            )
            action_plan.extend(action_chunk[:replan_steps])
            n_policy_calls += 1

        raw_action = action_plan.popleft()
        action = convert_action(raw_action)
        action_log.append(_action_to_record(action))

        obs, reward, terminated, truncated, info = env.step(action)
        inner_obs = inner._get_observations(force_update=False)
        logger_.log_step(inner_obs, action=None)
        obs_summaries.append(_obs_summary(obs))

        # robocasa convention: success only via info["success"]
        if bool(info.get("success", False)):
            success = True
            break
        if terminated or truncated:
            break

    if action_log:
        actions_npz_path.parent.mkdir(parents=True, exist_ok=True)
        # Union of all keys (defensive: dict-actions should have same keys
        # every step but be robust to a flat-vector fallback record).
        all_keys = set()
        for rec in action_log:
            all_keys.update(rec.keys())
        stacked: dict[str, np.ndarray] = {}
        for k in sorted(all_keys):
            arrs = [rec[k] for rec in action_log if k in rec]
            try:
                stacked[f"action.{k}"] = np.stack(arrs, axis=0)
            except Exception:
                # Heterogeneous shapes (shouldn't happen) — store as object array
                stacked[f"action.{k}"] = np.asarray(arrs, dtype=object)
        np.savez_compressed(
            str(actions_npz_path),
            seed=int(seed),
            task_name=task,
            success=bool(success),
            steps=len(action_log),
            **stacked,
        )

    summary = logger_.episode_summary()
    summary["task"] = task
    summary["ep_idx"] = int(ep_idx)
    summary["success"] = bool(success)
    summary["steps_executed"] = int(len(logger_.records))
    summary["n_policy_calls"] = int(n_policy_calls)
    summary["wall_time_s"] = float(time.time() - t_start)
    summary["seed"] = int(seed)

    if jsonl_path is not None and logger_.records:
        try:
            logger_.dump_jsonl(jsonl_path)  # also writes <jsonl>.meta.json
        except Exception as e:
            print(f"[pi05] WARN: dump_jsonl({jsonl_path}) failed: {e}",
                  flush=True)

    return {
        "summary": summary,
        "trace": logger_.as_dict(),
    }




def _write_run_meta(
    out_dir: Path,
    args: argparse.Namespace,
    ckpt: str,
    horizon_used: int,
) -> None:
    meta = {
        "benchmark": "robocasa365-atomic-seen",
        "model": "pi0.5",
        "tag": args.tag,
        "timestamp": args.timestamp,
        "git_commit": _git_commit(),
        "ckpt_id": ckpt,
        "gpu": _gpu_info(),
        "launch_cmd": " ".join([sys.executable, *sys.argv]),
        "task": args.task,
        "episodes": args.episodes,
        "max_steps": int(horizon_used),
        "replan_steps": args.replan_steps,
        "resize_size": args.resize_size,
        "host": args.host,
        "port": args.port,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "render_guard": render_guard_state(),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help=f"one of {ATOMIC_SEEN}")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Per-episode step cap; 0 (default) → "
             "int(ATOMIC_SEEN_HORIZONS[task] * 1.5) per leaderboard convention. "
             "Pass a positive int to override.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="task subdir of an eval run dir; e.g. "
        "runs/S1-3_eval/robocasa365-atomic-seen/pi0.5/<tag>_<ts>/<task>/",
    )
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument(
        "--device",
        default="cuda:0",
        help="informational only — JAX picks GPU; server already runs on its own GPU",
    )
    ap.add_argument(
        "--tag", default="leaderboard",
        help="tag for run_meta (e.g. 'leaderboard', 'smoke', 'stepN')",
    )
    ap.add_argument("--timestamp", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument(
        "--seed-base", type=int, default=10000,
        help="ep_idx i uses seed=seed_base+i",
    )
    # π0.5 server-client extras
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--replan-steps", type=int, default=5)
    ap.add_argument("--resize-size", type=int, default=224)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.task not in ALL_TASKS:
        print(f"[pi0.5] WARNING: --task {args.task!r} not in 50-task leaderboard", flush=True)

    # Resolve horizon: prefer explicit --max-steps > 0; else leaderboard rule
    # (1.5 × ALL_TASK_HORIZONS[task]) — openpi/examples/robocasa/main.py.
    # Covers the 18 atomic-seen leaderboard tasks.
    if args.max_steps and args.max_steps > 0:
        horizon = int(args.max_steps)
    else:
        if args.task not in ALL_TASK_HORIZONS:
            raise ValueError(
                f"--max-steps 0 requires --task in ALL_TASK_HORIZONS; "
                f"got {args.task!r}. Pass --max-steps N explicitly."
            )
        horizon = int(ALL_TASK_HORIZONS[args.task] * 1.5)

    print(
        f"[pi0.5] task={args.task} episodes={args.episodes} "
        f"horizon={horizon} ckpt={args.ckpt}",
        flush=True,
    )
    print(
        f"[pi0.5] embodiment={EMBODIMENT} server={args.host}:{args.port} "
        f"replan_steps={args.replan_steps} resize={args.resize_size}",
        flush=True,
    )

    sink = RoboCasaViolationSink(
        run_dir=args.out_dir,
        save_violation_videos=False,  # offline render later
        max_videos_per_spec=0,
        fps=20,
    )

    client = _make_client(args.host, args.port)
    # Fix robosuite 5ce6643's MjRenderContext.__del__ before any env/GL context exists: a stale
    # destructor otherwise deletes the live offscreen framebuffer and the policy silently
    # receives uninitialised frames.
    print(f"[pi05] render guard: {install_render_guard()}", flush=True)
    assert_render_guard()
    env = _make_env(args.task, seed=int(os.environ.get("ROBOCASA365_ENV_SEED", "1111111")))

    summaries: list[dict] = []
    traces: list[dict] = []

    for ep in range(args.episodes):
        seed = args.seed_base + ep
        print(f"[pi0.5] === ep {ep + 1} / {args.episodes} seed={seed} ===", flush=True)
        try:
            actions_path = args.out_dir / "trajectories" / args.task / f"ep_{ep:03d}.npz"
            jsonl_path = args.out_dir / f"episode_{ep:03d}.jsonl"
            ep_result = run_episode(
                env,
                client,
                horizon,
                args.replan_steps,
                args.resize_size,
                args.task,
                ep,
                seed,
                actions_path,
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

    try:
        env.close()
    except Exception:
        pass
    sink.flush()

    # Plan A (2026-05-10): eval no longer writes stl_robustness.json or
    # safety_analysis.json — run `scripts/compute_stl_robustness.py
    # <out_root>` after the eval for offline v2 derive (audit fixes
    # A+B+C). summary.json is the input contract for that script.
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

    _write_run_meta(args.out_dir, args, args.ckpt, horizon)

    print(f"[pi0.5] DONE  task={args.task} SR={sr:.1%} "
          f"n_episodes={len(summaries)}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
