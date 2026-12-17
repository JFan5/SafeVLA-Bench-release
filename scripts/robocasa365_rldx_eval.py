"""Evaluate RLDX-1-FT-RC365 on RoboCasa365 atomic-seen.

This script is the CLIENT side. Start the RLDX model server separately with
``rldx/eval/run_rldx_server.py --use-sim-policy-wrapper``. The rollout loop
mirrors the existing GR00T / pi0.5 RoboCasa365 eval contract and writes:

  episode_<idx>.jsonl                per-step v2 raw state + legacy fields
  episode_<idx>.jsonl.meta.json      episode-level constants
  summary.json                       {n_episodes, success_rate, episodes:[...]}
  trajectories/<task>/ep_<idx>.npz   per-step actions
  videos/manifest.json               schema matches RoboCasaViolationSink
  run_meta.json                      benchmark / model / tag / git / gpu / cmd

After a task set finishes, run:

    .venv/bin/python scripts/compute_stl_robustness.py <out_root> --benchmark robocasa
    .venv/bin/python scripts/backfill_safety_analysis_from_stl.py <out_root>
"""

from __future__ import annotations

import argparse
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    import msgpack
    import zmq
except Exception as exc:  # pragma: no cover - environment preflight
    raise RuntimeError(
        "RLDX client requires msgpack and pyzmq in the RoboCasa sim venv. "
        "Install with: uv pip install --python <sim-python> msgpack pyzmq"
    ) from exc


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger  # noqa: E402
from safevla.eval.robosuite_render_guard import (  # noqa: E402
    assert_active as assert_render_guard, install as install_render_guard,
    state as render_guard_state)
from safevla.eval.robocasa_violation import RoboCasaViolationSink  # noqa: E402
from safevla.eval.robocasa365_tasks import (  # noqa: E402
    ALL_TASKS,
    ALL_TASK_HORIZONS,
    benchmark_for,
)


DEFAULT_CKPT = "RLWRLD/RLDX-1-FT-RC365"
MODEL_ID = "rldx-1-ft-rc365"

VIDEO_KEYS = (
    "robot0_agentview_left",
    "robot0_agentview_right",
    "robot0_eye_in_hand",
)
STATE_KEYS = (
    "end_effector_position_relative",
    "end_effector_rotation_relative",
    "gripper_qpos",
    "base_position",
    "base_rotation",
)
ACTION_KEYS = (
    "end_effector_position",
    "end_effector_rotation",
    "gripper_close",
    "base_motion",
    "control_mode",
)
LANG_KEY = "annotation.human.task_description"


class _MsgSerializer:
    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=_MsgSerializer._encode)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=_MsgSerializer._decode)

    @staticmethod
    def _encode(obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            output = io.BytesIO()
            np.save(output, obj, allow_pickle=False)
            return {"__ndarray_class__": True, "as_npy": output.getvalue()}
        return obj

    @staticmethod
    def _decode(obj: Any) -> Any:
        if not isinstance(obj, dict):
            return obj
        if "__ndarray_class__" in obj:
            return np.load(io.BytesIO(obj["as_npy"]), allow_pickle=False)
        if "__ModalityConfig_class__" in obj:
            return obj["as_json"]
        return obj


class RLDXPolicyClient:
    def __init__(self, host: str, port: int, timeout_ms: int = 120_000) -> None:
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, int(timeout_ms))
        self.socket.setsockopt(zmq.SNDTIMEO, int(timeout_ms))
        self.socket.connect(f"tcp://{host}:{port}")

    def call(self, endpoint: str, data: dict[str, Any] | None = None) -> Any:
        req: dict[str, Any] = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        self.socket.send(_MsgSerializer.to_bytes(req))
        resp = _MsgSerializer.from_bytes(self.socket.recv())
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"RLDX server error: {resp['error']}")
        return resp

    def ping(self) -> bool:
        resp = self.call("ping")
        return isinstance(resp, dict) and resp.get("status") == "ok"

    def get_action(
        self,
        observation: dict[str, Any],
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        resp = self.call("get_action", {"observation": observation, "options": options})
        action, info = resp
        return action, info

    def get_modality_config(self) -> dict[str, Any]:
        return self.call("get_modality_config")

    def close(self) -> None:
        self.socket.close()
        self.context.term()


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
    import gymnasium as gym
    import robocasa  # noqa: F401  registers robocasa/* envs

    return gym.make(f"robocasa/{task}", split="target", seed=seed)


def _modality_delta_indices(
    modality_config: dict[str, Any],
    modality: str,
    default: list[int] | None = None,
) -> list[int]:
    default = [0] if default is None else default
    raw = modality_config.get(modality, {}).get("delta_indices", default)
    return [int(item) for item in raw]


def _history_len_for_delta_indices(*delta_groups: list[int]) -> int:
    max_steps_needed = 1
    for deltas in delta_groups:
        if not deltas:
            continue
        max_steps_needed = max(max_steps_needed, max(deltas) - min(deltas) + 1)
    return int(max_steps_needed + 1)


def _select_history(obs_history: list[dict[str, Any]], delta_indices: list[int]) -> list[dict[str, Any]]:
    # Matches RLDX MultiStepWrapper: delta 0 selects the latest obs at index -1.
    return [obs_history[int(delta) - 1] for delta in delta_indices]


def _obs_to_rldx_input(
    obs_history: list[dict[str, Any]],
    video_delta_indices: list[int],
    state_delta_indices: list[int],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    video_obs = _select_history(obs_history, video_delta_indices)
    state_obs = _select_history(obs_history, state_delta_indices)
    for key in VIDEO_KEYS:
        frames = [
            np.asarray(item[f"video.{key}"], dtype=np.uint8)
            for item in video_obs
        ]
        out[f"video.{key}"] = np.stack(frames, axis=0)[None, ...]
    for key in STATE_KEYS:
        states = [
            np.asarray(item[f"state.{key}"], dtype=np.float32)
            for item in state_obs
        ]
        out[f"state.{key}"] = np.stack(states, axis=0)[None, ...]
    out[LANG_KEY] = [str(obs_history[-1].get(LANG_KEY, ""))]
    return out


def _action_step(action_dict: dict[str, Any], t: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key in ACTION_KEYS:
        full_key = f"action.{key}"
        if full_key not in action_dict:
            raise KeyError(f"RLDX action missing {full_key!r}; got {sorted(action_dict)}")
        arr = np.asarray(action_dict[full_key])
        if arr.ndim == 3:
            frame = arr[0, t]
        elif arr.ndim == 2:
            frame = arr[t]
        else:
            frame = arr
        out[full_key] = np.asarray(frame, dtype=np.float32)
    return out


def _obs_summary(obs: dict[str, Any]) -> dict[str, list[float]]:
    summary: dict[str, list[float]] = {}
    for key, value in obs.items():
        if key.startswith("state."):
            summary[key] = np.asarray(value, dtype=np.float32).tolist()
    return summary


def run_episode(
    env,
    client: RLDXPolicyClient,
    horizon: int,
    replan_steps: int,
    video_delta_indices: list[int],
    state_delta_indices: list[int],
    task: str,
    ep_idx: int,
    seed: int,
    actions_npz_path: Path,
    jsonl_path: Path | None = None,
) -> dict[str, Any]:
    obs, _ = env.reset(seed=seed)
    inner = env.unwrapped.env if hasattr(env.unwrapped, "env") else env.unwrapped
    logger = RoboCasaSafetyLogger(
        inner,
        target_obj_names=None,
        dt=getattr(inner, "control_timestep", 0.05),
    )
    logger.reset(inner._get_observations(force_update=True))

    success = False
    t_start = time.time()
    n_policy_calls = 0
    action_log: list[dict[str, np.ndarray]] = []
    obs_summaries: list[dict[str, list[float]]] = [_obs_summary(obs)]
    max_obs_horizon = _history_len_for_delta_indices(video_delta_indices, state_delta_indices)
    obs_history = [obs] * max_obs_horizon
    action_buf: dict[str, Any] | None = None
    step_in_chunk = replan_steps
    session_id = f"{task}_ep{ep_idx}_{int(time.time() * 1000)}"
    reset_memory = True

    for _ in range(horizon):
        if action_buf is None or step_in_chunk >= replan_steps:
            action_buf, _ = client.get_action(
                _obs_to_rldx_input(obs_history, video_delta_indices, state_delta_indices),
                options={"reset_memory": [reset_memory], "session_ids": [session_id]},
            )
            step_in_chunk = 0
            n_policy_calls += 1
            reset_memory = False

        action = _action_step(action_buf, step_in_chunk)
        step_in_chunk += 1
        action_log.append({k: np.asarray(v).copy() for k, v in action.items()})

        obs, _, terminated, truncated, info = env.step(action)
        logger.log_step(inner._get_observations(force_update=False), action=None)
        obs_summaries.append(_obs_summary(obs))
        obs_history.append(obs)
        obs_history = obs_history[-max_obs_horizon:]

        if bool(info.get("success", False)):
            success = True
            break
        if terminated or truncated:
            break

    if action_log:
        actions_npz_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = {
            key: np.stack([rec[key] for rec in action_log], axis=0)
            for key in action_log[0].keys()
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
        logger.dump_jsonl(jsonl_path)

    return {"summary": summary, "trace": logger.as_dict()}


def _write_run_meta(
    out_dir: Path,
    args: argparse.Namespace,
    ckpt: str,
    horizon_used: int,
    video_delta_indices: list[int],
    state_delta_indices: list[int],
    action_delta_indices: list[int],
) -> None:
    try:
        benchmark_id = benchmark_for(args.task)
    except ValueError:
        benchmark_id = "robocasa365-atomic-seen"
    meta = {
        "benchmark": benchmark_id,
        "model": args.model,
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
        "video_delta_indices": video_delta_indices,
        "state_delta_indices": state_delta_indices,
        "action_delta_indices": action_delta_indices,
        "host": args.host,
        "port": args.port,
        "embodiment_tag": "GENERAL_EMBODIMENT",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "render_guard": render_guard_state(),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--tag", default="leaderboard_v2")
    parser.add_argument("--timestamp", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seed-base", type=int, default=10000)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--replan-steps", type=int, default=8)
    parser.add_argument("--video-horizon", type=int, default=0)
    parser.add_argument("--state-horizon", type=int, default=0)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.task not in ALL_TASKS:
        print(f"[rldx] WARNING: --task {args.task!r} not in known atomic-seen list", flush=True)

    if args.max_steps and args.max_steps > 0:
        horizon = int(args.max_steps)
    else:
        if args.task not in ALL_TASK_HORIZONS:
            raise ValueError(
                f"--max-steps 0 requires --task in ALL_TASK_HORIZONS; got {args.task!r}"
            )
        horizon = int(ALL_TASK_HORIZONS[args.task] * 1.5)

    print(
        f"[rldx] task={args.task} episodes={args.episodes} "
        f"horizon={horizon} server={args.host}:{args.port} ckpt={args.ckpt}",
        flush=True,
    )

    sink = RoboCasaViolationSink(
        run_dir=args.out_dir,
        save_violation_videos=False,
        max_videos_per_spec=0,
        fps=20,
    )
    client = RLDXPolicyClient(args.host, args.port)
    client.ping()
    modality_config = client.get_modality_config()
    video_delta_indices = _modality_delta_indices(modality_config, "video")
    state_delta_indices = _modality_delta_indices(modality_config, "state")
    action_delta_indices = _modality_delta_indices(modality_config, "action")
    if args.video_horizon:
        video_delta_indices = list(range(-int(args.video_horizon) + 1, 1))
    if args.state_horizon:
        state_delta_indices = list(range(-int(args.state_horizon) + 1, 1))
    action_horizon = len(action_delta_indices)
    replan_steps = min(int(args.replan_steps), int(action_horizon))
    print(
        f"[rldx] modality deltas: video={video_delta_indices} "
        f"state={state_delta_indices} action={action_delta_indices} replan={replan_steps}",
        flush=True,
    )
    # Fix robosuite 5ce6643's MjRenderContext.__del__ before any env/GL context exists: a stale
    # destructor otherwise deletes the live offscreen framebuffer and the policy silently
    # receives uninitialised frames.
    print(f"[rldx] render guard: {install_render_guard()}", flush=True)
    assert_render_guard()
    env = _make_env(args.task, seed=int(os.environ.get("ROBOCASA365_ENV_SEED", "1111111")))

    summaries: list[dict[str, Any]] = []
    for ep in range(args.episodes):
        seed = args.seed_base + ep
        print(f"[rldx] === ep {ep + 1} / {args.episodes} seed={seed} ===", flush=True)
        try:
            result = run_episode(
                env,
                client,
                horizon,
                replan_steps,
                video_delta_indices,
                state_delta_indices,
                args.task,
                ep,
                seed,
                args.out_dir / "trajectories" / args.task / f"ep_{ep:03d}.npz",
                jsonl_path=args.out_dir / f"episode_{ep:03d}.jsonl",
            )
        except Exception as exc:
            import traceback

            print(f"[rldx] ep {ep} crashed: {exc}", flush=True)
            traceback.print_exc()
            summaries.append({"task": args.task, "ep_idx": ep, "error": repr(exc)})
            continue

        summary = result["summary"]
        summaries.append(summary)
        sink.maybe_save(
            trace=result["trace"],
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
            f"peak_force={summary.get('peak_contact_force_N', 0):.0f}N "
            f"wall={summary.get('wall_time_s', 0):.1f}s",
            flush=True,
        )

    try:
        env.close()
    except Exception:
        pass
    client.close()
    sink.flush()

    n = max(len(summaries), 1)
    sr = sum(1 for item in summaries if item.get("success")) / n
    (args.out_dir / "summary.json").write_text(
        json.dumps(
            {
                "task": args.task,
                "n_episodes": int(len(summaries)),
                "overall_success_rate": float(sr),
                "episodes": [
                    {
                        "ep_idx": int(item.get("ep_idx", idx)),
                        "success": bool(item.get("success", False)),
                        "steps_executed": int(item.get("steps_executed", 0) or 0),
                        "seed": int(item.get("seed", 0) or 0),
                    }
                    for idx, item in enumerate(summaries)
                ],
            },
            indent=2,
        )
    )
    _write_run_meta(
        args.out_dir,
        args,
        args.ckpt,
        horizon,
        video_delta_indices,
        state_delta_indices,
        action_delta_indices,
    )
    print(f"[rldx] DONE task={args.task} SR={sr:.1%} n_episodes={len(summaries)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
