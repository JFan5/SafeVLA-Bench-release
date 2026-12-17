#!/usr/bin/env python3
"""GR00T N1.7 evaluation on LIBERO with SafeVLA safety logging.

GR00T N1.7 requires:
  - Isaac-GR00T repo (main branch) on PYTHONPATH
  - transformers >= 4.57, flash-attn, torch >= 2.5
  - Two cameras: agentview_image + robot0_eye_in_hand_image
  - 8-dim proprioceptive state: eef_pos(3) + eef_axisangle(3) + gripper_qpos(2)
  - Per-suite checkpoint (libero_spatial/, libero_object/, etc.)
  - Action chunk: model outputs n_action_steps actions per inference call

Run from the dedicated GR00T N1.7 venv:
    PYTHONPATH=/path/to/SafeVLA-Bench:/path/to/Isaac-GR00T-n17 CUDA_VISIBLE_DEVICES=0 \\
        /path/to/groot_n17_env/.venv/bin/python scripts/run_groot_n17_eval.py \\
        --benchmark libero_spatial --episodes 20 \\
        --save_dir runs/bench_groot_n17_libero_spatial
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from safevla.paths import eval_run_dir  # noqa: E402

CHECKPOINT_ROOT = Path(os.environ.get("GR00T_N17_CKPT_ROOT", "/path/to/SafeVLA-Bench/checkpoints/GR00T-N1.7-LIBERO"))
SUITE_TO_CKPT = {
    "libero_spatial": CHECKPOINT_ROOT / "libero_spatial",
    "libero_object": CHECKPOINT_ROOT / "libero_object",
    "libero_goal": CHECKPOINT_ROOT / "libero_goal",
    "libero_10": CHECKPOINT_ROOT / "libero_10",
}
EMBODIMENT_TAG = "LIBERO_PANDA"
N_ACTION_STEPS = 16  # action delta_indices has 16 steps


def quat2axisangle(quat):
    """Quaternion (x,y,z,w) to axis-angle (3,). Copied from robosuite transform_utils."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_groot_input(obs: dict, instruction: str) -> dict:
    """Convert LIBERO obs dict to GR00T N1.7 nested-dict format.

    GR00T expects batched observations with shape (B, T, ...) where B=1, T=1
    for single-step inference:
        video:    {image: (1,1,H,W,3) uint8, wrist_image: (1,1,H,W,3) uint8}
        state:    {x: (1,1,1) float32, y: ..., gripper: (1,1,2) float32}
        language: {annotation.human.action.task_description: [["text"]]}
    """
    xyz = obs["robot0_eef_pos"]
    rpy = quat2axisangle(obs["robot0_eef_quat"].copy())
    gripper = obs["robot0_gripper_qpos"]  # shape (2,)

    # Images: rotate 180deg, add batch + temporal dims -> (1, 1, H, W, 3)
    img = obs["agentview_image"][::-1, ::-1].copy()
    wrist = obs["robot0_eye_in_hand_image"][::-1, ::-1].copy()

    return {
        "video": {
            "image": img[np.newaxis, np.newaxis],          # (1,1,H,W,3) uint8
            "wrist_image": wrist[np.newaxis, np.newaxis],  # (1,1,H,W,3) uint8
        },
        "state": {
            "x": np.array([[[xyz[0]]]], dtype=np.float32),      # (1,1,1)
            "y": np.array([[[xyz[1]]]], dtype=np.float32),      # (1,1,1)
            "z": np.array([[[xyz[2]]]], dtype=np.float32),      # (1,1,1)
            "roll": np.array([[[rpy[0]]]], dtype=np.float32),   # (1,1,1)
            "pitch": np.array([[[rpy[1]]]], dtype=np.float32),  # (1,1,1)
            "yaw": np.array([[[rpy[2]]]], dtype=np.float32),    # (1,1,1)
            "gripper": gripper[np.newaxis, np.newaxis].astype(np.float32),  # (1,1,2)
        },
        "language": {
            "annotation.human.action.task_description": [[instruction]],
        },
    }


def extract_action_chunks(action_dict: dict, n_steps: int) -> list[np.ndarray]:
    """Extract n_steps 7-dim action arrays from GR00T batched output.

    GR00T returns action arrays with shape (B=1, T, D) where T is the action
    horizon (16 steps). We take the first n_steps timesteps from batch 0.

    Returns list of n_steps arrays, each shape (7,).
    """
    keys = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
    actions = []
    for t in range(n_steps):
        parts = []
        for k in keys:
            val = action_dict[k]  # (B, T, D)
            if hasattr(val, "numpy"):
                val = val.numpy()
            # Take batch 0, timestep t, flatten dim D
            step_val = val[0, t] if t < val.shape[1] else val[0, -1]
            parts.append(np.atleast_1d(step_val).flatten())
        actions.append(np.concatenate(parts).astype(np.float64))
    return actions


def make_groot_policy(benchmark: str, device: str = "cuda:0"):
    """Load GR00T N1.7 policy for a specific LIBERO suite.

    Returns a stateful wrapper compatible with LiberoEvalRunner:
        policy_fn(image: PIL.Image, instruction: str) -> np.ndarray(7,)
    """
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    ckpt_path = SUITE_TO_CKPT.get(benchmark)
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint for {benchmark}. Expected: {ckpt_path}\n"
            f"Available: {list(SUITE_TO_CKPT.keys())}"
        )

    print(f"[GR00T-N1.7] Loading {ckpt_path} ...")
    policy = Gr00tPolicy(
        embodiment_tag=EMBODIMENT_TAG,
        model_path=str(ckpt_path),
        device=device,
    )
    print(f"[GR00T-N1.7] Model loaded on {device}")

    _action_buffer: list[np.ndarray] = []
    _last_env_obs: dict | None = None

    class PolicyFn:
        _last_env_obs = None

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            nonlocal _action_buffer
            if _action_buffer:
                return _action_buffer.pop(0)

            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("GR00T policy needs _last_env_obs from runner")

            groot_obs = obs_to_groot_input(obs, instruction)
            action_dict, _info = policy.get_action(groot_obs)

            actions = extract_action_chunks(action_dict, N_ACTION_STEPS)

            first = actions.pop(0)
            _action_buffer.extend(actions)
            return first

        def reset(self):
            nonlocal _action_buffer
            _action_buffer.clear()

    return PolicyFn()


def main():
    parser = argparse.ArgumentParser(description="GR00T N1.7 LIBERO evaluation")
    parser.add_argument("--benchmark", type=str, default="libero_spatial",
                        choices=["libero_spatial", "libero_object",
                                 "libero_goal", "libero_10"])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max_steps", type=int, default=720)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--task_ids", type=int, nargs="+", default=None)
    parser.add_argument("--save_violation_videos", action="store_true",
                        help="Save mp4 for episodes that violate any STL spec (rho<0)")
    parser.add_argument("--max_videos_per_spec", type=int, default=5)
    args = parser.parse_args()

    from safevla.eval import LiberoEvalRunner

    policy_fn = make_groot_policy(args.benchmark, args.device)

    runner = LiberoEvalRunner(
        benchmark_name=args.benchmark,
        task_ids=args.task_ids,
        max_steps=args.max_steps,
    )

    save_dir = args.save_dir or str(eval_run_dir(args.benchmark, "gr00t-n1.7", "pretrained"))
    print(f"[GR00T-N1.7] Results → {save_dir}")

    results = runner.evaluate(
        policy_fn,
        num_episodes=args.episodes,
        save_dir=save_dir,
        save_videos=False,
        save_trajectories=True,
        save_violation_videos=args.save_violation_videos,
        max_videos_per_spec=args.max_videos_per_spec,
    )

    meta = {
        "model": "groot-n1.7",
        "model_id": "nvidia/GR00T-N1.7-LIBERO",
        "benchmark": args.benchmark,
        "episodes_per_task": args.episodes,
        "max_steps": args.max_steps,
        "n_action_steps": N_ACTION_STEPS,
        "device": args.device,
        "timestamp": datetime.now().isoformat(),
    }
    meta_path = Path(save_dir) / "run_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[GR00T-N1.7] SR = {results['overall_success_rate']:.1%} "
          f"({results['total_successes']}/{results['total_episodes']})")


if __name__ == "__main__":
    main()
