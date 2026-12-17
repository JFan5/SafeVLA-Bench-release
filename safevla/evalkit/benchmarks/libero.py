"""LIBERO through the existing LiberoEvalRunner (env loop, init states, safety signals, npz layout).

Single process per suite: every published LIBERO row ran PARALLEL=1, and on one 24 GB card the
policy server and LIBERO's EGL renderer already share the device.
"""
from __future__ import annotations

import numpy as np

from safevla.eval.robosuite_render_guard import install_render_guard


class _PolicyFn:
    """LiberoEvalRunner's policy_fn(image, instruction) contract around a Policy."""

    _last_env_obs = None  # set by the runner every step

    def __init__(self, policy, suite: str, gripper: str, control_mode: str | None = None):
        if gripper not in ("libero", "openvla"):
            raise ValueError(f"gripper convention must be libero|openvla, got {gripper!r}")
        self.policy, self.suite, self.gripper, self.t = policy, suite, gripper, 0
        self.control_mode, self.env = control_mode, None

    def bind_env(self, env) -> None:
        """Called by the runner after the settle steps, the point where lerobot's LiberoEnv switches modes."""
        self.env = env
        if self.control_mode is not None:
            for robot in env.env.robots:
                robot.controller.use_delta = self.control_mode == "relative"

    def reset(self) -> None:
        self.policy.reset()
        self.t = 0

    def _obs(self, instruction: str) -> dict:
        obs = self._last_env_obs
        state = {k: v for k, v in obs.items() if not k.endswith("_image")}
        # Controller state that obs does not carry (lerobot's LiberoEnv reads it)
        state["controller_ee_ori_mat"] = np.asarray(self.env.env.robots[0].controller.ee_ori_mat)
        return {"images": {k: v for k, v in obs.items() if k.endswith("_image")}, "state": state,
                "instruction": instruction, "task": self.suite, "t": self.t}

    def __call__(self, image, instruction: str) -> np.ndarray:
        action = np.asarray(self.policy.act(lambda: self._obs(instruction)), dtype=np.float64)
        if self.gripper == "libero":
            # The runner's _postprocess_action expects OpenVLA's gripper (0 = close, 1 = open)
            # and re-inverts; map LIBERO-native (-1 = open, +1 = close) the way run_pi05_eval did.
            action = action.copy()
            action[-1] = (1.0 - action[-1]) / 2.0
        self.t += 1
        return action


def run_suite(policy, suite: str, run_dir, *, task_ids, episodes: int, max_steps: int, gripper: str,
              control_mode: str | None = None) -> dict:
    from safevla.eval.libero_runner import LiberoEvalRunner

    install_render_guard(fix=True, detect=True, raise_on_dead=True)
    runner = LiberoEvalRunner(benchmark_name=suite, task_ids=task_ids, camera_height=256, camera_width=256,
                              camera_name="agentview_image", max_steps=max_steps)
    return runner.evaluate(_PolicyFn(policy, suite, gripper, control_mode), num_episodes=episodes, save_dir=str(run_dir),
                           save_videos=False, save_trajectories=True, verbose=True)
