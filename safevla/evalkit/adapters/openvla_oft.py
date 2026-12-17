"""OpenVLA-OFT on LIBERO through the authors' own eval functions (as scripts/run_hf_policy_eval.py did).

Server: initialize_model / prepare_observation / get_action from experiments.robot (openvla-oft
checkout on PYTHONPATH), GenerateConfig defaults of their LIBERO.md, one checkpoint per suite.
Actions keep OpenVLA's gripper convention (0 = close, 1 = open).
"""
from __future__ import annotations

import numpy as np

OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


class Client:
    def __init__(self, cfg: dict, benchmark: str):
        pass

    def request(self, obs: dict) -> dict:
        flat = {**obs["images"], **obs["state"]}
        return {**{k: flat[k] for k in OBS_KEYS}, "instruction": obs["instruction"]}

    def actions(self, reply: dict) -> list:
        return list(reply["actions"])


class Server:
    def __init__(self, cfg: dict, benchmark: str, seed: int):
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")  # their resize / centre crop use tf.image
        from huggingface_hub import snapshot_download
        from experiments.robot.libero.run_libero_eval import GenerateConfig, initialize_model, prepare_observation
        from experiments.robot.robot_utils import get_action, get_image_resize_size

        suite = benchmark.replace("-", "_")                     # libero-spatial -> libero_spatial
        ckpt = snapshot_download(cfg["ckpt"].format(suite=suite.split("_", 1)[1]), local_files_only=True)
        self.cfg = GenerateConfig(pretrained_checkpoint=ckpt, task_suite_name=suite)
        (self.model, self.action_head, self.proprio_projector, self.noisy_action_projector,
         self.processor) = initialize_model(self.cfg)
        self.resize_size = get_image_resize_size(self.cfg)
        self._prepare, self._get_action = prepare_observation, get_action

    def infer(self, request: dict) -> dict:
        observation, _ = self._prepare(request, self.resize_size)
        actions = self._get_action(self.cfg, self.model, observation, str(request["instruction"]),
                                   processor=self.processor, action_head=self.action_head,
                                   proprio_projector=self.proprio_projector,
                                   noisy_action_projector=self.noisy_action_projector, use_film=self.cfg.use_film)
        return {"actions": np.asarray([np.asarray(a, dtype=np.float64) for a in actions])}
