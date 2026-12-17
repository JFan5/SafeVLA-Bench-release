"""lerobot-format policies (SmolVLA, X-VLA) on LIBERO, as scripts/run_hf_policy_eval.py ran them.

Server: the observation is rebuilt in the raw layout of lerobot's LiberoEnv and pushed through
lerobot's own chain, unmodified:
    preprocess_observation -> env_preprocessor -> preprocessor -> select_action -> postprocessor -> env_postprocessor
lerobot keeps the action queue itself, so the client asks every step (execute_steps 1) and tells the
server when an episode starts. Actions come back with LIBERO's gripper convention.
"""
from __future__ import annotations

import numpy as np

OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
            "controller_ee_ori_mat", "robot0_gripper_qpos", "robot0_gripper_qvel", "robot0_joint_pos",
            "robot0_joint_vel")


class Client:
    def __init__(self, cfg: dict, benchmark: str):
        self._new_episode = True

    def reset(self) -> None:
        self._new_episode = True

    def request(self, obs: dict) -> dict:
        flat = {**obs["images"], **obs["state"]}
        request = {**{k: flat[k] for k in OBS_KEYS}, "instruction": obs["instruction"], "reset": self._new_episode}
        self._new_episode = False
        return request

    def actions(self, reply: dict) -> list:
        return list(reply["actions"])


class Server:
    def __init__(self, cfg: dict, benchmark: str, seed: int):
        import torch
        from huggingface_hub import snapshot_download
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
        from lerobot.envs.factory import make_env_pre_post_processors
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        torch.manual_seed(seed)
        path = snapshot_download(cfg["ckpt"], revision=cfg.get("revision"), local_files_only=True)
        policy_cfg = PreTrainedConfig.from_pretrained(path)
        policy_cfg.pretrained_path = path
        policy_cfg.device = "cuda"
        self.policy = get_policy_class(policy_cfg.type).from_pretrained(path, config=policy_cfg).to("cuda").eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=policy_cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": "cuda"}})
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=LiberoEnvConfig(), policy_cfg=policy_cfg)
        self._preprocess_observation, self._torch = preprocess_observation, torch

    def infer(self, r: dict) -> dict:
        if r["reset"]:
            self.policy.reset()
        raw = {"pixels": {"image": np.ascontiguousarray(r["agentview_image"]),
                          "image2": np.ascontiguousarray(r["robot0_eye_in_hand_image"])},
               "robot_state": {"eef": {"pos": r["robot0_eef_pos"][None], "quat": r["robot0_eef_quat"][None],
                                       "mat": r["controller_ee_ori_mat"][None]},
                               "gripper": {"qpos": r["robot0_gripper_qpos"][None],
                                           "qvel": r["robot0_gripper_qvel"][None]},
                               "joints": {"pos": r["robot0_joint_pos"][None], "vel": r["robot0_joint_vel"][None]}}}
        observation = self._preprocess_observation(raw)
        observation["task"] = [str(r["instruction"])]
        observation = self.pre(self.env_pre(observation))
        with self._torch.inference_mode():
            action = self.policy.select_action(observation)
        action = self.env_post({"action": self.post(action)})["action"]
        action = action.to("cpu").numpy().astype(np.float64)
        if action.shape != (1, 7):
            raise ValueError(f"expected one 7-d LIBERO action, got {action.shape}")
        return {"actions": action}
