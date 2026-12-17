"""GR00T-N1.6 on both benchmarks, observation / action plumbing as the previous drivers had it.

LIBERO  (scripts/run_groot_n16_libero_eval.py): Gr00tPolicy under LIBERO_PANDA, both cameras rotated
        180 deg, x/y/z + axis-angle roll/pitch/yaw + 2-d gripper; gripper comes out in [0, 1] (OpenVLA
        convention), 8 of each chunk executed.
RoboCasa (scripts/robocasa365_gr00t_n16_batch_eval.py): Gr00tSimPolicyWrapper under NEW_EMBODIMENT,
        raw env keys with batch/time axes, decoded action dicts used as they are; the server seeds
        random / numpy / torch with server_seed_base + worker exactly as that runner's server did.
"""
from __future__ import annotations

import math

import numpy as np

LIBERO_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
               "robot0_gripper_qpos")
LIBERO_ACTION = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
RC_VIDEO = ("robot0_eye_in_hand", "robot0_agentview_left", "robot0_agentview_right")
RC_STATE = {"end_effector_position_relative": 3, "end_effector_rotation_relative": 4,
            "gripper_qpos": 2, "base_position": 3, "base_rotation": 4}
RC_ACTION = {"end_effector_position": 3, "end_effector_rotation": 3, "gripper_close": 1,
             "base_motion": 4, "control_mode": 1}
LANGUAGE = "annotation.human.task_description"


class Client:
    def __init__(self, cfg: dict, benchmark: str):
        self.libero = benchmark.startswith("libero")

    def request(self, obs: dict) -> dict:
        if self.libero:
            flat = {**obs["images"], **obs["state"]}
            return {**{k: flat[k] for k in LIBERO_KEYS}, "instruction": obs["instruction"]}
        return {**{f"video.{k}": obs["images"][k] for k in RC_VIDEO},
                **{f"state.{k}": obs["state"][k] for k in RC_STATE}, LANGUAGE: obs["instruction"]}

    def actions(self, reply: dict) -> list:
        if self.libero:
            return list(reply["actions"])
        chunk = {f"action.{k}": np.asarray(reply[f"action.{k}"]) for k in RC_ACTION}
        for key, dim in RC_ACTION.items():
            if chunk[f"action.{key}"].shape != (1, 16, dim):
                raise ValueError(f"unexpected decoded chunk for {key}: {chunk[f'action.{key}'].shape}")
        return [{key: value[0, t].copy() for key, value in chunk.items()} for t in range(16)]


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Verbatim from scripts/run_groot_n16_libero_eval.py."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class Server:
    def __init__(self, cfg: dict, benchmark: str, seed: int):
        import random

        import torch
        from huggingface_hub import snapshot_download
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

        self.libero = benchmark.startswith("libero")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if self.libero:
            repo, revision = cfg["ckpt"][benchmark.replace("-", "_")].split("@")
            path = snapshot_download(repo, revision=revision, local_files_only=True)
            self.policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.LIBERO_PANDA, model_path=path, device="cuda")
        else:
            path = snapshot_download(cfg["ckpt"], revision=cfg["revision"], local_files_only=True)
            policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                                 model_path=f"{path}/{cfg['subdir']}", device="cuda")
            if policy.model.action_head.num_inference_timesteps != cfg["num_denoise_steps"]:
                raise RuntimeError("checkpoint denoising steps differ from the protocol")
            self.policy = Gr00tSimPolicyWrapper(policy, strict=False)

    def infer(self, r: dict) -> dict:
        if not self.libero:
            obs = {**{f"video.{k}": np.asarray(r[f"video.{k}"])[None, None] for k in RC_VIDEO},
                   **{f"state.{k}": np.asarray(r[f"state.{k}"], dtype=np.float32)[None, None] for k in RC_STATE},
                   LANGUAGE: [r[LANGUAGE]]}
            actions, _ = self.policy.get_action(obs)
            return {k: np.asarray(v) for k, v in actions.items()}
        xyz, rpy = r["robot0_eef_pos"], quat2axisangle(r["robot0_eef_quat"])

        def s(v):
            return np.array([[[v]]], dtype=np.float32)

        obs = {"video": {"image": np.ascontiguousarray(r["agentview_image"][::-1, ::-1])[None, None],
                         "wrist_image": np.ascontiguousarray(r["robot0_eye_in_hand_image"][::-1, ::-1])[None, None]},
               "state": {"x": s(xyz[0]), "y": s(xyz[1]), "z": s(xyz[2]),
                         "roll": s(rpy[0]), "pitch": s(rpy[1]), "yaw": s(rpy[2]),
                         "gripper": np.asarray(r["robot0_gripper_qpos"], dtype=np.float32)[None, None]},
               "language": {"annotation.human.action.task_description": [[str(r["instruction"])]]}}
        actions, _ = self.policy.get_action(obs)
        horizon = int(actions[LIBERO_ACTION[0]].shape[1])
        steps = [np.concatenate([np.atleast_1d(np.asarray(actions[k])[0, t]).ravel() for k in LIBERO_ACTION])
                 .astype(np.float64) for t in range(horizon)]
        return {"actions": np.stack(steps)}
