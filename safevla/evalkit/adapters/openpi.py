"""openpi policies (pi0 / pi0-FAST / pi0.5) in their own venv, observation plumbing as before:

LIBERO  (scripts/run_pi05_eval.py): agentview + wrist rotated 180 deg, resize_with_pad 224,
        8-d state eef_pos + eef axis-angle + gripper_qpos; one warm-up inference before the first
        episode (it advances the policy's noise RNG, so it is part of the protocol).
RoboCasa (scripts/robocasa365_pi05_eval.py against the fork's serve_policy): left / wrist / right
        cameras resize_with_pad 224, 16-d state; the 12-d action goes through robocasa's convert_action.
"""
from __future__ import annotations

import math

import numpy as np

LIBERO_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
               "robot0_gripper_qpos")
RC_IMAGES = ("robot0_agentview_left", "robot0_eye_in_hand", "robot0_agentview_right")
RC_STATE = ("end_effector_position_relative", "end_effector_rotation_relative", "base_position",
            "base_rotation", "gripper_qpos")


class Client:
    def __init__(self, cfg: dict, benchmark: str):
        self.libero = benchmark.startswith("libero")

    def request(self, obs: dict) -> dict:
        if self.libero:
            flat = {**obs["images"], **obs["state"]}
            return {**{k: flat[k] for k in LIBERO_KEYS}, "instruction": obs["instruction"]}
        return {**{f"video.{k}": obs["images"][k] for k in RC_IMAGES},
                **{f"state.{k}": obs["state"][k] for k in RC_STATE}, "instruction": obs["instruction"]}

    def actions(self, reply: dict) -> list:
        if self.libero:
            return list(reply["actions"])
        from robocasa.utils.env_utils import convert_action
        return [convert_action(a) for a in reply["actions"]]


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (x,y,z,w) to axis-angle, verbatim from scripts/run_pi05_eval.py."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def _with_zscore_norm(train_config):
    """Same train config, but its data factory yields use_quantile_norm=False (run_pi05_eval.py)."""
    import dataclasses

    factory = train_config.data

    class _ZScoreFactory(type(factory)):
        def create(self, assets_dirs, model_config):
            return dataclasses.replace(super().create(assets_dirs, model_config), use_quantile_norm=False)

    fields = {f.name: getattr(factory, f.name) for f in dataclasses.fields(factory)}
    return dataclasses.replace(train_config, data=_ZScoreFactory(**fields))


class Server:
    def __init__(self, cfg: dict, benchmark: str, seed: int):
        from openpi.policies import policy_config
        from openpi.shared import download
        from openpi.training import config as _config
        from openpi_client import image_tools

        self.libero, self.image_tools, self.size = benchmark.startswith("libero"), image_tools, 224
        train_config = _config.get_config(cfg["config"])
        if cfg.get("zscore"):
            train_config = _with_zscore_norm(train_config)
        if cfg.get("skip_dataset_stats"):
            # The fork's data factory reads every training dataset's meta/stats.json as a fallback, but
            # create_trained_policy normalises with the checkpoint's own assets/norm_stats.json; without
            # the datasets on disk the fallback only crashes.
            import dataclasses
            train_config = dataclasses.replace(train_config, data=dataclasses.replace(train_config.data, data_dirs=[]))
        if cfg["ckpt"].startswith("gs://"):
            ckpt = download.maybe_download(cfg["ckpt"])
        else:
            from huggingface_hub import snapshot_download
            repo, subdir = cfg["ckpt"].split(":", 1)            # "<hf repo>:<subdir>"
            ckpt = f"{snapshot_download(repo, revision=cfg['revision'], local_files_only=True)}/{subdir}"
        self.policy = policy_config.create_trained_policy(train_config, ckpt)
        if cfg.get("warmup"):
            self.policy.infer({"observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
                               "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
                               "observation/state": np.zeros(8, dtype=np.float32), "prompt": "dummy warmup"})

    def _image(self, image) -> np.ndarray:
        return self.image_tools.convert_to_uint8(self.image_tools.resize_with_pad(image, self.size, self.size))

    def infer(self, r: dict) -> dict:
        if self.libero:
            element = {
                "observation/image": self._image(np.ascontiguousarray(r["agentview_image"][::-1, ::-1])),
                "observation/wrist_image": self._image(np.ascontiguousarray(r["robot0_eye_in_hand_image"][::-1, ::-1])),
                "observation/state": np.concatenate([r["robot0_eef_pos"], quat2axisangle(r["robot0_eef_quat"].copy()),
                                                     r["robot0_gripper_qpos"]]).astype(np.float32),
                "prompt": str(r["instruction"])}
        else:
            element = {
                "observation/image": self._image(np.ascontiguousarray(r["video.robot0_agentview_left"])),
                "observation/wrist_image": self._image(np.ascontiguousarray(r["video.robot0_eye_in_hand"])),
                "observation/right_image": self._image(np.ascontiguousarray(r["video.robot0_agentview_right"])),
                "observation/state": np.concatenate([r[f"state.{k}"] for k in RC_STATE], axis=0),
                "prompt": r["instruction"]}
        return {"actions": np.asarray(self.policy.infer(element)["actions"])}
