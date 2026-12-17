"""Zero-action policy for exercising the pipeline end to end without a model."""
from __future__ import annotations

import numpy as np

ROBOCASA_ACTION = {"action.end_effector_position": 3, "action.end_effector_rotation": 3,
                   "action.gripper_close": 1, "action.base_motion": 4, "action.control_mode": 1}


class Client:
    def __init__(self, cfg: dict, benchmark: str):
        self.family = benchmark.split("-")[0]

    def request(self, obs: dict) -> dict:
        return {"instruction": obs["instruction"], "t": obs["t"]}

    def actions(self, reply: dict) -> list:
        chunk = reply["actions"]
        if self.family == "libero":
            return list(chunk)                       # 7-d, LIBERO gripper convention (-1 = open)
        return [{key: np.zeros(dim, np.float32) for key, dim in ROBOCASA_ACTION.items()} for _ in chunk]


class Server:
    def __init__(self, cfg: dict, benchmark: str, seed: int):
        self.horizon = cfg["chunk"]

    def infer(self, request: dict) -> dict:
        chunk = np.zeros((self.horizon, 7))
        chunk[:, -1] = -1.0
        return {"actions": chunk}
