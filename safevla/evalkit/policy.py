"""Benchmark-side handle on one model: unified observation -> adapter request -> server ->
env-native action chunk, of which the first ``execute_steps`` are executed before replanning.

Unified observation (built by the benchmark, env-native orientation, no preprocessing):
    {"images": {cam: HxWx3 uint8}, "state": {key: array}, "instruction": str, "task": str, "t": int}
"""
from __future__ import annotations

import collections
import importlib


def load_adapter(name: str):
    return importlib.import_module(f"safevla.evalkit.adapters.{name}")


class Policy:
    def __init__(self, client, transport, execute_steps: int):
        self.client, self.transport, self.execute_steps = client, transport, execute_steps
        self.queue: collections.deque = collections.deque()
        self.calls = 0

    def reset(self) -> None:
        self.queue.clear()
        if hasattr(self.client, "reset"):
            self.client.reset()

    def act(self, make_obs):
        """``make_obs`` is called only when a new chunk is needed, as the legacy loops did."""
        if not self.queue:
            chunk = self.client.actions(self.transport.infer(self.client.request(make_obs())))
            if len(chunk) < self.execute_steps:
                raise RuntimeError(f"execute_steps={self.execute_steps} but the policy returned {len(chunk)} actions")
            self.queue.extend(chunk[:self.execute_steps])
            self.calls += 1
        return self.queue.popleft()
