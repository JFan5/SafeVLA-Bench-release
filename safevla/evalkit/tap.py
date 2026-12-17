"""Record / replay the model call, for the P3 equivalence check (see safevla/evalkit/compare.py).

    SAFEVLA_TAP=record,<file>   every call of the adapter's TARGETS entry appends its return value to <file>
                                and one digest per data leaf of its arguments to <file>.record.jsonl
    SAFEVLA_TAP=replay,<file>   returns the recorded values in order instead of running the model, and writes
                                one line per call to <file>.replay.jsonl naming the argument leaves whose
                                bytes differ from the recording

Replaying one arm's model outputs into the other makes the two arms see identical actions, so every
request and every env step can be compared byte for byte. Only data leaves (arrays, tensors, str,
numbers) are compared; other objects (the model itself, a config) count by type name.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import pickle

import numpy as np

TARGETS = {
    "openpi": "openpi.policies.policy:Policy.infer",
    "gr00t": "gr00t.policy.gr00t_policy:Gr00tPolicy._get_action",
    "lerobot": "lerobot.policies.smolvla.modeling_smolvla:SmolVLAPolicy.select_action",
    "openvla_oft": "experiments.robot.robot_utils:get_action",
}


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from _leaves(x[k], f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{path}/{i}")
    elif type(x).__module__ == "torch" and type(x).__name__ == "Tensor":
        import torch
        t = x.detach().cpu().contiguous()
        yield path, f"pt {t.dtype} {tuple(t.shape)}".encode() + t.flatten().view(torch.uint8).numpy().tobytes()
    elif isinstance(x, (np.ndarray, np.generic)):
        a = np.asarray(x)
        if a.dtype == object:
            yield from _leaves(a.tolist(), path)
        else:
            yield path, f"np {a.dtype.str} {a.shape}".encode() + np.ascontiguousarray(a).tobytes()
    elif isinstance(x, (str, bytes, int, float, bool, type(None))):
        yield path, repr(x).encode()
    else:
        yield path, f"obj {type(x).__qualname__}".encode()


def digests(args, kwargs) -> dict:
    return {p: hashlib.sha256(b).hexdigest() for p, b in _leaves({"args": list(args), "kwargs": kwargs})}


def load(path: str) -> list:
    records = []
    with open(path, "rb") as f:
        while True:
            try:
                records.append(pickle.load(f))
            except EOFError:
                return records


def install(adapter: str, seed: int | None = None) -> None:
    """``seed``: the server's seed, filled into a ``{seed}`` in the path (one recording per RoboCasa worker)."""
    spec = os.environ.get("SAFEVLA_TAP")
    if not spec:
        return
    mode, path = spec.split(",", 1)
    path = path.format(seed=seed)
    module, attr = TARGETS[adapter].split(":")
    owner = importlib.import_module(module)
    *parents, name = attr.split(".")
    for p in parents:
        owner = getattr(owner, p)
    original = getattr(owner, name)
    if mode == "record":
        out_file, log = open(path, "ab"), open(path + ".record.jsonl", "a")

        def tapped(*args, **kwargs):
            log.write(json.dumps(digests(args, kwargs)) + "\n")   # before the call: models may edit inputs in place
            log.flush()
            out = original(*args, **kwargs)
            pickle.dump(out, out_file)
            out_file.flush()
            return out
    elif mode == "replay":
        outs = load(path)
        want = [json.loads(x) for x in open(path + ".record.jsonl")]
        log = open(path + ".replay.jsonl", "w")
        calls = [0]

        def tapped(*args, **kwargs):
            i = calls[0]
            calls[0] += 1
            if i >= len(outs):
                raise RuntimeError(f"call {i}: the recording {path} has only {len(outs)} calls")
            got = digests(args, kwargs)
            diff = sorted(k for k in got.keys() | want[i].keys() if got.get(k) != want[i].get(k))
            log.write(json.dumps({"call": i, "diff": diff}) + "\n")
            log.flush()
            return outs[i]
    else:
        raise ValueError(f"SAFEVLA_TAP mode must be record|replay, got {mode!r}")
    setattr(owner, name, tapped)
    print(f"[tap] {mode} {TARGETS[adapter]} -> {path}", flush=True)
