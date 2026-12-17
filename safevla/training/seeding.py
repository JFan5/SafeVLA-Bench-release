"""Reproducible RNG streams and disjoint, content-addressed LIBERO resets."""
from contextlib import contextmanager
import hashlib
import os
import random

import numpy as np
import torch


def seed_everything(seed: int) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return {"seed": seed, "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
            "limitations": "MuJoCo/EGL and GPU kernels may differ across hardware; "
                           "bitwise CUDA determinism is not guaranteed. Set PYTHONHASHSEED before launch."}


@contextmanager
def isolated_rng():
    py, np_state, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    gpu = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu)
        if gpu is not None:
            torch.cuda.set_rng_state_all(gpu)


def state_hash(state) -> str:
    return hashlib.sha256(np.asarray(state, dtype="<f8").tobytes()).hexdigest()


def official_init_states(benchmark, task_id):
    """Read LIBERO's NumPy reset arrays with PyTorch's restricted unpickler.

    Scope the known NumPy types locally; keep weights_only enabled and leave
    the installed LIBERO and torch defaults unchanged.
    """
    try:
        from numpy._core import multiarray
    except ImportError:  # NumPy 1.x environments
        from numpy.core import multiarray
    numpy_globals = [np.ndarray, np.dtype, type(np.dtype("float64")), type(np.dtype("float32")),
                     (multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                     (multiarray.scalar, "numpy.core.multiarray.scalar"),
                     (multiarray._reconstruct, "numpy._core.multiarray._reconstruct"),
                     (multiarray.scalar, "numpy._core.multiarray.scalar")]
    with torch.serialization.safe_globals(numpy_globals):
        return benchmark.get_task_init_states(task_id)


def build_reset_manifest(benchmark, task_ids, seed: int, validation: int, test: int) -> dict:
    """Split unique official init states once; duplicates cannot cross splits.

    Split seed is separate from training seed, keeping the held-out population
    fixed across all arms and subsequent paired training seeds.
    """
    if validation < 1 or test < 1:
        raise ValueError("validation and final test must both be nonempty")
    manifest = {"version": "libero-official-disjoint-v1", "split_seed": seed, "tasks": {}}
    for tid in sorted(task_ids):
        states = official_init_states(benchmark, tid)
        unique = {}
        for idx, state in enumerate(states):
            unique.setdefault(state_hash(state), idx)
        if len(unique) <= validation + test:
            raise ValueError(f"task {tid}: not enough unique initial states for three splits")
        indices = np.random.default_rng(np.random.SeedSequence([seed, tid])).permutation(list(unique.values()))
        splits = {"validation": indices[:validation], "test": indices[validation:validation + test],
                  "train": indices[validation + test:]}
        manifest["tasks"][str(tid)] = {
            split: [{"index": int(i), "sha256": state_hash(states[i])} for i in ids]
            for split, ids in splits.items()}
    return manifest


def resolve_reset(manifest, benchmark, task_id, split, ordinal):
    if split not in ("train", "validation"):
        raise ValueError("training collector may only access train/validation resets")
    records = manifest["tasks"][str(task_id)][split]
    if split == "validation" and ordinal >= len(records):
        raise ValueError("validation episode count exceeds frozen reset manifest")
    record = records[ordinal % len(records)]
    state = official_init_states(benchmark, task_id)[record["index"]]
    if state_hash(state) != record["sha256"]:
        raise ValueError("LIBERO initial state changed since manifest freeze")
    return dict(record), np.asarray(state).copy()
