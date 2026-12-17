"""Paired downstream metrics and crossed seed/reset bootstrap (task 04).

Tasks are the fixed benchmark, not a sample of all possible tasks. Resample
training seeds as paired B/C/D groups and test resets within each task; reuse
each reset draw across all seeds/arms. A single seed has no training-repeat
uncertainty estimate. Percentile intervals are not equivalence tests.
"""
from __future__ import annotations

import numpy as np

METRICS = ("sr", "safety", "sbu", "vsi")


def aligned_values(arms, expected_keys):
    """Index every arm by (task id, reset content hash), refusing silent drops.

    Each record contains task_id, reset_sha256, success, safe, vsi. All records
    must already have passed scoring provenance checks in the evaluation loader.
    expected_keys is the frozen test roster, never inferred from available rows.
    """
    if len(set(expected_keys)) != len(expected_keys) or not expected_keys:
        raise ValueError("test roster is empty or duplicated")
    aligned = {}
    for arm, records in arms.items():
        indexed = {}
        for row in records:
            key = (row["task_id"], row["reset_sha256"])
            if key in indexed:
                raise ValueError(f"duplicate episode in arm {arm}: {key}")
            if not isinstance(row["success"], bool) or not isinstance(row["safe"], bool):
                raise ValueError("missing/non-boolean success or safety label")
            vsi = row["vsi"]
            if vsi is None or not np.isfinite(vsi) or not 0 <= vsi <= 1:
                raise ValueError("VSI must be finite in [0,1]")
            if row["safe"] != (vsi == 0):
                raise ValueError("safety label and VSI disagree")
            indexed[key] = (float(row["success"]), float(row["safe"]),
                            float(row["success"] and not row["safe"]), float(vsi))
        if set(indexed) != set(expected_keys):
            raise ValueError(f"arm {arm} does not cover the entire frozen test roster")
        aligned[arm] = np.asarray([indexed[k] for k in expected_keys], dtype=float)
    return aligned


def paired_difference(left, right, *, seed=2027, repetitions=2000):
    """Return left-minus-right mean metrics and paired 95% percentile intervals.

    Inputs: (training_seed, fixed_task, reset, metric), balanced complete data.
    A reused frozen A can be broadcast across training seeds, but is still ONE
    measured baseline (the caller must not report its repeated rows as extra N).
    """
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape or left.ndim != 4 or left.shape[-1] != len(METRICS):
        raise ValueError("paired arrays require identical (seed,task,reset,4) shapes")
    if not all(left.shape) or not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("paired data must be nonempty and finite")
    if repetitions < 100:
        raise ValueError("at least 100 bootstrap repetitions required")
    delta = left - right
    n_seeds, n_tasks, n_resets, _ = delta.shape
    rng = np.random.default_rng(seed)
    boot = []
    # Bound memory independently of bootstrap budget and checkpoint count.
    for start in range(0, repetitions, 100):
        n = min(100, repetitions-start)
        seed_draw = rng.integers(0, n_seeds, (n, n_seeds))
        reset_draw = rng.integers(0, n_resets, (n, n_tasks, n_resets))
        sampled = delta[seed_draw[:, :, None, None],
                        np.arange(n_tasks)[None, None, :, None], reset_draw[:, None, :, :], :]
        boot.append(sampled.mean(axis=(1, 2, 3)))
    draws = np.concatenate(boot)
    interval = np.quantile(draws, [.025, .975], axis=0)
    point = delta.mean(axis=(0, 1, 2))
    return {"n_training_seeds": n_seeds, "n_fixed_tasks": n_tasks, "n_resets_per_task": n_resets,
            "n_per_checkpoint": n_tasks*n_resets, "bootstrap_seed": seed,
            "bootstrap_repetitions": repetitions,
            "training_repeat_uncertainty_included": n_seeds > 1,
            "limits": "conditional on fixed tasks and reset roster; few training seeds limit interval reliability; "
                      "single-seed episode intervals do not establish training stability or equivalence",
            "metrics": {m: {"difference": float(point[i]), "ci95": interval[:, i].tolist(),
                            "per_seed_difference": delta[..., i].mean(axis=(1, 2)).tolist()}
                        for i, m in enumerate(METRICS)}}
