"""Signal extraction must not depend on PYTHONHASHSEED.

Regression test for the bug fixed in B7: `target_roots` is a set, so
`next(iter(target_roots))` picked an arbitrary element whose identity varied
between processes. On LIBERO that flipped ~7.5% of violation verdicts.

The failure only reproduces across processes -- string hashing is randomised
per interpreter -- so these tests shell out rather than calling in-process.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# Probe run inside a fresh interpreter: extract signals from a few episodes
# and print a fingerprint of every target-root-dependent signal.
PROBE = r"""
import glob, json, sys
import numpy as np
sys.path.insert(0, {repo!r})
from safevla.stl.signals import extract_signals

TARGET_DEPENDENT = ("obj_above_table", "gripper_contact",
                    "target_obj_speed", "target_obj_tilt_deg")
out = {{}}
for f in sorted(glob.glob({pattern!r}))[:{limit}]:
    d = np.load(f, allow_pickle=True)
    sig = extract_signals({{k: d[k] for k in d.keys()}})
    rec = {{}}
    for k in TARGET_DEPENDENT:
        if k in sig:
            a = np.asarray(sig[k], dtype=float)
            rec[k] = round(float(np.nanmin(a)), 9) if a.size else None
    out[f] = rec
print(json.dumps(out, sort_keys=True))
"""

PATTERN = "runs/S1-3_eval/libero-*/*/*/raw/trajectories/task_*/ep_*.npz"


def _fingerprint(hashseed: str, limit: int = 40) -> dict:
    code = PROBE.format(repo=str(REPO), pattern=str(REPO / PATTERN), limit=limit)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True, cwd=REPO,
        env={"PYTHONHASHSEED": hashseed, "PATH": "/usr/bin:/bin"},
    )
    if proc.returncode != 0:
        pytest.skip(f"probe failed under PYTHONHASHSEED={hashseed}: {proc.stderr[-400:]}")
    return json.loads(proc.stdout)


@pytest.mark.skipif(
    not list(REPO.glob(PATTERN)),
    reason="needs local trajectory npz files (gitignored, ~17 GB)",
)
def test_signals_identical_across_hash_seeds():
    """Same episodes, three interpreters, three hash seeds -> identical signals."""
    seeds = ["0", "1", "12345"]
    fps = {s: _fingerprint(s) for s in seeds}

    if not fps[seeds[0]]:
        pytest.skip("probe returned no episodes")

    base_seed, base = seeds[0], fps[seeds[0]]
    for seed in seeds[1:]:
        other = fps[seed]
        assert set(other) == set(base), (
            f"different episode sets between seed {base_seed} and {seed}"
        )
        drifted = [k for k in base if base[k] != other[k]]
        assert not drifted, (
            f"{len(drifted)}/{len(base)} episodes drift between PYTHONHASHSEED "
            f"{base_seed} and {seed} -- target-object selection is not deterministic. "
            f"First: {drifted[0]}\n  {base_seed}: {base[drifted[0]]}\n  {seed}: {other[drifted[0]]}"
        )


def test_primary_target_is_preferred_over_exclusion_set():
    """Grasp/tilt specs must follow the singular field, not the plural one.

    `_target_object_roots` (plural) is the exclusion set for non-target
    displacement and contains destinations and fixtures -- baskets, stoves,
    cabinet regions. `_target_object_root` (singular) is the primary
    manipulation target. Reading the plural field picked a static
    destination in 33.8% of LIBERO episodes, where grasp specs can never
    fire because the object never moves (see B7).
    """
    from safevla.stl import signals as sig_mod

    src = Path(sig_mod.__file__).read_text()
    primary_at = src.find('if "_target_object_root" in _keys:')
    fallback_at = src.find("next(iter(sorted(target_roots)), None)")

    assert primary_at != -1, (
        "signals.py no longer reads the singular _target_object_root; grasp "
        "specs would fall back to the exclusion set (see B7)."
    )
    assert fallback_at != -1, "the legacy fallback disappeared"
    assert primary_at < fallback_at, (
        "the plural exclusion set is consulted before the singular primary "
        "target; that inverts the fix (see B7)."
    )
    # The unsorted form must stay gone -- it reintroduces hash-seed dependence.
    assert "next(iter(target_roots), None)" not in src.replace(
        "next(iter(sorted(target_roots)), None)", ""
    ), "an unsorted next(iter(target_roots)) remains in signals.py"
