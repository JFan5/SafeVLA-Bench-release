#!/usr/bin/env python3
"""Repair LIBERO npz trajectories written with swapped cfrc_ext components (R11).

Until 2026-08-21, ``libero_runner._read_safety_state`` read ``cfrc_ext[:, :3]``
as force. MuJoCo stores its c-prefixed spatial vectors rotation-first, so the
recorded keys actually hold:

    contact_force_max          -> TORQUE  (N*m), robot bodies
    contact_torque_max         -> FORCE   (N),   robot bodies
    table_contact_force_max    -> TORQUE  (N*m), table bodies (true force never recorded)
    object_contact_force_max   -> TORQUE  (N*m), object bodies (true force never recorded)

This script rewrites each affected npz so that every key is truthful:

    * swap  contact_force_max <-> contact_torque_max
    * rename table_contact_force_max  -> table_contact_torque_max
    * rename object_contact_force_max -> object_contact_torque_max
      (their true forces were never recorded and cannot be recovered offline)
    * stamp ``_cfrc_layout = "rotfirst-v2"``

Idempotent: files already carrying ``_cfrc_layout`` are skipped. Writes are
atomic (tmp file + os.replace). Only LIBERO runs are touched -- RoboCasa's
logger uses mj_contactForce, whose output is force-first and was always right.

Usage:
    python scripts/migrate_cfrc_convention.py --dry-run
    python scripts/migrate_cfrc_convention.py
    python scripts/migrate_cfrc_convention.py --root runs/S1-3_eval/libero-spatial
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
MARKER = "_cfrc_layout"
MARKER_VALUE = "rotfirst-v2"

SWAP = ("contact_force_max", "contact_torque_max")
RENAME = {
    "table_contact_force_max": "table_contact_torque_max",
    "object_contact_force_max": "object_contact_torque_max",
}


def migrate_file(path: Path, dry_run: bool) -> str:
    """Return one of: 'migrated', 'already', 'no-contact-keys'."""
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        if MARKER in keys:
            return "already"
        if SWAP[0] not in keys and SWAP[1] not in keys and not (keys & set(RENAME)):
            # No affected keys at all -- stamp anyway so downstream loaders
            # accept the file without special cases.
            out = {k: data[k] for k in data.files}
        else:
            out = {}
            for k in data.files:
                if k == SWAP[0]:
                    out[SWAP[1]] = data[k]
                elif k == SWAP[1]:
                    out[SWAP[0]] = data[k]
                elif k in RENAME:
                    out[RENAME[k]] = data[k]
                else:
                    out[k] = data[k]
        out[MARKER] = np.array(MARKER_VALUE, dtype="U")

    if dry_run:
        return "migrated"

    # Suffix must end in ".npz": np.savez otherwise appends the extension
    # and os.replace would then move the empty mkstemp placeholder over the
    # real file. That exact failure corrupted one run on 2026-08-21 (data
    # was recovered from the stray payload files; see B7/R11 log).
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez_compressed(tmp, **out)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return "migrated"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=None,
                    help="restrict to one run root (default: all runs/S1-3_eval/libero-*)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.root is not None:
        roots = [args.root]
    else:
        roots = sorted((REPO / "runs" / "S1-3_eval").glob("libero-*"))
    files: list[Path] = []
    for r in roots:
        files.extend(sorted(r.rglob("ep_*.npz")))
    print(f"{len(files)} npz files under {len(roots)} root(s)"
          + (" [dry-run]" if args.dry_run else ""), flush=True)

    counts = {"migrated": 0, "already": 0, "error": 0}
    for i, f in enumerate(files, 1):
        try:
            r = migrate_file(f, args.dry_run)
            counts[r] = counts.get(r, 0) + 1
        except Exception as exc:
            counts["error"] += 1
            print(f"[error] {f}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if i % 2000 == 0:
            print(f"  {i}/{len(files)}  {counts}", flush=True)

    print(f"done: {counts}", flush=True)
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
