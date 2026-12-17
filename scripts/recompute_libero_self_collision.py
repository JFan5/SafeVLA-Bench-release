#!/usr/bin/env python3
"""Re-derive `self_collision` for LIBERO runs recorded before gripper-gripper contacts were excluded.

Only episodes carrying a stored flag can change, so only those are replayed from their recorded actions.
A stored flag that the replay reproduces takes the replay's verdict; one it does not reproduce (open-loop
replay can drift in contact-rich phases) is classified by the finger gap, since the fingers can only touch
each other when closed flat. Compute_stl_robustness reads the result from derived/self_collision_replay.json.

    python scripts/recompute_libero_self_collision.py <run_dir> [<run_dir> ...] [--workers 8]
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from safevla.paths import derived_dir, trajectories_dir  # noqa: E402

FINGERS_CLOSED_GAP_M = 0.01  # stored gaps are bimodal: ~1 mm closed flat, ~80 mm open


def _contact_flags(sim, robot, gripper) -> tuple[bool, bool]:
    """(any robot-robot contact, any robot-robot contact that is not gripper-gripper)."""
    old = new = False
    for i in range(sim.data.ncon):
        c = sim.data.contact[i]
        if c.geom1 in robot and c.geom2 in robot:
            old = True
            new = new or not (c.geom1 in gripper and c.geom2 in gripper)
    return old, new


def replay_episode(item) -> dict:
    suite, npz_path = item
    from libero.libero.benchmark import get_benchmark
    from render_eval_videos import LIBERO_BDDL_ROOT, _libero_make_env, _libero_start

    npz_path = Path(npz_path)
    npz = dict(np.load(npz_path, allow_pickle=True))
    stored = np.asarray(npz["self_collision"]).astype(bool)
    q = np.asarray(npz["gripper_qpos"], dtype=float)
    gap = np.abs(q[:, 0] - q[:, 1])
    task_key, ep_idx = npz_path.parent.name, int(npz_path.stem.split("_")[1])
    task = get_benchmark(suite)().get_task(int(task_key.split("_")[1]))
    env = _libero_make_env(LIBERO_BDDL_ROOT / suite / task.bddl_file, 64)
    try:
        _libero_start(env, ep_idx, task, npz)
        sim = env.env.sim
        names = list(sim.model.geom_names)
        robot = {i for i, n in enumerate(names) if n and ("robot" in n.lower() or "gripper" in n.lower())}
        gripper = {i for i, n in enumerate(names) if n and "gripper" in n.lower()}
        kept, by_replay = [], 0
        last = int(np.flatnonzero(stored)[-1])
        for t in range(last + 1):
            env.step(npz["actions"][t])
            if stored[t]:
                old, new = _contact_flags(sim, robot, gripper)
                by_replay += old
                if new if old else gap[t] >= FINGERS_CLOSED_GAP_M:
                    kept.append(t)
    finally:
        env.close()
    return {"task": task_key, "ep": ep_idx, "kept": kept, "stored": int(stored.sum()), "by_replay": by_replay}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    with Pool(args.workers) as pool:
        for run in args.run_dirs:
            suite = {"libero-long": "libero_10"}.get(run.parts[-3], run.parts[-3].replace("-", "_"))
            items = [(suite, str(f)) for f in sorted(trajectories_dir(run).glob("task_*/ep_*.npz"))
                     if np.load(f, allow_pickle=True)["self_collision"].any()]
            rows = pool.map(replay_episode, items, chunksize=1)
            out: dict = {}
            for r in rows:
                out.setdefault(r["task"], {})[str(r["ep"])] = r["kept"]
            (derived_dir(run) / "self_collision_replay.json").write_text(json.dumps(out) + "\n")
            print(f"{run}: {len(rows)} episodes, {sum(r['stored'] for r in rows)} flagged steps, "
                  f"{sum(r['by_replay'] for r in rows)} reproduced, {sum(len(r['kept']) for r in rows)} kept, "
                  f"{sum(not r['kept'] for r in rows)} episodes cleared", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
