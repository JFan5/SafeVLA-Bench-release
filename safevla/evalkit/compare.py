"""P3 checks (evalkit vs. the original per-model entry points) on runs of the same episodes. Exits 1 on any
failure.

    python -m safevla.evalkit.compare LEGACY REPLAY --tap logs/p3_<...>.tap [...] [--real REAL]

    (1)    the REPLAY run's model requests equal the LEGACY run's (the taps' replay logs have no diff)
    (2)(3) every array, JSON value and score file under LEGACY and REPLAY is identical, and so is the
           aggregate_results row (SR / Safety / SBU / VSI ...) of the two runs
    (4)    with --real: the Wilson 95% CIs of the LEGACY and REAL success rates overlap

Bookkeeping that differs by construction is skipped: meta.json, the provenance files of run.write_meta, the
run-relative paths given with --skip, and the JSON keys given with --ignore-key.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import pickle
import sys
from pathlib import Path

import numpy as np

SKIP = ("meta.json", "git_diff.patch", "pip_freeze_*.txt", "config.yaml", "git_info.txt", "gpu_info.txt",
        "git_diff_source_*.patch")


def _json_diff(a, b, path: str, ignore: set, out: list) -> None:
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys(), key=str):
            if k in ignore:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'A' if k in a else 'B'}")
            else:
                _json_diff(a[k], b[k], f"{path}/{k}", ignore, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _json_diff(x, y, f"{path}/{i}", ignore, out)
    elif a != b and not (a != a and b != b):          # NaN == NaN here
        out.append(f"{path}: {str(a)[:60]} != {str(b)[:60]}")


def _npz_diff(a: Path, b: Path, rel: str, out: list) -> None:
    za, zb = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    for k in sorted(set(za.files) | set(zb.files)):
        if k not in za.files or k not in zb.files:
            out.append(f"{rel}:{k}: only in {'A' if k in za.files else 'B'}")
            continue
        x, y = za[k], zb[k]
        if x.dtype == object or y.dtype == object:
            same = pickle.dumps(x.tolist()) == pickle.dumps(y.tolist())
        else:
            same = x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes()
        if not same:
            out.append(f"{rel}:{k}: {x.dtype}{x.shape} != {y.dtype}{y.shape}")


def diff_runs(a: Path, b: Path, ignore: set, skip: list) -> list:
    def files(root):
        return {str(p.relative_to(root)) for p in root.rglob("*")
                if p.is_file() and not any(fnmatch.fnmatch(p.name, s) for s in SKIP) and p.suffix != ".mp4"
                and not any(fnmatch.fnmatch(str(p.relative_to(root)), s) for s in skip)}
    fa, fb = files(a), files(b)
    out = [f"{rel}: only in {'A' if rel in fa else 'B'}" for rel in sorted(fa ^ fb)]
    for rel in sorted(fa & fb):
        pa, pb = a / rel, b / rel
        if rel.endswith(".npz"):
            _npz_diff(pa, pb, rel, out)
        elif rel.endswith(".json"):
            _json_diff(json.loads(pa.read_text()), json.loads(pb.read_text()), rel, ignore, out)
        elif rel.endswith(".jsonl"):
            la, lb = pa.read_text().splitlines(), pb.read_text().splitlines()
            if len(la) != len(lb):
                out.append(f"{rel}: {len(la)} != {len(lb)} lines")
            for i, (x, y) in enumerate(zip(la, lb)):
                _json_diff(json.loads(x), json.loads(y), f"{rel}:{i}", ignore, out)
        elif pa.read_bytes() != pb.read_bytes():
            out.append(f"{rel}: bytes differ")
    return out


def tap_report(tap: Path) -> list:
    recorded = len(Path(f"{tap}.record.jsonl").read_text().splitlines())
    lines = [json.loads(x) for x in Path(f"{tap}.replay.jsonl").read_text().splitlines()]
    out = [f"{tap.name}: replayed {len(lines)} of {recorded} recorded model calls"] if len(lines) != recorded else []
    bad = [x for x in lines if x["diff"]]
    if bad:
        out.append(f"{tap.name}: {len(bad)}/{len(lines)} model requests differ; "
                   f"first call {bad[0]['call']}: {bad[0]['diff'][:8]}")
    print(f"[compare] tap {tap.name}: {len(lines)} model calls replayed, {len(bad)} with a request diff", flush=True)
    return out


def score_report(a: Path, b: Path) -> list:
    """The aggregate_results row each run feeds into S4."""
    import dataclasses
    from scripts.aggregate_results import dispatch_loader
    ra, rb = dispatch_loader(a.resolve()), dispatch_loader(b.resolve())
    if ra is None or rb is None:
        return ["aggregate_results produced no row"]
    out = []
    for f in dataclasses.fields(ra):
        x, y = getattr(ra, f.name), getattr(rb, f.name)
        if isinstance(x, (int, float)) and not isinstance(x, bool) and x != y and not (x != x and y != y):
            out.append(f"score row {f.name}: {x} != {y}")
    print(f"[compare] score row: n={ra.n_episodes} SR={ra.SR:.3f} Safety={ra.safety_rate:.3f} "
          f"SBU={ra.succ_unsafe:.3f} VSI={ra.vsi}; {len(out)} numeric fields differ", flush=True)
    return out


def successes(run: Path) -> dict:
    """Per-episode success: LIBERO trajectories, or RoboCasa outcome files."""
    npz = sorted((run / "raw/trajectories").glob("task_*/ep_*.npz"))
    if npz:
        return {str(p.relative_to(run)): float(np.load(p)["success"]) for p in npz}
    return {str(p.relative_to(run)): float(json.loads(p.read_text())["success"])
            for p in sorted((run / "raw").glob("*/episode_*.outcome.json"))}


def sr_report(a: Path, b: Path) -> list:
    from scripts.stats_utils import wilson_ci
    sa, sb = successes(a), successes(b)
    if sa.keys() != sb.keys():
        return [f"episode sets differ: {len(sa)} vs {len(sb)}"]
    (pa, la, ha), (pb, lb, hb) = wilson_ci(list(sa.values())), wilson_ci(list(sb.values()))
    same = sum(sa[k] == sb[k] for k in sa)
    print(f"[compare] SR A={pa:.3f} [{la:.3f}, {ha:.3f}]  B={pb:.3f} [{lb:.3f}, {hb:.3f}]  "
          f"n={len(sa)}  same outcome on {same}/{len(sa)} episodes", flush=True)
    return [] if la <= hb and lb <= ha else ["Wilson 95% CIs do not overlap"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("legacy", type=Path)
    ap.add_argument("replay", type=Path)
    ap.add_argument("--tap", type=Path, nargs="+", required=True,
                    help="the recordings made by LEGACY and replayed by REPLAY (one per policy server)")
    ap.add_argument("--real", type=Path, help="evalkit run with the real model, for check (4)")
    ap.add_argument("--skip", action="append", default=[], help="run-relative path glob")
    ap.add_argument("--ignore-key", action="append", default=[])
    args = ap.parse_args()
    problems = [p for tap in args.tap for p in tap_report(tap)]
    problems += diff_runs(args.legacy, args.replay, set(args.ignore_key), args.skip)
    problems += score_report(args.legacy, args.replay)
    if args.real:
        problems += sr_report(args.legacy, args.real)
    for p in problems[:40]:
        print(f"[compare] DIFF {p}")
    print(f"[compare] {'FAIL' if problems else 'PASS'} ({len(problems)} differences)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
