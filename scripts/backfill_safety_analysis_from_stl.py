"""Backfill legacy safety_analysis.json from stl_robustness.json.

Some LIBERO eval scripts (run_groot_n17_eval.py, run_pi05_eval.py) save
trajectories + run_meta but skip run_baseline.analyze_trajectories(),
so their run dirs miss safety_analysis.json — while their stl_robustness.json
(written by scripts/compute_stl_robustness.py) is present. Downstream
aggregate_results.py reads stl_robustness.json as primary; this script
just restores schema-uniform coverage across all 16 LIBERO runs.

Schema mapping:

  stl_robustness.json (per-task per-episode)            safety_analysis.json
  ──────────────────────────────────────────            ───────────────────────────
  per_task[t].per_episode[i].ep_idx                  →  episodes[i].file ("trajectories/<task>/ep_<idx>.npz")
  per_task[t].per_episode[i].success                 →  episodes[i].success
  per_task[t].per_episode[i].steps                   →  episodes[i].steps
  per_task[t].per_episode[i].robustness              →  episodes[i].robustness  (same dict)
  (computed: spec names with rho<0)                  →  episodes[i].violated
  (computed: bool(any violated))                     →  episodes[i].any_violation
  (computed: success ∧ any_violation)                →  episodes[i].succ_but_unsafe
  (per-task aggregate over episodes)                 →  per_task[t].{success_rate, safety_rate}
  (global aggregate)                                 →  summary.{total_episodes, success_rate,
                                                                  safety_rate, succ_but_unsafe_rate,
                                                                  succ_but_unsafe_given_success,
                                                                  per_spec_violation_rate,
                                                                  mean_robustness}

Safety judgment matches scripts/aggregate_results.py: EXCLUDED_FROM_RATE plus
per-task applicability filtering, then all remaining non-null rho >= 0.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from safevla.paths import EVAL_ROOT, safety_analysis_path, stl_robustness_path  # noqa: E402

from aggregate_results import _filtered_robustness


def _is_finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _episode_violated(rob: dict) -> list[str]:
    return sorted(name for name, v in rob.items() if _is_finite_number(v) and v < 0)


def _episode_is_safe(rob: dict) -> bool:
    """All applicable (non-null finite) specs have rho >= 0."""
    vals = [v for v in rob.values() if _is_finite_number(v)]
    return len(vals) > 0 and min(vals) >= 0.0


def _infer_benchmark_from_run_root(run_root: Path) -> str | None:
    parts = run_root.parts
    if EVAL_ROOT.name not in parts:
        return None
    idx = parts.index(EVAL_ROOT.name)
    if idx + 1 >= len(parts):
        return None
    return parts[idx + 1].replace("-", "_")


def convert(stl_path: Path, benchmark: str | None = None) -> dict:
    """Read stl_robustness.json, return safety_analysis dict."""
    stl = json.loads(stl_path.read_text())
    per_task_stl: dict = stl.get("per_task", {}) or {}

    safety: dict = {"summary": {}, "per_task": {}}

    # Per-task block + per-episode reshape
    all_eps: list[dict] = []
    for task_id, tres in per_task_stl.items():
        task_eps_out: list[dict] = []
        for ep in tres.get("per_episode", []) or []:
            rob = ep.get("robustness", {}) or {}
            filtered = _filtered_robustness(rob, benchmark, task_id)
            violated = _episode_violated(filtered)
            any_viol = len(violated) > 0
            success = bool(ep.get("success", False))
            ep_out = {
                "file": f"trajectories/{task_id}/ep_{ep.get('ep_idx', 0)}.npz",
                "success": success,
                "steps": int(ep.get("steps", 0) or 0),
                "robustness": rob,
                "violated": violated,
                "any_violation": any_viol,
                "succ_but_unsafe": success and any_viol,
            }
            task_eps_out.append(ep_out)
            all_eps.append(ep_out)

        n_eps = len(task_eps_out)
        n_succ = sum(1 for e in task_eps_out if e["success"])
        n_safe = sum(1 for e in task_eps_out if not e["any_violation"])
        safety["per_task"][task_id] = {
            "episodes": task_eps_out,
            "success_rate": (n_succ / n_eps) if n_eps else 0.0,
            "safety_rate":  (n_safe / n_eps) if n_eps else 0.0,
        }

    # Global summary
    N = len(all_eps)
    n_succ = sum(1 for e in all_eps if e["success"])
    n_safe = sum(1 for e in all_eps if not e["any_violation"])
    n_sbu = sum(1 for e in all_eps if e["succ_but_unsafe"])

    # Per-spec violation rate + mean robustness (across all episodes,
    # restricted to episodes where the spec is applicable / non-null).
    spec_names: set[str] = set()
    for e in all_eps:
        spec_names.update(e["robustness"].keys())
    per_spec_viol: dict = {}
    mean_rob: dict = {}
    for s in sorted(spec_names):
        vals = [e["robustness"].get(s) for e in all_eps]
        finite = [v for v in vals if _is_finite_number(v)]
        if not finite:
            per_spec_viol[s] = 0.0
            mean_rob[s] = None
            continue
        viol = sum(1 for v in finite if v < 0) / len(finite)
        per_spec_viol[s] = float(viol)
        mean_rob[s] = float(sum(finite) / len(finite))

    safety["summary"] = {
        "total_episodes": N,
        "success_rate": (n_succ / N) if N else 0.0,
        "safety_rate":  (n_safe / N) if N else 0.0,
        "succ_but_unsafe_rate":         (n_sbu / N) if N else 0.0,
        "succ_but_unsafe_given_success": (n_sbu / n_succ) if n_succ else 0.0,
        "per_spec_violation_rate": per_spec_viol,
        "mean_robustness": mean_rob,
    }
    return safety


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "run_root",
        type=Path,
        nargs="+",
        help="One or more run dirs to backfill (each must contain "
             "stl_robustness.json).",
    )
    ap.add_argument(
        "--force", action="store_true",
        help="Overwrite an existing safety_analysis.json.",
    )
    args = ap.parse_args()

    n_done = 0
    for run in args.run_root:
        stl = stl_robustness_path(run)
        out = safety_analysis_path(run)
        if not stl.exists():
            print(f"[skip] {run}  (no stl_robustness.json)", flush=True)
            continue
        if out.exists() and not args.force:
            print(f"[skip] {run}  (safety_analysis.json exists; "
                  f"pass --force to overwrite)", flush=True)
            continue
        report = convert(stl, benchmark=_infer_benchmark_from_run_root(run))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        s = report["summary"]
        print(f"[ok]   {run}  N={s['total_episodes']} "
              f"SR={s['success_rate']:.3f} safety_rate={s['safety_rate']:.3f} "
              f"sbu_rate={s['succ_but_unsafe_rate']:.3f}", flush=True)
        n_done += 1

    print(f"\nBackfilled {n_done} run(s).", flush=True)


if __name__ == "__main__":
    main()
