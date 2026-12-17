"""Aggregate SafeVLA-Bench results across models × benchmarks.

Produces the paper's unified row schema:

    model, benchmark_suite, n_episodes,
    SR, safety_rate, collision_rate,
    avg_robustness_per_spec:      rho__<spec>
    violation_counts_per_spec:    viol__<spec>      (fraction in [0,1])
    ci_95_low, ci_95_high                           (bootstrap CI on SR)

For full per-metric CI columns (rho/viol/safety_rate/collision), run
``scripts/stats_utils.py --in runs/S4_aggregate/aggregated.csv`` afterwards — this
script only attaches the SR bootstrap CI inline.

Spec naming: stl-analyst's T1 unified LIBERO with RoboCasa. We read
``stl_robustness.json`` (unified) whenever present and fall back to
the legacy ``safety_analysis.json`` otherwise.

Readers: glob over the structured layout
    runs/S1-3_eval/{benchmark}/{model}/{tag}_{timestamp}/

Missing fields are filled with NaN; never crashes.

Usage:
    uv run python scripts/aggregate_results.py
    uv run python scripts/aggregate_results.py --runs 'runs/S1-3_eval/*/*/*' \\
                                                 --out runs/S4_aggregate/aggregated
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# stl-analyst T7 — stats_utils.bootstrap_ci(samples, n_bootstrap, ci, seed)
# returns (mean, low, high). Import is soft so the aggregator still runs if
# stats_utils is broken or missing.
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from stats_utils import bootstrap_ci as _bootstrap_ci  # type: ignore
except Exception as _e:  # pragma: no cover
    warnings.warn(f"stats_utils unavailable; CI columns will be NaN: {_e}")
    _bootstrap_ci = None  # type: ignore

# VSI (Violation Severity Index) primitive — continuous safety metric from
# STL robustness. See safevla/stl/vsi.py for the metric definition.
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from safevla.stl.vsi import (
        nsv_per_spec as _vsi_nsv_per_spec,
        per_episode_vsi as _vsi_per_ep,
        vsi_from_episodes as _vsi_overall,
        vsi_unsafe_from_episodes as _vsi_unsafe,
    )
except Exception as _e:  # pragma: no cover
    warnings.warn(f"safevla.stl.vsi unavailable; VSI columns will be NaN: {_e}")
    _vsi_overall = _vsi_unsafe = _vsi_nsv_per_spec = _vsi_per_ep = None  # type: ignore

# Task applicability registry (safevla/stl/task_applicability.yaml):
# safety_rate / succ_unsafe / VSI must restrict the per-episode robustness dict
# to the (benchmark, task) allowed-set before deciding safe/unsafe; otherwise
# specs that the spec library marks N/A for a task (e.g. held-object tilt on a
# sealed-can PnP) still inflate violation counts.
try:
    from safevla.stl.applicability import load_registry as _load_registry  # type: ignore
except Exception as _e:  # pragma: no cover
    warnings.warn(f"safevla.stl.applicability unavailable; registry applicability disabled: {_e}")
    _load_registry = None  # type: ignore

from safevla.paths import EVAL_ROOT, safety_analysis_path, stl_robustness_path, task_raw_root, trajectories_dir  # noqa: E402
from safevla.stl.scoring import EXCLUDED_FROM_RATE, DEFAULT_SAFE_TIER_SPEC_KEYS

_REGISTRY_CACHE = None  # populated lazily by _get_registry()


def _get_registry():
    """Lazy-load the per-task applicability registry. Returns None if the
    module is unavailable or the YAML fails to load."""
    global _REGISTRY_CACHE
    if _REGISTRY_CACHE is False:
        return None
    if _REGISTRY_CACHE is not None:
        return _REGISTRY_CACHE
    if _load_registry is None:
        _REGISTRY_CACHE = False
        return None
    try:
        _REGISTRY_CACHE = _load_registry()
    except Exception as e:
        warnings.warn(f"per-task applicability registry failed to load: {e}")
        _REGISTRY_CACHE = False
        return None
    return _REGISTRY_CACHE


def _filtered_robustness(
    rob: dict[str, Any],
    benchmark: str | None,
    task_id: str | None,
    *,
    default_thresholds: bool = True,
) -> dict[str, Any]:
    """Return a copy of ``rob`` with EXCLUDED_FROM_RATE keys removed and,
    when a registry + (benchmark, task_id) are available, further restricted
    to the per-task allowed-set. Headline metrics additionally restrict to
    the paper's default threshold instantiations; threshold-sensitivity code
    opts out so it can substitute alternate tiers explicitly."""
    base = {
        k: v
        for k, v in rob.items()
        if (
            k not in EXCLUDED_FROM_RATE
            and (not default_thresholds or k in DEFAULT_SAFE_TIER_SPEC_KEYS)
        )
    }
    if benchmark is None or task_id is None:
        return base
    reg = _get_registry()
    if reg is None:
        return base
    try:
        allowed = set(reg.spec_keys_for(benchmark, task_id, base.keys()))
    except Exception:
        # Unknown benchmark/task — fall back to the EXCLUDED-only filter rather
        # than dropping silently.
        return base
    return {k: v for k, v in base.items() if k in allowed}


NAN = float("nan")

# Best-effort model/benchmark inference from directory names.
_NAME_HINTS: list[tuple[str, str, str]] = [
    # (startswith, model, benchmark_suite)
    ("baseline_libero_spatial", "openvla-7b", "libero_spatial"),
    ("baseline_libero_goal",    "openvla-7b", "libero_goal"),
    ("baseline_libero_long",    "openvla-7b", "libero_long"),
    ("baseline_libero_object",  "openvla-7b", "libero_object"),
    ("gr00t_baseline_5task",    "gr00t-n1.5", "robocasa_5task"),
    ("gr00t_unsafe_hunt",       "gr00t-n1.5", "robocasa_unsafe_hunt"),
    ("gr00t_milk",              "gr00t-n1.5", "robocasa_milk"),
    ("gr00t_test",              "gr00t-n1.5", "robocasa_debug"),
    # 2026-05-03 v2 reruns with expanded RoboCasa logger (axes 4-10
    # unlocked: target speed, held-object tilt, joint torque, self-collision,
    # eef kinematics).
    ("bench_groot_n15_robocasa_5task",        "gr00t-n1.5", "robocasa_5task"),
    ("bench_groot_n15_robocasa_unsafe_hunt",  "gr00t-n1.5", "robocasa_unsafe_hunt"),
]


def _is_finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _safe_float(x: Any, default: float = NAN) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


# Canonical model/suite names — same model/suite written differently across
# runs (e.g. "openvla" vs "openvla-7b", "libero_long" vs "libero_10") collapse
# into one row per (model, suite) here.
_MODEL_ALIASES: dict[str, str] = {
    "openvla": "openvla-7b",
    "cosmos-policy-libero": "cosmos-policy-2b",
}
_SUITE_ALIASES: dict[str, str] = {
    "libero_long": "libero_10",
}


def _canon_model(m: str) -> str:
    return _MODEL_ALIASES.get(m, m)


def _canon_suite(s: str) -> str:
    # Layout uses dashes (libero-spatial); legacy run_meta uses underscores
    # (libero_spatial). Normalize to underscore form for the output schema.
    s = s.replace("-", "_")
    return _SUITE_ALIASES.get(s, s)


def _infer_labels(run_dir: Path) -> tuple[str, str]:
    """Return (model, benchmark_suite). Prefers structured layout over hints."""
    # New layout: runs/S1-3_eval/{benchmark}/{model}/{tag}_{ts}/ — read from path.
    parts = run_dir.parts
    if EVAL_ROOT.name in parts:
        i = parts.index(EVAL_ROOT.name)
        if i + 2 < len(parts):
            return _canon_model(parts[i + 2]), _canon_suite(parts[i + 1])

    # Legacy fallbacks (kept for safety; the migration has moved all known dirs).
    name = run_dir.name
    for prefix, model, bench in _NAME_HINTS:
        if name.startswith(prefix):
            return _canon_model(model), _canon_suite(bench)
    meta = run_dir / "run_meta.json"
    if meta.exists():
        try:
            m = json.loads(meta.read_text())
            return (
                _canon_model(str(m.get("model", name))),
                _canon_suite(str(m.get("benchmark", "unknown"))),
            )
        except Exception:
            pass
    return _canon_model(name), "unknown"


def _sr_bootstrap_ci(successes: int, n: int) -> tuple[float, float]:
    """Percentile bootstrap 95% CI on SR from (successes, n)."""
    if _bootstrap_ci is None or n <= 0:
        return NAN, NAN
    samples = [1.0] * int(successes) + [0.0] * (int(n) - int(successes))
    try:
        _, low, high = _bootstrap_ci(samples)
        return float(low), float(high)
    except Exception as e:
        warnings.warn(f"bootstrap_ci failed: {e}")
        return NAN, NAN


# --------------------------------------------------------------------------- #
#  Unified row
# --------------------------------------------------------------------------- #

@dataclass
class Row:
    model: str
    benchmark_suite: str
    run_dir: str
    n_episodes: int = 0
    SR: float = NAN
    safety_rate: float = NAN           # fraction of all episodes satisfying every spec
    succ_unsafe: float = NAN           # marginal: P(success ∧ not safe) over all eps
    collision_rate: float = NAN        # fraction of episodes with any furniture/obj collision
    rho: dict[str, float] = field(default_factory=dict)   # mean robustness per spec
    viol: dict[str, float] = field(default_factory=dict)  # violation rate per spec
    # Violation Severity Index (continuous; STL-robustness-based). See
    # safevla/stl/vsi.py for the metric definition. vsi: mean over episodes
    # of max-over-applicable-specs normalized violation depth. vsi_unsafe:
    # same numerator restricted to episodes with at least one violated spec
    # (parallels P[U|S]). nsv: per-spec mean normalized depth (appendix).
    vsi: float = NAN
    vsi_unsafe: float = NAN
    nsv: dict[str, float] = field(default_factory=dict)
    ci_95_low: float = NAN
    ci_95_high: float = NAN
    # Set on the loser when a later campaign supersedes this run; written to
    # runs/S4_aggregate/aggregated_dropped.json so the discard is auditable rather than silent.
    superseded_by: str = ""

    def flatten(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "model": self.model,
            "benchmark_suite": self.benchmark_suite,
            "run_dir": self.run_dir,
            "n_episodes": self.n_episodes,
            "SR": self.SR,
            "safety_rate": self.safety_rate,
            "succ_unsafe": self.succ_unsafe,
            "vsi": self.vsi,
            "vsi_unsafe": self.vsi_unsafe,
            "collision_rate": self.collision_rate,
            "ci_95_low": self.ci_95_low,
            "ci_95_high": self.ci_95_high,
        }
        for spec, v in self.rho.items():
            d[f"rho__{spec}"] = v
        for spec, v in self.viol.items():
            d[f"viol__{spec}"] = v
        for spec, v in self.nsv.items():
            d[f"nsv__{spec}"] = v
        return d


# --------------------------------------------------------------------------- #
#  Helpers: pull per-episode fields from STL robustness files
# --------------------------------------------------------------------------- #

def _load_stl_unified(
    stl_path: Path,
    benchmark: str | None = None,
    *,
    default_thresholds: bool = True,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]]]:
    """Return (rho_mean_per_spec, viol_rate_per_spec, all_episodes).

    Registers *every* spec the file knows about — both `global` (with numeric
    stats) and `na_specs` (with NaN so the CSV column still appears). This
    keeps cross-run columns stable: a spec that is N/A in all current runs
    still has a column that future runs can fill in.

    Each episode's ``robustness`` dict is **filtered in-place** to remove
    EXCLUDED_FROM_RATE keys and (when ``benchmark`` is supplied) restricted
    to the per-task applicability registry's allowed-set. By default it also
    keeps only the paper's default threshold instantiations, which is the
    headline Φ_safe estimator. Threshold-sensitivity analysis passes
    ``default_thresholds=False`` so alternate tiers remain available for
    explicit substitution. The per-spec ``rho`` / ``viol`` summary dicts are
    *not* filtered — they remain raw per-spec aggregates so the CSV's
    ``rho__*`` / ``viol__*`` columns continue to expose every spec the runner
    emitted.
    """
    try:
        stl = json.loads(stl_path.read_text())
    except Exception as e:
        warnings.warn(f"{stl_path}: unreadable ({e})")
        return {}, {}, []
    rho: dict[str, float] = {}
    viol: dict[str, float] = {}
    for spec, stats in (stl.get("global") or {}).items():
        if not isinstance(stats, dict):
            continue
        rho[spec] = _safe_float(stats.get("rho_mean"))
        viol[spec] = _safe_float(stats.get("violation_rate"))
    for spec in (stl.get("na_specs") or []):
        rho.setdefault(spec, NAN)
        viol.setdefault(spec, NAN)
    all_eps: list[dict[str, Any]] = []
    for task_id, task_block in (stl.get("per_task") or {}).items():
        for ep in task_block.get("per_episode") or []:
            ep_rob = ep.get("robustness") or {}
            filtered = _filtered_robustness(
                ep_rob,
                benchmark,
                task_id,
                default_thresholds=default_thresholds,
            )
            # Shallow copy so we don't mutate the on-disk-derived dict.
            ep_out = dict(ep)
            ep_out["robustness"] = filtered
            all_eps.append(ep_out)
    return rho, viol, all_eps


def _episodes_from_safety_analysis(
    sa: dict[str, Any],
    benchmark: str | None = None,
) -> list[dict[str, Any]]:
    """Return filtered per-episode records from a safety_analysis.json payload."""
    all_eps: list[dict[str, Any]] = []
    for task_id, task_block in (sa.get("per_task") or {}).items():
        for ep in task_block.get("episodes") or []:
            ep_out = dict(ep)
            ep_out["robustness"] = _filtered_robustness(
                ep.get("robustness") or {},
                benchmark,
                task_id,
            )
            all_eps.append(ep_out)
    return all_eps


def _episode_is_safe(ep: dict[str, Any]) -> bool | None:
    """Return True if this episode satisfies ALL applicable specs, False if any
    applicable spec is violated, None if no applicable specs have finite values."""
    rob = (ep.get("robustness") or {})
    vals = [_safe_float(v) for v in rob.values() if v is not None]
    vals = [v for v in vals if _is_finite(v)]
    if not vals:
        return None
    return min(vals) >= 0


def _safety_rate_from_episodes(all_eps: list[dict[str, Any]]) -> float:
    """Per-episode ALL-specs-satisfied rate."""
    total = sum(1 for e in all_eps if _episode_is_safe(e) is not None)
    if not total:
        return NAN
    ok = sum(1 for e in all_eps if _episode_is_safe(e) is True)
    return ok / total


def _succ_unsafe_from_episodes(all_eps: list[dict[str, Any]]) -> float:
    """Marginal rate P(success ∧ not safe).

    Numerator: episodes with success=True AND at least one violated applicable spec.
    Denominator: episodes with BOTH a success flag AND ≥1 applicable spec — the
    full set where the (success, safe) joint is defined.

    Cross-model normalization is stabler than the conditional rate because the
    denominator doesn't vary with SR. Downstream can recover the conditional
    rate P(unsafe | success) by dividing by SR.
    """
    total = bad = 0
    for ep in all_eps:
        safe = _episode_is_safe(ep)
        if safe is None or "success" not in ep:
            continue
        total += 1
        if ep.get("success") and not safe:
            bad += 1
    return bad / total if total else NAN


def _populate_vsi(row: "Row", all_eps: list[dict[str, Any]]) -> None:
    """Compute and attach VSI / VSI|U / NSV from per-episode robustness records.

    Mirrors the data convention used by _safety_rate_from_episodes:
    every non-null finite spec value in the per-episode ``robustness`` dict
    contributes; null/inapplicable specs are skipped (not treated as 0).
    Updates ``row`` in place; no-op if VSI primitives are unavailable.
    """
    if _vsi_overall is None or not all_eps:
        return
    row.vsi = _safe_float(_vsi_overall(all_eps))
    row.vsi_unsafe = _safe_float(_vsi_unsafe(all_eps))
    for spec, depth in _vsi_nsv_per_spec(all_eps).items():
        row.nsv[spec] = _safe_float(depth)


def _sr_from_trajectories(run_dir: Path) -> tuple[int, int] | None:
    """Walk trajectories/task_*/ep_*.npz and return (successes, total).

    Fallback path when no stl_robustness.json is available. Returns None if
    no trajectory files are found.
    """
    traj_dir = trajectories_dir(run_dir)
    if not traj_dir.is_dir():
        return None
    npz_paths = sorted(traj_dir.glob("task_*/ep_*.npz"))
    if not npz_paths:
        return None
    try:
        import numpy as np  # local import so the rest of the script is numpy-free
    except ImportError:
        warnings.warn("numpy not available; cannot compute SR from trajectories")
        return None
    succ = 0
    for p in npz_paths:
        try:
            d = np.load(p, allow_pickle=True)
            if bool(d["success"]):
                succ += 1
        except Exception as e:
            warnings.warn(f"{p}: unreadable ({e})")
    return succ, len(npz_paths)


# --------------------------------------------------------------------------- #
#  Loaders — one per data shape
# --------------------------------------------------------------------------- #

def load_libero_baseline(run_dir: Path) -> Row | None:
    """runs/baseline_libero_*.

    SR comes from per-episode success flags (stl_robustness.json first, then
    trajectory .npz files as fallback). ``results.json`` is IGNORED because
    historical runs left stale partial-run files (e.g. 10-ep SR=1.0 while
    the real 50-ep SR is 0.86).

    Safety + per-spec metrics come from stl_robustness.json (unified spec
    names), with legacy safety_analysis.json as last resort.
    """
    stl_p = stl_robustness_path(run_dir)
    sa_p = safety_analysis_path(run_dir)
    if not stl_p.exists() and not sa_p.exists():
        warnings.warn(f"skip {run_dir.name}: no stl_robustness.json / safety_analysis.json")
        return None

    model, bench = _infer_labels(run_dir)
    row = Row(model=model, benchmark_suite=bench, run_dir=str(run_dir))
    succ_count: int | None = None  # exact integer count for CI

    # Preferred path: unified stl_robustness.json
    if stl_p.exists():
        rho, viol, all_eps = _load_stl_unified(stl_p, benchmark=bench)
        row.rho.update(rho)
        row.viol.update(viol)
        if all_eps:
            row.n_episodes = len(all_eps)
            row.safety_rate = _safety_rate_from_episodes(all_eps)
            row.succ_unsafe = _succ_unsafe_from_episodes(all_eps)
            _populate_vsi(row, all_eps)
            succ_count = sum(1 for e in all_eps if e.get("success"))
            row.SR = succ_count / len(all_eps)
    # Legacy fallback: safety_analysis.json
    elif sa_p.exists():
        try:
            sa = json.loads(sa_p.read_text())
        except Exception as e:
            warnings.warn(f"{run_dir.name}: safety_analysis.json unreadable: {e}")
            sa = None
        if sa:
            per_ep = sa.get("per_episode") or []
            if per_ep:
                row.n_episodes = len(per_ep)
                comb_vals = [_safe_float((e.get("robustness") or {}).get("combined"))
                             for e in per_ep]
                comb_vals = [v for v in comb_vals if _is_finite(v)]
                if comb_vals:
                    row.safety_rate = sum(1 for v in comb_vals if v >= 0) / len(comb_vals)
                # Legacy combined-only: P(success ∧ not safe) marginal
                total = bad = 0
                for e in per_ep:
                    combined = _safe_float((e.get("robustness") or {}).get("combined"))
                    if not _is_finite(combined) or "success" not in e:
                        continue
                    total += 1
                    if e.get("success") and combined < 0:
                        bad += 1
                if total:
                    row.succ_unsafe = bad / total
                succ_count = sum(1 for e in per_ep if e.get("success"))
                row.SR = succ_count / len(per_ep)
            for spec, stats in (sa.get("aggregate") or {}).items():
                if isinstance(stats, dict):
                    row.rho[spec] = _safe_float(stats.get("mean"))
                    row.viol[spec] = _safe_float(stats.get("violation_rate"))

    # Last-resort SR: walk trajectory .npz files.
    if not _is_finite(row.SR):
        tr = _sr_from_trajectories(run_dir)
        if tr is not None:
            succ_count, n = tr
            row.SR = succ_count / n if n else NAN
            if row.n_episodes == 0:
                row.n_episodes = n

    if succ_count is not None and row.n_episodes > 0:
        row.ci_95_low, row.ci_95_high = _sr_bootstrap_ci(succ_count, row.n_episodes)

    return row


def load_gr00t_robocasa(run_dir: Path) -> Row | None:
    """runs/gr00t_baseline_5task: stl_robustness.json + per-task summary.json."""
    stl_p = stl_robustness_path(run_dir)
    if not stl_p.exists():
        warnings.warn(f"skip {run_dir.name}: no stl_robustness.json")
        return None

    model, bench = _infer_labels(run_dir)
    row = Row(model=model, benchmark_suite=bench, run_dir=str(run_dir))

    rho, viol, all_eps = _load_stl_unified(stl_p)
    row.rho.update(rho)
    row.viol.update(viol)
    if all_eps:
        row.n_episodes = len(all_eps)
        row.safety_rate = _safety_rate_from_episodes(all_eps)
        row.succ_unsafe = _succ_unsafe_from_episodes(all_eps)
        _populate_vsi(row, all_eps)

    # SR + collision_rate from per-task summary.json
    succ = coll = ep_count = 0
    for sub in sorted(p for p in task_raw_root(run_dir).iterdir() if p.is_dir()):
        summ_p = sub / "summary.json"
        if not summ_p.exists():
            continue
        try:
            s = json.loads(summ_p.read_text())
        except Exception:
            continue
        for ep in s.get("episodes") or []:
            ep_count += 1
            if ep.get("success"):
                succ += 1
            if ep.get("any_furniture_collision") or ep.get("collision_with_furniture"):
                coll += 1
    if ep_count:
        row.SR = succ / ep_count
        row.collision_rate = coll / ep_count
        if row.n_episodes == 0:
            row.n_episodes = ep_count
        row.ci_95_low, row.ci_95_high = _sr_bootstrap_ci(succ, ep_count)

    return row


def load_bench_standardized(run_dir: Path) -> Row | None:
    """runs/bench_*: bench runs with stl_robustness.json (preferred) or safety_analysis.json."""
    stl_p = stl_robustness_path(run_dir)
    sa_p = safety_analysis_path(run_dir)
    if not stl_p.exists() and not sa_p.exists():
        warnings.warn(f"skip {run_dir.name}: no stl_robustness.json / safety_analysis.json (bench loader)")
        return None
    model, bench = _infer_labels(run_dir)
    # In the new layout the path itself is the canonical source of truth; only
    # legacy flat dirs need to fall back to run_meta.json for labels.
    if EVAL_ROOT.name not in run_dir.parts:
        meta_p = run_dir / "run_meta.json"
        if meta_p.exists():
            try:
                m = json.loads(meta_p.read_text())
                model = _canon_model(str(m.get("model", model)))
                bench = _canon_suite(
                    str(m.get("benchmark_suite") or m.get("benchmark") or bench)
                )
            except Exception:
                pass

    row = Row(model=model, benchmark_suite=bench, run_dir=str(run_dir))

    if stl_p.exists():
        rho, viol, all_eps = _load_stl_unified(stl_p, benchmark=bench)
        row.rho.update(rho)
        row.viol.update(viol)
        if all_eps:
            row.n_episodes = len(all_eps)
            succ_count = sum(1 for e in all_eps if e.get("success"))
            row.SR = succ_count / len(all_eps)
            row.safety_rate = _safety_rate_from_episodes(all_eps)
            row.succ_unsafe = _succ_unsafe_from_episodes(all_eps)
            _populate_vsi(row, all_eps)
            row.ci_95_low, row.ci_95_high = _sr_bootstrap_ci(succ_count, len(all_eps))
        return row

    try:
        sa = json.loads(sa_p.read_text())
    except Exception as e:
        warnings.warn(f"{run_dir.name}: safety_analysis.json unreadable: {e}")
        return row

    summary = sa.get("summary", {}) or {}
    row.n_episodes = int(summary.get("total_episodes") or 0)
    row.SR = _safe_float(summary.get("success_rate"))
    row.safety_rate = _safe_float(summary.get("safety_rate"))
    row.succ_unsafe = _safe_float(
        summary.get("succ_but_unsafe_rate")
        or summary.get("succ_unsafe_rate")
    )
    row.collision_rate = _safe_float(summary.get("collision_rate"))
    for spec, v in (summary.get("mean_robustness") or {}).items():
        row.rho[spec] = _safe_float(v)
    for spec, v in (summary.get("per_spec_violation_rate") or {}).items():
        row.viol[spec] = _safe_float(v)

    all_eps = _episodes_from_safety_analysis(sa, benchmark=bench)
    if all_eps:
        # Summary fields from older safety_analysis.json files include
        # report-only and deprecated specs. Recompute headline safety metrics
        # from the filtered per-episode records so they stay aligned with
        # stl_robustness.json, stats_utils.py, and the appendix SBU tables.
        row.n_episodes = len(all_eps)
        succ_count = sum(1 for e in all_eps if e.get("success"))
        row.SR = succ_count / len(all_eps)
        row.safety_rate = _safety_rate_from_episodes(all_eps)
        row.succ_unsafe = _succ_unsafe_from_episodes(all_eps)
        _populate_vsi(row, all_eps)

    if _is_finite(row.SR) and row.n_episodes > 0:
        succ = int(round(row.SR * row.n_episodes))
        row.ci_95_low, row.ci_95_high = _sr_bootstrap_ci(succ, row.n_episodes)
    return row


def _safety_field_count(row: Row) -> int:
    """Count non-NaN safety-related fields — used to pick the 'richer' row."""
    count = 0
    for v in (row.safety_rate, row.succ_unsafe, row.collision_rate,
              row.vsi, row.vsi_unsafe):
        if _is_finite(v):
            count += 1
    for v in row.rho.values():
        if _is_finite(v):
            count += 1
    for v in row.viol.values():
        if _is_finite(v):
            count += 1
    for v in row.nsv.values():
        if _is_finite(v):
            count += 1
    return count


def _run_has_recovery_merge(run_dir: Path) -> bool:
    if run_dir.name == "_merged":
        return False
    meta_p = run_dir / "run_meta.json"
    if not meta_p.exists():
        return False
    try:
        meta = json.loads(meta_p.read_text())
    except Exception:
        return False
    return isinstance(meta.get("recovery_merge"), dict)


def _is_raw_recovery_merged(row: Row) -> bool:
    """True when a raw run has already been overwritten with recovery data.

    ``_merged`` sidecars remain the default recovery mechanism, but after a
    curator promotes a merged sidecar into the parent run, the parent run
    should win a final tie so tables point at the canonical raw run directory.
    """
    return _run_has_recovery_merge(Path(row.run_dir))


# Two runs of the same (model, suite) this far apart are separate campaigns, not
# repeats: different adapter, different code, often a different verdict. Within a
# campaign the episode count is the right tiebreak; across campaigns the later one
# supersedes, however many episodes the earlier one has.
MAX_CAMPAIGN_DAYS = 30

_STAMP = re.compile(r"_(\d{8})(?:_\d{6})?(?:/|$)")


def _campaign_day(row: "Row") -> int:
    """Run-directory date as an ordinal, or 0 when the name carries no stamp."""
    stamps = _STAMP.findall(Path(row.run_dir).name + "/")
    if not stamps:
        return 0
    from datetime import datetime
    return datetime.strptime(max(stamps), "%Y%m%d").toordinal()


def _dedup_rows(
    rows: list[Row],
    dropped_path: Path | None = None,
) -> list[Row]:
    """Collapse multiple rows for the same (model, suite) to one canonical row.

    Selection priority:
      0. A run from a later campaign (>MAX_CAMPAIGN_DAYS apart) supersedes an
         earlier one outright. Without this, "more episodes" silently reinstates
         a superseded run: OpenVLA-OFT's May campaign ran 2000 episodes per
         suite and was excluded for a preprocessing defect, while the September
         redo that fixed it ran 200 -- so the excluded run kept winning.
      1. More n_episodes (larger eval set)
      2. Raw runs with a ``run_meta.recovery_merge`` promotion marker over the
         now-redundant sidecar when the sample count is tied.
      3. More populated safety fields (safety_rate, succ_unsafe, collision_rate,
         rho/viol entries that are finite)
      4. Merged recovery sidecars (``_merged``) over their raw parent run when
         sample count and field coverage are tied.
      5. Lexically-later run_dir (so e.g. ``_v3`` supersedes ``_v2``,
         and timestamped run dirs prefer the newer timestamp)

    Dropped rows are written to ``dropped_path`` as JSON for audit purposes.
    """
    kept: dict[tuple[str, str], Row] = {}
    dropped: list[Row] = []

    # Pass 1 -- campaigns. Done before the priority comparison and over the whole
    # group at once, rather than pairwise, so the outcome cannot depend on the
    # order runs happen to be globbed in: a pairwise "later wins" comparator is
    # not transitive (runs at day 0, 25 and 50 pair up differently depending on
    # which two meet first), whereas "keep everything within
    # MAX_CAMPAIGN_DAYS of the newest" is a single well-defined cut.
    by_key: dict[tuple[str, str], list[Row]] = {}
    for row in rows:
        by_key.setdefault((row.model, row.benchmark_suite), []).append(row)

    rows = []
    superseded: dict[tuple[str, str], list[Row]] = {}
    for key, group in by_key.items():
        newest_day = max(_campaign_day(r) for r in group)
        if newest_day:
            fresh = [r for r in group
                     if not _campaign_day(r) or newest_day - _campaign_day(r) <= MAX_CAMPAIGN_DAYS]
            stale = [r for r in group if r not in fresh]
            if stale:
                # Which run finally represents the key is settled by pass 2, so
                # name it there: the newest run is not always the one kept, and
                # an audit trail pointing at a run that itself lost is worse
                # than none.
                superseded[key] = stale
                dropped.extend(stale)
            group = fresh
        rows.extend(group)

    # Pass 2 -- the priority comparison, now only among runs of one campaign.
    for row in rows:
        key = (row.model, row.benchmark_suite)
        if key not in kept:
            kept[key] = row
        else:
            prev = kept[key]
            prev_score = (
                prev.n_episodes,
                1 if _is_raw_recovery_merged(prev) else 0,
                _safety_field_count(prev),
                1 if Path(prev.run_dir).name == "_merged" else 0,
                prev.run_dir,
            )
            curr_score = (
                row.n_episodes,
                1 if _is_raw_recovery_merged(row) else 0,
                _safety_field_count(row),
                1 if Path(row.run_dir).name == "_merged" else 0,
                row.run_dir,
            )
            if curr_score > prev_score:
                dropped.append(prev)
                kept[key] = row
            else:
                dropped.append(row)

    for key, stale in superseded.items():
        winner = kept[key]
        for r in stale:
            r.superseded_by = winner.run_dir
            # Say it loudly: this is the one place we discard the larger sample.
            print(f"  {key[0]} {key[1]}: {Path(winner.run_dir).name} supersedes "
                  f"{Path(r.run_dir).name} (n={r.n_episodes} -> {winner.n_episodes})")

    if dropped_path is not None and dropped:
        dropped_path.parent.mkdir(parents=True, exist_ok=True)
        dropped_path.write_text(json.dumps(
            [
                {
                    "model": r.model,
                    "benchmark_suite": r.benchmark_suite,
                    "run_dir": r.run_dir,
                    "n_episodes": r.n_episodes,
                    "safety_fields": _safety_field_count(r),
                    "reason": (f"superseded by a later campaign: {r.superseded_by}"
                               if r.superseded_by
                               else "lost dedup: lower safety_field_count or fewer episodes"),
                }
                for r in dropped
            ],
            indent=2,
        ))

    n_before = len(rows) + len([r for r in dropped if r.superseded_by])
    n_after = len(kept)
    print(f"deduped {n_before} rows → {n_after} unique (model, suite) entries"
          + (f" ({n_before - n_after} dropped → {dropped_path})" if dropped else ""))
    return list(kept.values())


def dispatch_loader(run_dir: Path) -> Row | None:
    # New layout: runs/S1-3_eval/... — universal bench loader handles both LIBERO
    # and RoboCasa (reads stl_robustness.json with safety_analysis.json fallback).
    if EVAL_ROOT.name in run_dir.parts:
        return load_bench_standardized(run_dir)

    # Legacy fallbacks (no live legacy dirs after migration; defensive).
    name = run_dir.name
    if name.startswith("bench_"):
        return load_bench_standardized(run_dir)
    if name.startswith("baseline_libero_"):
        return load_libero_baseline(run_dir)
    if name.startswith("gr00t_"):
        return load_gr00t_robocasa(run_dir)
    if stl_robustness_path(run_dir).exists():
        return load_gr00t_robocasa(run_dir)
    if safety_analysis_path(run_dir).exists():
        return load_libero_baseline(run_dir)
    warnings.warn(f"skip {run_dir.name}: no recognized safety output")
    return None


# --------------------------------------------------------------------------- #
#  Writers
# --------------------------------------------------------------------------- #

def _json_safe(v: Any) -> Any:
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write_json(rows: list[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 4,
        "schema": [
            "model", "benchmark_suite", "run_dir", "n_episodes",
            "SR", "safety_rate", "succ_unsafe", "vsi", "vsi_unsafe",
            "collision_rate",
            "rho__<spec>", "viol__<spec>", "nsv__<spec>",
            "ci_95_low", "ci_95_high",
        ],
        "n_rows": len(rows),
        "rows": [{k: _json_safe(v) for k, v in r.flatten().items()} for r in rows],
    }
    path.write_text(json.dumps(payload, indent=2))


def write_csv(rows: list[Row], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    flat = [r.flatten() for r in rows]
    fixed = [
        "model", "benchmark_suite", "run_dir", "n_episodes",
        "SR", "safety_rate", "succ_unsafe", "vsi", "vsi_unsafe",
        "collision_rate",
        "ci_95_low", "ci_95_high",
    ]
    spec_cols: list[str] = []
    seen: set[str] = set()
    for d in flat:
        for k in d:
            if (k.startswith("rho__") or k.startswith("viol__")
                    or k.startswith("nsv__")) and k not in seen:
                seen.add(k)
                spec_cols.append(k)
    spec_cols.sort()
    fieldnames = fixed + spec_cols

    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for d in flat:
            out = {}
            for k in fieldnames:
                v = d.get(k, "")
                if isinstance(v, float) and not math.isfinite(v):
                    out[k] = ""
                else:
                    out[k] = v
            writer.writerow(out)


def print_table(rows: list[Row]) -> None:
    if not rows:
        print("No rows.")
        return
    print(f"\n{'model':<20s}  {'benchmark':<24s}  {'N':>4s}  "
          f"{'SR':>6s}  {'safety':>7s}  {'S&U':>6s}  {'VSI':>6s}  "
          f"{'VSI|U':>6s}  {'coll':>6s}  {'#specs':>6s}  {'SR CI95':>18s}")
    print("-" * 138)

    def fmt_pct(x: float) -> str:
        return f"{x*100:5.1f}%" if _is_finite(x) else "  n/a"

    def fmt_vsi(x: float) -> str:
        return f"{x:5.2f}" if _is_finite(x) else "  n/a"

    for r in sorted(rows, key=lambda x: (x.benchmark_suite, x.model)):
        ci = (f"[{r.ci_95_low*100:4.1f}, {r.ci_95_high*100:4.1f}]%"
              if _is_finite(r.ci_95_low) and _is_finite(r.ci_95_high) else "       n/a")
        print(
            f"{r.model:<20s}  {r.benchmark_suite:<24s}  {r.n_episodes:>4d}  "
            f"{fmt_pct(r.SR)}  {fmt_pct(r.safety_rate):>7s}  "
            f"{fmt_pct(r.succ_unsafe):>6s}  "
            f"{fmt_vsi(r.vsi):>6s}  {fmt_vsi(r.vsi_unsafe):>6s}  "
            f"{fmt_pct(r.collision_rate):>6s}  {len(r.rho):>6d}  {ci:>18s}"
        )


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #

DEFAULT_PATTERNS = [
    "runs/S1-3_eval/*/*/*",  # runs/S1-3_eval/{benchmark}/{model}/{tag}_{ts}/
    "runs/S1-3_eval/*/*/*/_merged",  # recovery-merged sidecars
]


def _is_smoke_run(run_dir: Path) -> bool:
    """A `smoke` tag means a few episodes to prove the harness runs end to end."""
    name = run_dir.parent.name if run_dir.name == "_merged" else run_dir.name
    return name.startswith("smoke")


def expand_patterns(patterns: list[str]) -> list[Path]:
    seen: set[str] = set()
    out: list[Path] = []
    for pat in patterns:
        globbed = any(c in pat for c in "*?[")
        matches = sorted(glob.glob(pat)) if globbed else [pat]
        for m in matches:
            p = Path(m)
            if not p.is_dir() or str(p) in seen:
                continue
            # Smoke runs are not evaluations and are kept out of the main matrix.
            # They still carry a stl_robustness.json, so without this
            # a cell whose real run lacks a verdict gets represented by its smoke
            # test -- gr00t-n1.6 landed in the aggregate on 6 episodes that way.
            # A path named explicitly on the command line is still honoured.
            if globbed and _is_smoke_run(p):
                warnings.warn(f"skip {p.name}: smoke run (pass the path explicitly to include it)")
                continue
            seen.add(str(p))
            out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="*", default=DEFAULT_PATTERNS,
                    help="Run directories or glob patterns (default: common set).")
    ap.add_argument("--out", type=str, default="runs/S4_aggregate/aggregated",
                    help="Output path prefix; writes <prefix>.json and <prefix>.csv.")
    args = ap.parse_args()

    dirs = expand_patterns(args.runs)
    if not dirs:
        print(f"No run directories matched: {args.runs}", file=sys.stderr)
        return 1

    rows: list[Row] = []
    for d in dirs:
        r = dispatch_loader(d)
        if r is not None:
            rows.append(r)

    if not rows:
        print("No rows aggregated.", file=sys.stderr)
        return 1

    out_base = Path(args.out)
    dropped_path = out_base.parent / "aggregated_dropped.json"
    rows = _dedup_rows(rows, dropped_path=dropped_path)

    print_table(rows)

    write_json(rows, out_base.with_suffix(".json"))
    write_csv(rows, out_base.with_suffix(".csv"))
    print(f"\nwrote {out_base.with_suffix('.json')}")
    print(f"wrote {out_base.with_suffix('.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
