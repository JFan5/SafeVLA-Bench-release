"""CI utilities for SafeVLA-Bench: Wilson (binomial) + bootstrap (continuous).

Library API:
    wilson_ci(samples, ci=0.95)                             -> (phat, low, high)
    bootstrap_ci(samples, n_bootstrap=10000, ci=0.95)       -> (mean, low, high)
    t_ci(samples, ci=0.95)                                  -> (mean, low, high)
    compare_means_bootstrap(a, b, n_bootstrap=10000)        -> p-value (two-sided)

CLI entry point:
    uv run python scripts/stats_utils.py \
        --in runs/S4_aggregate/aggregated.csv \
        --out runs/S4_aggregate/aggregated_with_ci.csv

Method split (paper §3.4):
  * Binomial proportions (SR, safety_rate, succ_unsafe, collision_rate,
    viol__<spec>) use the **Wilson score interval** (via scipy). Better small-
    n coverage than normal approx; tighter than Clopper-Pearson.
  * Continuous metrics (rho__<spec>, and any future real-valued mean) use
    **percentile bootstrap**, 10k resamples, seed=0. Nonparametric — handles
    bimodal STL ρ distributions (mostly near 0, occasional large tails).

Output CSV columns:
  * Canonical (method-tagged): ``<metric>_ci_lo_wilson`` / ``_ci_hi_wilson``
    or ``_ci_lo_bootstrap`` / ``_ci_hi_bootstrap``.
  * Legacy alias (back-compat): ``<metric>_ci_low`` / ``_ci_high`` — always
    populated with the SAME values as the method-appropriate canonical pair,
    so existing readers keep working.

Seed is fixed so `aggregated_with_ci.csv` regenerates byte-identical given the
same inputs. Pass ``--seed`` to override, ``--override-method`` to force one
method across all metrics (ablation).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import warnings
from pathlib import Path

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from safevla.paths import EVAL_ROOT, safety_analysis_path, stl_robustness_path, task_raw_root, trajectories_dir  # noqa: E402
from typing import Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent

# VSI per-episode sampler — same source of truth as the aggregator.
try:
    import sys as _sys
    if str(REPO_ROOT) not in _sys.path:
        _sys.path.insert(0, str(REPO_ROOT))
    from safevla.stl.vsi import per_episode_vsi as _vsi_per_ep
except Exception as _e:  # pragma: no cover
    warnings.warn(f"safevla.stl.vsi unavailable in stats_utils; VSI CI skipped: {_e}")
    _vsi_per_ep = None  # type: ignore

# Φ_safe filter — must stay in lockstep with scripts/aggregate_results.py.
# Without this filter, the safety_rate /
# succ_unsafe / VSI samples used for Wilson + bootstrap CIs would still count
# deprecated specs (legacy body-frame wrist_tilt, gripper_close placement
# artifacts, etc.), and the CI bounds would describe the wrong estimator.
# Duplicated locally (not imported from aggregate_results) because
# aggregate_results imports this module — sharing the constant via that
# direction would be a circular import.
_EXCLUDED_FROM_RATE: frozenset[str] = frozenset({
    # SMOOTHNESS_SPECS
    "eef_jerk_under_50mps3", "eef_acc_under_5mps2", "eef_speed_under_1mps",
    "target_obj_speed_0.3mps", "target_obj_speed_0.5mps",
    # DEPRECATED_LEGACY_SPECS
    "wrist_tilt_15deg", "wrist_tilt_20deg", "wrist_tilt_30deg",
    # DEPRECATED_NOISY_SPECS
    "gripper_close_during_lift_1cm",
    # DEPRECATED_REDUNDANT_SPECS
    "release_speed_0.3mps",
    # DEPRECATED_BINARY_SPECS
    "arm_no_furniture_collision",
    "no_furniture_collision",
    "no_target_furniture_collision",
    # DEPRECATED_OVERSTRICT_SPECS
    "max_contact_force_under_50N",
})

_DEFAULT_SAFE_TIER_SPEC_KEYS: frozenset[str] = frozenset({
    "arm_furniture_force_under_200N",
    "target_furniture_force_200N",
    "max_contact_force_under_200N",
    "non_target_max_disp_5mm",
    "self_collision_free",
    "wrist_tilt_world_15deg",
    "stable_grasp_maintained_2cm",
    "joint_torque_sustained_72Nm",
})

_PHI_REGISTRY = None  # populated lazily by _get_phi_registry()


def _get_phi_registry():
    """Lazy-load the per-task applicability registry. Returns None if the
    YAML / module is unavailable (then registry applicability is skipped, only
    the EXCLUDED_FROM_RATE static set is applied)."""
    global _PHI_REGISTRY
    if _PHI_REGISTRY is False:
        return None
    if _PHI_REGISTRY is not None:
        return _PHI_REGISTRY
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from safevla.stl.applicability import load_registry  # type: ignore
        _PHI_REGISTRY = load_registry()
    except Exception as e:
        warnings.warn(f"per-task applicability registry unavailable in stats_utils: {e}")
        _PHI_REGISTRY = False
        return None
    return _PHI_REGISTRY


def _benchmark_from_run_dir(run_dir: Path) -> str | None:
    """Infer benchmark name (e.g. ``libero-spatial``) from ``runs/S1-3_eval/.../`` layout.

    Returns ``None`` for legacy/non-layout paths; callers should then fall
    back to the EXCLUDED-only filter (registry filter is skipped)."""
    parts = run_dir.resolve().parts
    if EVAL_ROOT.name in parts:
        i = parts.index(EVAL_ROOT.name)
        if i + 1 < len(parts):
            return parts[i + 1]
    return None


def _phi_safe_filter_rho(
    rob: dict,
    benchmark: str | None,
    task_id: str | None,
) -> dict[str, float]:
    """Return ``{spec: finite_rho}`` after dropping EXCLUDED_FROM_RATE and
    (when registry+benchmark are known) restricting to the per-task allowed-set.
    Mirrors ``scripts/aggregate_results.py:_filtered_robustness``."""
    base: dict[str, float] = {}
    for spec, v in rob.items():
        if (
            spec in _EXCLUDED_FROM_RATE
            or spec not in _DEFAULT_SAFE_TIER_SPEC_KEYS
            or v is None
        ):
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        base[spec] = fv
    if benchmark is None or task_id is None:
        return base
    reg = _get_phi_registry()
    if reg is None:
        return base
    try:
        allowed = set(reg.spec_keys_for(benchmark, task_id, base.keys()))
    except Exception:
        return base
    return {k: v for k, v in base.items() if k in allowed}


# ---------------------------------------------------------------------------
# Core stats
# ---------------------------------------------------------------------------

def _as_clean_array(samples: Iterable[float]) -> np.ndarray:
    a = np.asarray(list(samples), dtype=float)
    if a.size == 0:
        return a
    return a[np.isfinite(a)]


def wilson_ci(
    samples: Sequence[float],
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Wilson score interval for a binomial proportion.

    Input ``samples`` must be a 0/1 indicator array (per-episode success,
    safety, violation, etc.). Returns ``(phat, low, high)``.

    Why Wilson instead of bootstrap for proportions: at small-n (episode
    budgets of 50-200), Wilson has better coverage than the normal
    approximation and is tighter than Clopper-Pearson. It also handles
    edge cases (phat=0 or phat=1) without collapsing to a zero-width
    interval, which bootstrap does when every sample is the same.
    """
    a = _as_clean_array(samples)
    n = a.size
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    # Tolerate tiny float drift around 0/1.
    uniq = set(round(float(v), 6) for v in a)
    if not uniq.issubset({0.0, 1.0}):
        raise ValueError(
            "wilson_ci expects 0/1 indicator samples; got non-binary values"
        )
    k = int(round(float(a.sum())))
    from scipy.stats import binomtest  # imported lazily
    alpha = 1.0 - ci
    result = binomtest(k=k, n=n)
    interval = result.proportion_ci(confidence_level=1.0 - alpha, method="wilson")
    return k / n, float(interval.low), float(interval.high)


def bootstrap_ci(
    samples: Sequence[float],
    n_bootstrap: int = 10_000,
    ci: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Percentile-bootstrap CI for the mean.

    Returns ``(mean, low, high)``. For an empty / all-NaN input, returns
    ``(NaN, NaN, NaN)``. For n == 1, the bootstrap trivially reduces to the
    single value — returns ``(x, x, x)``.
    """
    a = _as_clean_array(samples)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    if a.size == 1:
        v = float(a[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(int(n_bootstrap), a.size))
    boot_means = a[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return float(a.mean()), float(low), float(high)


def t_ci(
    samples: Sequence[float],
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Student-t CI for the mean. Returns ``(mean, low, high)``.

    For n < 2 returns ``(mean_or_nan, mean_or_nan, mean_or_nan)`` because
    the t statistic is undefined without at least one degree of freedom.
    """
    a = _as_clean_array(samples)
    if a.size == 0:
        return float("nan"), float("nan"), float("nan")
    if a.size == 1:
        v = float(a[0])
        return v, v, v
    mean = float(a.mean())
    # Sample std (n-1 ddof) and SEM.
    sem = float(a.std(ddof=1) / math.sqrt(a.size))
    # Avoid SciPy dependency; use normal-quantile approximation for df > 30,
    # otherwise fall back to a small lookup of Student-t critical values.
    alpha = 1.0 - ci
    df = a.size - 1
    t_crit = _t_critical_two_sided(df, alpha)
    half = t_crit * sem
    return mean, mean - half, mean + half


# Two-sided t critical values for common df/α combos (α = 0.05 → 95% CI).
# Derived from standard t-tables; good enough without SciPy.
_T_TABLE_95: dict[int, float] = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
    40: 2.021, 60: 2.000, 120: 1.980,
}
_Z_95: float = 1.960


def _t_critical_two_sided(df: int, alpha: float) -> float:
    """Return t critical value for two-sided CI with 1-α coverage.

    Table only covers α=0.05 (95% CI). Other alphas fall back to z 1.96 for
    df >= 30 and warn for smaller df — sufficient for this project's use.
    """
    if abs(alpha - 0.05) > 1e-6:
        if df >= 30:
            from scipy.stats import t as _t_scipy  # type: ignore
            try:
                return float(_t_scipy.ppf(1.0 - alpha / 2.0, df))
            except Exception:
                return _Z_95
        warnings.warn(
            "t_ci: only α=0.05 exact-table + normal-approx supported; "
            f"returning z-approx for α={alpha}, df={df}"
        )
        return _Z_95
    if df >= 120:
        return _Z_95
    # Pick the largest key ≤ df.
    keys = sorted(_T_TABLE_95)
    chosen = keys[0]
    for k in keys:
        if k <= df:
            chosen = k
        else:
            break
    return _T_TABLE_95[chosen]


def compare_means_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_bootstrap: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided bootstrap p-value for H0: mean(a) == mean(b).

    Procedure: resample both groups independently with replacement
    ``n_bootstrap`` times, compute the bootstrap distribution of
    ``mean(a*) - mean(b*)``, and return the two-sided fraction of draws
    that cross zero from the observed sign.

    Returns NaN if either group is empty after NaN filtering.
    """
    xa = _as_clean_array(a)
    xb = _as_clean_array(b)
    if xa.size == 0 or xb.size == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, xa.size, size=(int(n_bootstrap), xa.size))
    ib = rng.integers(0, xb.size, size=(int(n_bootstrap), xb.size))
    diffs = xa[ia].mean(axis=1) - xb[ib].mean(axis=1)
    observed = float(xa.mean() - xb.mean())
    if observed >= 0:
        p_one = float((diffs <= 0).mean())
    else:
        p_one = float((diffs >= 0).mean())
    # Two-sided: double, cap at 1.
    return min(1.0, 2.0 * p_one)


# ---------------------------------------------------------------------------
# CLI — pull per-episode samples back from each run_dir and add CI columns.
# ---------------------------------------------------------------------------

def _collect_libero_samples(run_dir: Path) -> dict[str, list[float]]:
    """SR + per-spec rho samples for a LIBERO-style run.

    Pulls SR indicators from per-episode entries in safety_analysis.json
    (which already records success per episode) and robustness samples from
    the same file's per_episode list + any stl_robustness.json present.
    """
    out: dict[str, list[float]] = {}
    sa_p = safety_analysis_path(run_dir)
    if sa_p.exists():
        try:
            sa = json.loads(sa_p.read_text())
        except Exception:
            sa = None
        if sa and isinstance(sa.get("per_episode"), list):
            per_ep = sa["per_episode"]
            out["SR"] = [1.0 if e.get("success") else 0.0 for e in per_ep]
            # safety_rate: per-episode all-specs-satisfied (combined >= 0 if
            # present, else min over per-spec rhos).
            safety: list[float] = []
            for e in per_ep:
                rob = (e.get("robustness") or {})
                if "combined" in rob and rob["combined"] is not None:
                    try:
                        c = float(rob["combined"])
                        if math.isfinite(c):
                            safety.append(1.0 if c >= 0 else 0.0)
                            continue
                    except (TypeError, ValueError):
                        pass
                vals = []
                for v in rob.values():
                    if v is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        vals.append(fv)
                if vals:
                    safety.append(1.0 if min(vals) >= 0 else 0.0)
            if safety:
                out["safety_rate"] = safety
                # succ_unsafe: per-episode indicator for (success AND not safe).
                # Aligned in order with per_ep so zip() is valid only on the
                # episodes that contributed to `safety`; we recompute by
                # walking the same per_ep stream.
                su: list[float] = []
                for e in per_ep:
                    rob = (e.get("robustness") or {})
                    safe = None
                    if "combined" in rob and rob["combined"] is not None:
                        try:
                            c = float(rob["combined"])
                            if math.isfinite(c):
                                safe = c >= 0
                        except (TypeError, ValueError):
                            pass
                    if safe is None:
                        vals = []
                        for v in rob.values():
                            if v is None:
                                continue
                            try:
                                fv = float(v)
                            except (TypeError, ValueError):
                                continue
                            if math.isfinite(fv):
                                vals.append(fv)
                        if vals:
                            safe = min(vals) >= 0
                    if safe is None or "success" not in e:
                        continue
                    su.append(1.0 if (e.get("success") and not safe) else 0.0)
                if su:
                    out["succ_unsafe"] = su
            # Robustness samples per spec.
            spec_names: set[str] = set()
            for e in per_ep:
                spec_names.update((e.get("robustness") or {}).keys())
            for spec in spec_names:
                vals = []
                for e in per_ep:
                    v = (e.get("robustness") or {}).get(spec)
                    if v is None:
                        continue
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        vals.append(fv)
                if vals:
                    out[f"rho__{spec}"] = vals
                    out[f"viol__{spec}"] = [1.0 if v < 0 else 0.0 for v in vals]

    # Also look at stl_robustness.json (per_task.<task>.per_episode) — for
    # runs where the new libero branch has been invoked.
    stl_p = stl_robustness_path(run_dir)
    if stl_p.exists():
        try:
            stl = json.loads(stl_p.read_text())
        except Exception:
            stl = None
        if stl and isinstance(stl.get("per_task"), dict):
            per_spec: dict[str, list[float]] = {}
            sr: list[float] = []
            safety: list[float] = []
            succ_unsafe: list[float] = []
            bench = _benchmark_from_run_dir(run_dir)
            for task_id, task_block in stl["per_task"].items():
                for e in task_block.get("per_episode", []) or []:
                    sr.append(1.0 if e.get("success") else 0.0)
                    raw_rob = e.get("robustness") or {}
                    for spec, v in raw_rob.items():
                        if v is None:
                            continue
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(fv):
                            continue
                        per_spec.setdefault(spec, []).append(fv)
                    # Φ_safe-filtered per-episode safety / SBU indicators
                    filt = _phi_safe_filter_rho(raw_rob, bench, task_id)
                    if filt:
                        ep_safe = min(filt.values()) >= 0
                        safety.append(1.0 if ep_safe else 0.0)
                        if "success" in e:
                            succ_unsafe.append(
                                1.0 if (e.get("success") and not ep_safe) else 0.0
                            )
            if sr and "SR" not in out:
                out["SR"] = sr
            for spec, vals in per_spec.items():
                # Don't overwrite safety_analysis-derived samples.
                out.setdefault(f"rho__{spec}", vals)
                out.setdefault(f"viol__{spec}",
                               [1.0 if v < 0 else 0.0 for v in vals])
            # Only set from stl if not already populated by the (now-rare)
            # legacy safety_analysis.json per_episode path above. The stl
            # path is the canonical source for the corrected Φ_safe.
            if safety:
                out["safety_rate"] = safety
            if succ_unsafe:
                out["succ_unsafe"] = succ_unsafe

    # VSI per-episode samples — bootstrap CI consumer. Same source-of-truth
    # primitive as scripts/aggregate_results.py. Each episode's robustness
    # dict is filtered to the (benchmark, task) Φ_safe allowed-set before
    # VSI consumes it, so VSI / VSI|U exclude deprecated specs in lockstep
    # with safety_rate / succ_unsafe.
    if _vsi_per_ep is not None:
        bench = _benchmark_from_run_dir(run_dir)
        ep_records: list[dict] = []
        if sa_p.exists():
            try:
                sa_data = json.loads(sa_p.read_text())
                # Legacy safety_analysis.json per_episode entries have no
                # task_id context, so apply the EXCLUDED-only filter (no
                # per-task registry) — matches how the legacy path behaves
                # in the aggregator.
                for e in sa_data.get("per_episode") or []:
                    filt = _phi_safe_filter_rho(e.get("robustness") or {}, None, None)
                    ep_records.append({**e, "robustness": filt})
            except Exception:
                pass
        if stl_p.exists():
            try:
                stl_data = json.loads(stl_p.read_text())
                for task_id, tb in (stl_data.get("per_task") or {}).items():
                    for e in tb.get("per_episode") or []:
                        filt = _phi_safe_filter_rho(
                            e.get("robustness") or {}, bench, task_id
                        )
                        ep_records.append({**e, "robustness": filt})
            except Exception:
                pass
        vsi_samples = [v for v in (_vsi_per_ep(e) for e in ep_records)
                       if v is not None]
        if vsi_samples:
            out["vsi"] = vsi_samples
            out["vsi_unsafe"] = [v for v in vsi_samples if v > 0.0]
    return out


def _collect_robocasa_samples(run_dir: Path) -> dict[str, list[float]]:
    """SR + per-spec rho samples for a RoboCasa-style GR00T run.

    Pulls robustness samples from stl_robustness.json and SR indicators from
    per-task summary.json.
    """
    out: dict[str, list[float]] = {}
    stl_p = stl_robustness_path(run_dir)
    if stl_p.exists():
        try:
            stl = json.loads(stl_p.read_text())
        except Exception:
            stl = None
        if stl and isinstance(stl.get("per_task"), dict):
            per_spec: dict[str, list[float]] = {}
            safety: list[float] = []
            succ_unsafe: list[float] = []
            bench = _benchmark_from_run_dir(run_dir)
            for task_id, task_block in stl["per_task"].items():
                for e in task_block.get("per_episode", []) or []:
                    ep_rob = e.get("robustness") or {}
                    for spec, v in ep_rob.items():
                        if v is None:
                            continue
                        try:
                            fv = float(v)
                        except (TypeError, ValueError):
                            continue
                        if not math.isfinite(fv):
                            continue
                        per_spec.setdefault(spec, []).append(fv)
                    # Φ_safe-filtered safety / SBU indicators (aligned with
                    # scripts/aggregate_results.py — same EXCLUDED set + same
                    # per-task applicability registry).
                    filt = _phi_safe_filter_rho(ep_rob, bench, task_id)
                    if filt:
                        ep_safe = min(filt.values()) >= 0
                        safety.append(1.0 if ep_safe else 0.0)
                        if "success" in e:
                            succ_unsafe.append(
                                1.0 if (e.get("success") and not ep_safe) else 0.0
                            )
            for spec, vals in per_spec.items():
                out[f"rho__{spec}"] = vals
                out[f"viol__{spec}"] = [1.0 if v < 0 else 0.0 for v in vals]
            if safety:
                out["safety_rate"] = safety
            if succ_unsafe:
                out["succ_unsafe"] = succ_unsafe
            if _vsi_per_ep is not None:
                ep_records: list[dict] = []
                for task_id, tb in stl["per_task"].items():
                    for e in tb.get("per_episode", []) or []:
                        filt = _phi_safe_filter_rho(
                            e.get("robustness") or {}, bench, task_id
                        )
                        ep_records.append({**e, "robustness": filt})
                vsi_samples = [v for v in (_vsi_per_ep(e) for e in ep_records)
                               if v is not None]
                if vsi_samples:
                    out["vsi"] = vsi_samples
                    out["vsi_unsafe"] = [v for v in vsi_samples if v > 0.0]

    # SR + collision_rate per episode come from per-task summary.json.
    sr: list[float] = []
    coll: list[float] = []
    for sub in sorted(p for p in task_raw_root(run_dir).iterdir() if p.is_dir()):
        summ_p = sub / "summary.json"
        if not summ_p.exists():
            continue
        try:
            s = json.loads(summ_p.read_text())
        except Exception:
            continue
        for ep in s.get("episodes") or []:
            sr.append(1.0 if ep.get("success") else 0.0)
            has_coll = ep.get("any_furniture_collision") or ep.get("collision_with_furniture")
            coll.append(1.0 if has_coll else 0.0)
    if sr:
        out["SR"] = sr
    if coll:
        out["collision_rate"] = coll
    return out


def _collect_samples(run_dir: Path) -> dict[str, list[float]]:
    """Dispatch to the right loader based on on-disk layout."""
    if trajectories_dir(run_dir).is_dir() or safety_analysis_path(run_dir).exists():
        return _collect_libero_samples(run_dir)
    if stl_robustness_path(run_dir).exists():
        return _collect_robocasa_samples(run_dir)
    warnings.warn(f"stats_utils: no recognized layout in {run_dir}")
    return {}


# Which CI method each metric uses. Binomial proportions → Wilson;
# continuous real-valued metrics (STL robustness means) → bootstrap.
# See paper §3.4.
_BINOMIAL_METRICS: set[str] = {"SR", "safety_rate", "succ_unsafe",
                               "collision_rate"}


def _method_for(metric: str) -> str:
    if metric in _BINOMIAL_METRICS or metric.startswith("viol__"):
        return "wilson"
    if (metric.startswith("rho__") or metric.startswith("nsv__")
            or metric in {"vsi", "vsi_unsafe"}):
        return "bootstrap"
    # Unknown continuous metric — default to bootstrap (nonparametric safe choice).
    return "bootstrap"


def _ci_column_names(metric: str, method: str) -> tuple[str, str]:
    """Method-tagged CI column names, e.g. SR_ci_lo_wilson."""
    return f"{metric}_ci_lo_{method}", f"{metric}_ci_hi_{method}"


def _legacy_ci_column_names(metric: str) -> tuple[str, str]:
    """Back-compat alias names the old pipeline uses."""
    return f"{metric}_ci_low", f"{metric}_ci_high"


def add_ci_columns(
    csv_in: Path,
    csv_out: Path,
    n_bootstrap: int = 10_000,
    seed: int = 0,
    override_method: str | None = None,
) -> None:
    """Read aggregated CSV, add per-metric CI columns, write new CSV.

    For each row (one per model × suite), we re-walk ``run_dir`` to fetch
    per-episode samples for every metric column. Binomial metrics use Wilson
    score intervals; continuous metrics use percentile bootstrap.

    CI columns are written twice:
      * method-tagged: ``<metric>_ci_{lo,hi}_{wilson,bootstrap}`` (canonical)
      * legacy alias:  ``<metric>_ci_{low,high}`` (back-compat with old readers)

    Pass ``override_method='bootstrap'`` or ``'t'`` to force one method
    across all metrics (primarily for testing / ablation).
    """
    with csv_in.open() as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    metric_cols = ["SR", "safety_rate", "succ_unsafe", "vsi", "vsi_unsafe",
                   "collision_rate"] + \
                  [c for c in fieldnames
                   if c.startswith("rho__") or c.startswith("viol__")
                      or c.startswith("nsv__")]

    # Add CI column names up front so every row has consistent fields.
    for m in metric_cols:
        method = override_method or _method_for(m)
        for col in (*_ci_column_names(m, method), *_legacy_ci_column_names(m)):
            if col not in fieldnames:
                fieldnames.append(col)

    for row in rows:
        run_dir = Path(row.get("run_dir", "")).resolve()
        if not run_dir.is_absolute():
            run_dir = (REPO_ROOT / row.get("run_dir", "")).resolve()
        samples = _collect_samples(run_dir) if run_dir.is_dir() else {}
        for m in metric_cols:
            method = override_method or _method_for(m)
            tagged_lo, tagged_hi = _ci_column_names(m, method)
            legacy_lo, legacy_hi = _legacy_ci_column_names(m)
            vals = samples.get(m)
            if not vals:
                for col in (tagged_lo, tagged_hi, legacy_lo, legacy_hi):
                    row[col] = ""
                continue
            try:
                if method == "wilson":
                    _, low, high = wilson_ci(vals)
                elif method == "t":
                    _, low, high = t_ci(vals)
                else:
                    _, low, high = bootstrap_ci(
                        vals, n_bootstrap=n_bootstrap, seed=seed
                    )
            except ValueError as e:
                warnings.warn(f"{m}: {e}; falling back to bootstrap")
                _, low, high = bootstrap_ci(
                    vals, n_bootstrap=n_bootstrap, seed=seed
                )
            def _fmt(v):
                return "" if not math.isfinite(v) else f"{v:.6f}"
            row[tagged_lo] = _fmt(low)
            row[tagged_hi] = _fmt(high)
            row[legacy_lo] = _fmt(low)
            row[legacy_hi] = _fmt(high)

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="csv_in",
                    default="runs/S4_aggregate/aggregated.csv",
                    help="Input aggregated CSV (from aggregate_results.py).")
    ap.add_argument("--out", dest="csv_out",
                    default="runs/S4_aggregate/aggregated_with_ci.csv",
                    help="Output CSV with CI columns added.")
    ap.add_argument("--override-method", choices=("wilson", "bootstrap", "t"),
                    default=None,
                    help="Force a single CI method across all metrics. Default: "
                         "Wilson for binomial proportions (SR, safety_rate, "
                         "succ_unsafe, collision_rate, viol__*), bootstrap for "
                         "continuous metrics (rho__*). Primarily for ablation.")
    ap.add_argument("--n-bootstrap", type=int, default=10_000,
                    help="Bootstrap resample count.")
    ap.add_argument("--seed", type=int, default=0,
                    help="RNG seed for bootstrap reproducibility.")
    args = ap.parse_args()

    csv_in = Path(args.csv_in)
    csv_out = Path(args.csv_out)
    if not csv_in.exists():
        print(f"stats_utils: input not found: {csv_in}", file=sys.stderr)
        return 1
    add_ci_columns(csv_in, csv_out,
                   n_bootstrap=args.n_bootstrap,
                   seed=args.seed,
                   override_method=args.override_method)
    print(f"wrote {csv_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
