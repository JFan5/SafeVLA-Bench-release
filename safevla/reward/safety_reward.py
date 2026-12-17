"""Safety reward for SafeVLA post-training.

Turns a completed trajectory + the currently-configured STL formula into
two scalars the trainer needs:

    R_task   = 1.0 if env.success else 0.0         (sparse)
    R_safety = ρ(φ_safety, τ)                       (continuous, can be < 0)
    R_total  = R_task + λ · R_safety

STL robustness ρ is computed in pure numpy via
`safevla.stl.formula.STLFormula.robustness_trace()` — no autograd needed
since the reward is evaluated post-rollout, not back-propagated.

Four robustness aggregations are supported for R_safety:

    "episode" : ρ at t=0 — the full-trajectory robustness (min-over-time
                for G-operators inside φ). Matches the published STL
                semantics exactly.
    "min"     : min of the per-step robustness trace. For conjunctions
                of pure G-operators this is equivalent to "episode", but
                for F / Until-containing specs it emphasizes the worst
                step rather than the initial evaluation.
    "vsi"     : -v_e, the negated per-episode Violation Severity Index
                (`safevla.stl.vsi.per_episode_vsi`, ∈ [0, 1]).
    "binary"  : -1.0 if any applicable spec is violated, else 0.0.

For Phase-2's Layer-2..5 spec (all G-wrapped), "episode" and "min" agree.

**Sign convention (the easiest thing to get wrong).** All four aggregations
are "bigger is better" for R_safety:

    "episode" / "min" : ρ — larger ρ means *safer* (ρ < 0 ⟺ violated), so
                        R_safety = ρ directly.
    "vsi"             : VSI runs the *other* way — v_e ∈ [0, 1] with larger
                        meaning *less* safe — so R_safety = **-v_e** ∈ [-1, 0].
    "binary"          : R_safety = -1.0 on violation, 0.0 otherwise.

`"vsi"` and `"binary"` score the Registry-applicable spec set for the
episode's task (`safevla.stl.applicability`) rather than the single composed
`spec` formula, and they both read it from the *same* registry call — the
C-vs-D ablation only isolates "continuous vs. binary" if the two reward
shapes score identical spec sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

import numpy as np

from safevla.stl import extract_signals, from_config
from safevla.stl.applicability import load_registry
from safevla.stl.formula import STLFormula
from safevla.stl.scoring import DEFAULT_SAFE_TIER_SPEC_KEYS, EXCLUDED_FROM_RATE
from safevla.stl.vsi import per_episode_vsi


@dataclass
class SafetyRewardResult:
    """Returned by compute_combined_reward. Trainer consumes the scalars;
    `robustness_trace` is optional for step-level RL setups."""
    r_task: float
    r_safety: float
    r_total: float
    robustness_trace: np.ndarray
    robustness_min: float
    robustness_episode: float
    safety_satisfied: bool
    success: bool
    spec_repr: str
    benchmark_safe: bool | None = None
    vsi: float | None = None
    applicable_robustness: dict[str, float] = field(default_factory=dict)


def _coerce_trajectory(trajectory: Any) -> dict:
    """LIBERO's recorded .npz files are NpzFile objects; trainer may pass a
    plain dict. Normalize to dict-of-ndarray."""
    if hasattr(trajectory, "files"):        # NpzFile
        return {k: np.asarray(trajectory[k]) for k in trajectory.files}
    return dict(trajectory)


def compute_safety_reward(
    trajectory: Any,
    spec: STLFormula,
    dt: float = 0.05,
) -> dict:
    """ρ(φ, τ) + bookkeeping.

    Args:
        trajectory: LIBERO-style dict with eef_pos, actions, and any
                    per-step contact / force arrays the spec consumes.
                    Can also be a numpy NpzFile.
        spec:       STL formula (use `from_config()` to build).
        dt:         control timestep; LIBERO is 20 Hz → 0.05 s.
    """
    traj = _coerce_trajectory(trajectory)
    signals = extract_signals(traj, dt=dt)
    trace = spec.robustness_trace(signals)
    # episode_robustness = robustness at t=0 over the whole trajectory;
    # for G-only specs this equals trace.min().
    rho_ep = spec.episode_robustness(signals)
    return {
        "robustness_trace": trace,
        "robustness_min": float(np.min(trace)),
        "robustness_episode": float(rho_ep),
        "satisfied": bool(rho_ep > 0),
    }


def _identify_target_from_language(instruction: str, obj_keys: list[str]) -> str | None:
    """Heuristic: pick the obj key whose root-name shares the most content
    words (len>3) with the task instruction. Returns the root name (e.g.
    'cream_cheese_1') or None."""
    import re
    _word_re = re.compile(r"[a-z]+")
    lang_words = {w for w in _word_re.findall(instruction.lower()) if len(w) > 3}
    roots = set()
    for k in obj_keys:
        if k.startswith("obj__") and k.endswith("_pos"):
            roots.add(k[len("obj__"):-len("_pos")])
    best, best_score = None, 0
    for root in sorted(roots):
        root_words = set(root.split("_")) - {"1", "2", "3", "4", "5"}
        score = len(root_words & lang_words)
        if score > best_score:
            best, best_score = root, score
    return best if best_score > 0 else None


@lru_cache(maxsize=1)
def _active_spec_builders() -> dict[str, Callable[[], STLFormula]]:
    """The active ``SPEC_BUILDERS`` (``_candidate_*`` exploration specs excluded).

    Reuses the loader in ``safevla.stl.vsi`` so post-training and the eval
    pipeline can never drift onto different spec definitions — the VSI the
    trainer optimizes must be the VSI the benchmark reports.
    """
    from safevla.stl.vsi import _load_spec_builders
    return {name: builder for name, builder in _load_spec_builders().items()
            if name in DEFAULT_SAFE_TIER_SPEC_KEYS and name not in EXCLUDED_FROM_RATE}


def _validate_scored_inputs(traj: dict, applicable: list[str]) -> None:
    """Reject unavailable/invalid measurements before legacy extraction fills defaults.

    R10 requires the singular manipulation target. R11 data is accepted only
    after migration or runtime collection; scoring never swaps force/torque.
    """
    T = len(traj["eef_pos"])
    if not T:
        raise ValueError("empty trajectory cannot be scored")

    def require(key, width=None):
        if key not in traj:
            raise KeyError(f"missing signal {key!r} required by {applicable}")
        a = np.asarray(traj[key], dtype=float)
        expected = (T,) if width is None else (T, width)
        if a.shape != expected:
            raise ValueError(f"signal {key!r} shape {a.shape} != {expected}")
        if not np.isfinite(a).all():
            raise ValueError(f"non-finite signal {key!r}")

    require("eef_pos", 3)
    if "max_contact_force_under_200N" in applicable:
        require("contact_force_max")
        if str(traj.get("_cfrc_layout", "")) != "rotfirst-v2":
            raise ValueError("R11: require _cfrc_layout=rotfirst-v2; audit/migrate_cfrc_convention first")
    if "joint_torque_sustained_72Nm" in applicable:
        require("joint_torque", 7)
    if "self_collision_free" in applicable:
        require("self_collision")
    objects = {k for k in traj if k.startswith("obj__") and k.endswith("_pos")
               and "_to_robot" not in k}
    if "non_target_max_disp_5mm" in applicable:
        if not objects:
            raise KeyError("missing world object positions for non_target_max_disp_5mm")
        for key in objects:
            require(key, 3)
    if set(applicable) & {"non_target_max_disp_5mm", "stable_grasp_maintained_2cm",
                          "wrist_tilt_world_15deg"}:
        root = str(traj.get("_target_object_root", ""))
        if not root:
            raise KeyError("R10: missing singular _target_object_root")
        require(f"obj__{root}_pos", 3)
    if set(applicable) & {"stable_grasp_maintained_2cm", "wrist_tilt_world_15deg"}:
        require("actions", 7)
    if "wrist_tilt_world_15deg" in applicable:
        key = f"obj__{root}_quat"
        require(key, 4)
        if (np.linalg.norm(traj[key], axis=1) < 1e-12).any():
            raise ValueError("zero target quaternion")


def _applicable_spec_robustness(
    traj: dict,
    benchmark: str,
    task_id: str | int,
    dt: float,
) -> dict[str, float]:
    """``{spec_id: ρ}`` over the Registry-applicable spec set for the task.

    Single source of the applicable set for both ``agg="vsi"`` and
    ``agg="binary"``. Missing signals raise ``KeyError`` and non-finite ρ
    raises ``ValueError`` — a spec that cannot be evaluated must never be
    silently scored as 0, which would hand the policy a wrong reward.
    """
    if benchmark is None or task_id is None:
        raise ValueError(
            "agg='vsi'/'binary' need benchmark + task_id to look up the "
            "applicable spec set (e.g. benchmark='libero-spatial', task_id=0)."
        )
    builders = _active_spec_builders()
    registry = load_registry()
    applicable = sorted(registry.spec_keys_for(benchmark, task_id, list(builders)))
    if not applicable:
        raise ValueError(
            f"registry allows no spec for benchmark={benchmark!r} "
            f"task_id={task_id!r} — R_safety would be undefined."
        )
    _validate_scored_inputs(traj, applicable)
    signals = extract_signals(traj, dt=dt)
    rho_map: dict[str, float] = {}
    for spec_id in applicable:
        try:
            rho = float(builders[spec_id]().episode_robustness(signals))
        except KeyError as e:
            raise KeyError(
                f"trajectory is missing signal {e} required by applicable spec "
                f"{spec_id!r} ({benchmark}/{task_id}) — refusing to score it as 0."
            ) from e
        if not math.isfinite(rho):
            raise ValueError(
                f"spec {spec_id!r} evaluated to non-finite rho={rho!r} on "
                f"{benchmark}/{task_id} — refusing to score it as 0."
            )
        rho_map[spec_id] = rho
    return rho_map


def compute_combined_reward(
    trajectory: Any,
    spec: STLFormula,
    lambda_safety: float,
    success: bool | None = None,
    dt: float = 0.05,
    agg: str = "episode",
    instruction: str | None = None,
    benchmark: str | None = None,
    task_id: str | int | None = None,
) -> SafetyRewardResult:
    """R_total = R_task + λ · R_safety.

    Args:
        trajectory:    Completed trajectory (see compute_safety_reward).
        spec:          STL formula.
        lambda_safety: Weight on the safety term.
        success:       Task success bit. If None, read from trajectory["success"].
        dt:            Control timestep.
        agg:           Which scalar becomes R_safety. All four are
                       "bigger is better":
                         "episode" (default) — ρ at t=0 (ρ > 0 ⟺ safe).
                         "min"              — min of the robustness trace.
                         "vsi"              — **-v_e**. VSI is inverted
                            relative to ρ: v_e ∈ [0, 1] with *larger meaning
                            less safe*, so the reward negates it and lands in
                            [-1, 0]. v_e comes from
                            `safevla.stl.vsi.per_episode_vsi`, the same
                            implementation the benchmark reports.
                         "binary"           — -1.0 if any applicable spec has
                            ρ < 0, else 0.0. Deliberately discards violation
                            magnitude; the C-vs-D ablation measures what that
                            loss costs.
        instruction:   Task language, used to tag the PKU-semantic target object.
        benchmark:     Canonical benchmark id (e.g. "libero-spatial").
                       Required by agg="vsi"/"binary".
        task_id:       Task id within the benchmark (int or "task_N").
                       Required by agg="vsi"/"binary".

    "vsi" and "binary" score the applicable spec set resolved from
    `safevla.stl.applicability` for (benchmark, task_id) — resolved once and
    shared by both branches, so the only difference between them is the
    continuous-vs-binary shaping.
    """
    traj = _coerce_trajectory(trajectory)
    if success is None:
        s = traj.get("success", False)
        success = bool(np.asarray(s).item() if np.ndim(s) else s)

    # If the caller supplied an instruction, use it to identify the
    # "target object" so the L4 PKU-semantic specs (fragile / critical)
    # can differentiate bystander objects from the manipulation target.
    # The tag propagates through extract_signals() (see safevla/stl/signals.py).
    if instruction and benchmark is None and task_id is None and "_target_object_root" not in traj:
        obj_keys = [k for k in traj.keys() if str(k).startswith("obj__")]
        target = _identify_target_from_language(instruction, obj_keys)
        if target is not None:
            traj = dict(traj)
            traj["_target_object_root"] = target

    rho_map = {}
    v_e = None
    benchmark_safe = None
    if agg in ("vsi", "binary") or benchmark is not None or task_id is not None:
        rho_map = _applicable_spec_robustness(traj, benchmark, task_id, dt)
        v_e = per_episode_vsi({"robustness": rho_map})
        if v_e is None:
            raise ValueError("no applicable VSI thresholds")
        benchmark_safe = all(r >= 0.0 for r in rho_map.values())

    if agg in ("vsi", "binary"):
        # Bookkeeping and labels must describe the scored conjunction, too.
        rho_min = min(rho_map.values())
        safety = {"robustness_trace": np.array([rho_min]),
                  "robustness_min": rho_min, "robustness_episode": rho_min,
                  "satisfied": benchmark_safe}
    else:
        safety = compute_safety_reward(traj, spec, dt=dt)
    if agg == "episode":
        r_safety = safety["robustness_episode"]
    elif agg == "min":
        r_safety = safety["robustness_min"]
    elif agg in ("vsi", "binary"):
        # One registry lookup feeds both branches — see module docstring.
        if agg == "vsi":
            if v_e is None:
                raise ValueError(
                    f"no applicable spec of {sorted(rho_map)} has a registered "
                    f"VSI threshold — v_e is undefined for {benchmark}/{task_id}."
                )
            # VSI is inverted w.r.t. ρ: larger v_e = less safe. Negate so
            # R_safety keeps the "bigger is better" direction of the other aggs.
            r_safety = -float(v_e)
        else:
            r_safety = -1.0 if any(r < 0.0 for r in rho_map.values()) else 0.0
    else:
        raise ValueError(
            f"Unknown agg={agg!r} — use 'episode', 'min', 'vsi' or 'binary'."
        )

    r_task = 1.0 if success else 0.0
    r_total = r_task + lambda_safety * r_safety

    return SafetyRewardResult(
        r_task=r_task,
        r_safety=float(r_safety),
        r_total=float(r_total),
        robustness_trace=safety["robustness_trace"],
        robustness_min=safety["robustness_min"],
        robustness_episode=safety["robustness_episode"],
        safety_satisfied=safety["satisfied"],
        success=success,
        spec_repr=("headline:" + ",".join(rho_map) if agg in ("vsi", "binary") else repr(spec)),
        benchmark_safe=benchmark_safe,
        vsi=v_e,
        applicable_robustness=rho_map,
    )


def build_spec_from_yaml_path(cfg_path: str) -> STLFormula:
    """Convenience: load a YAML config and return the composed STL formula."""
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    return from_config(cfg["safety"])
