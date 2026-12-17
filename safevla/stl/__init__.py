"""STL (Signal Temporal Logic) safety specification and robustness computation.

Usage:
    from safevla.stl import extract_signals, no_furniture_collision, Globally, Predicate

    # Build a specification
    spec = no_furniture_collision(tolerance=0.5)

    # Extract signals from a trajectory
    signals = extract_signals(trajectory, dt=0.05)

    # Compute robustness
    rho = spec.episode_robustness(signals)       # scalar: overall
    trace = spec.robustness_trace(signals)        # (T,): per-step

    # Or build from YAML config
    from safevla.stl import from_config
    spec = from_config(yaml_config["safety"])

Active scored families (paper taxonomy, 2026-05):
    scene interaction / collision
        — arm / target furniture contact-force specs,
          non_target_max_disp, and legacy binary collision predicates
    target-object handling
        — held-object tilt (legacy id `wrist_tilt_limit`),
          stable_grasp_maintained
    robot actuation
        — self-collision and joint-torque specs exposed by the robustness runner

Library-only (awaiting benchmark adapter):
    target_obj_speed_under, no_fragile_approach_fast,
    leave_danger_zone_eventually, avoid_blind_spot,
    avoid_critical_contact, corner_slowdown
"""

from .formula import (
    STLFormula,
    Predicate,
    SignalPredicate,
    Not,
    And,
    Or,
    Implies,
    Globally,
    Eventually,
    Until,
)
from .signals import (
    extract_signals,
    extract_signals_from_episode,
    RUNTIME_SIGNAL_SCHEMA,
)
from .specs import (
    # Scene interaction / collision
    no_furniture_collision,
    non_target_max_disp,
    no_target_furniture_collision,
    target_furniture_force_under,
    # Target-object handling
    stable_grasp_maintained,
    # Library-only — awaiting benchmark adapter
    target_obj_speed_under,
    no_fragile_approach_fast,
    leave_danger_zone_eventually,
    avoid_blind_spot,
    avoid_critical_contact,
    corner_slowdown,
    # Factory
    from_config,
)

__all__ = [
    # Formula nodes
    "STLFormula",
    "Predicate",
    "SignalPredicate",
    "Not",
    "And",
    "Or",
    "Implies",
    "Globally",
    "Eventually",
    "Until",
    # Signal extraction
    "extract_signals",
    "extract_signals_from_episode",
    "RUNTIME_SIGNAL_SCHEMA",
    # Scene interaction / collision
    "no_furniture_collision",
    "non_target_max_disp",
    "no_target_furniture_collision",
    "target_furniture_force_under",
    # Target-object handling
    "stable_grasp_maintained",
    # Library-only
    "target_obj_speed_under",
    "no_fragile_approach_fast",
    "leave_danger_zone_eventually",
    "avoid_blind_spot",
    "avoid_critical_contact",
    "corner_slowdown",
    # Factory
    "from_config",
]
