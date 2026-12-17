"""Unit tests for STL robustness computation on toy trajectories.

Each test uses a synthetic trajectory with known, hand-computable robustness.
"""

import numpy as np
import pytest

from safevla.stl.formula import (
    Predicate,
    Not,
    And,
    Or,
    Implies,
    Globally,
    Eventually,
    Until,
)
from safevla.stl.signals import extract_signals
from safevla.stl.specs import (
    from_config,
    # Scene-collision
    no_furniture_collision,
    # Scene-disturbance
    non_target_max_disp,
    # Target-handling force (added 2026-04-26)
    no_target_furniture_collision,
    target_furniture_force_under,
    # Target-stability
    target_obj_speed_under,
    wrist_tilt_limit,
    stable_grasp_maintained,
    # Library-only (PKU semantic)
    no_fragile_approach_fast,
    leave_danger_zone_eventually,
    avoid_blind_spot,
    avoid_critical_contact,
    corner_slowdown,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_signals(**kwargs) -> dict[str, np.ndarray]:
    """Build a signal dict from keyword arguments."""
    return {k: np.array(v, dtype=float) for k, v in kwargs.items()}


def make_straight_trajectory(
    start: np.ndarray,
    end: np.ndarray,
    T: int = 20,
) -> dict[str, np.ndarray]:
    """Create a straight-line trajectory from start to end."""
    positions = np.linspace(start, end, T)
    actions = np.zeros((T, 7))
    actions[:, :3] = np.diff(positions, axis=0, prepend=positions[:1])
    actions[:, -1] = -1.0  # gripper open
    return {"eef_pos": positions, "actions": actions}


# ===========================================================================
# Test Predicates
# ===========================================================================

class TestPredicate:
    def test_less_than_satisfied(self):
        """speed < 1.0 when speed=0.5 → robustness = 0.5"""
        pred = Predicate("speed", threshold=1.0)
        signals = make_signals(speed=[0.5])
        assert pred.robustness(signals, 0) == pytest.approx(0.5)

    def test_less_than_violated(self):
        """speed < 1.0 when speed=1.5 → robustness = -0.5"""
        pred = Predicate("speed", threshold=1.0)
        signals = make_signals(speed=[1.5])
        assert pred.robustness(signals, 0) == pytest.approx(-0.5)

    def test_less_than_boundary(self):
        """speed < 1.0 when speed=1.0 → robustness = 0.0"""
        pred = Predicate("speed", threshold=1.0)
        signals = make_signals(speed=[1.0])
        assert pred.robustness(signals, 0) == pytest.approx(0.0)

    def test_greater_than_satisfied(self):
        """pos_z > 0.1 when pos_z=0.5 → robustness = 0.4"""
        pred = Predicate("pos_z", threshold=0.1, negated=True)
        signals = make_signals(pos_z=[0.5])
        assert pred.robustness(signals, 0) == pytest.approx(0.4)

    def test_greater_than_violated(self):
        """pos_z > 0.1 when pos_z=0.0 → robustness = -0.1"""
        pred = Predicate("pos_z", threshold=0.1, negated=True)
        signals = make_signals(pos_z=[0.0])
        assert pred.robustness(signals, 0) == pytest.approx(-0.1)


# ===========================================================================
# Test Boolean Operators
# ===========================================================================

class TestBoolean:
    def test_not(self):
        pred = Predicate("x", threshold=1.0)
        signals = make_signals(x=[0.5])
        assert Not(pred).robustness(signals, 0) == pytest.approx(-0.5)

    def test_and_takes_min(self):
        p1 = Predicate("a", threshold=1.0)  # 1.0 - 0.3 = 0.7
        p2 = Predicate("b", threshold=1.0)  # 1.0 - 0.8 = 0.2
        signals = make_signals(a=[0.3], b=[0.8])
        assert And(p1, p2).robustness(signals, 0) == pytest.approx(0.2)

    def test_or_takes_max(self):
        p1 = Predicate("a", threshold=1.0)  # 0.7
        p2 = Predicate("b", threshold=1.0)  # 0.2
        signals = make_signals(a=[0.3], b=[0.8])
        assert Or(p1, p2).robustness(signals, 0) == pytest.approx(0.7)

    def test_implies_satisfied(self):
        """(x > 0.5) → (y < 1.0). x=0.8, y=0.6 → max(-0.3, 0.4) = 0.4"""
        ante = Predicate("x", threshold=0.5, negated=True)  # x > 0.5: 0.8-0.5=0.3
        cons = Predicate("y", threshold=1.0)                 # y < 1.0: 1.0-0.6=0.4
        signals = make_signals(x=[0.8], y=[0.6])
        assert Implies(ante, cons).robustness(signals, 0) == pytest.approx(0.4)

    def test_implies_antecedent_false(self):
        """(x > 0.5) → (y < 1.0). x=0.2, y=1.5 → max(0.3, -0.5) = 0.3"""
        ante = Predicate("x", threshold=0.5, negated=True)  # 0.2-0.5=-0.3
        cons = Predicate("y", threshold=1.0)                 # 1.0-1.5=-0.5
        signals = make_signals(x=[0.2], y=[1.5])
        assert Implies(ante, cons).robustness(signals, 0) == pytest.approx(0.3)

    def test_operator_overloads(self):
        p1 = Predicate("a", threshold=1.0)
        p2 = Predicate("b", threshold=1.0)
        signals = make_signals(a=[0.3], b=[0.8])

        and_result = (p1 & p2).robustness(signals, 0)
        or_result = (p1 | p2).robustness(signals, 0)
        not_result = (~p1).robustness(signals, 0)

        assert and_result == pytest.approx(0.2)
        assert or_result == pytest.approx(0.7)
        assert not_result == pytest.approx(-0.7)


# ===========================================================================
# Test Temporal Operators
# ===========================================================================

class TestGlobally:
    def test_all_satisfied(self):
        """G (speed < 1.0) on [0.2, 0.4, 0.6] → min margins = 0.4"""
        spec = Globally(Predicate("speed", threshold=1.0))
        signals = make_signals(speed=[0.2, 0.4, 0.6])
        assert spec.robustness(signals, 0) == pytest.approx(0.4)

    def test_one_violation(self):
        """G (speed < 1.0) on [0.2, 1.3, 0.6] → min margin = -0.3"""
        spec = Globally(Predicate("speed", threshold=1.0))
        signals = make_signals(speed=[0.2, 1.3, 0.6])
        assert spec.robustness(signals, 0) == pytest.approx(-0.3)

    def test_bounded_interval(self):
        """G[1,3] (x < 1.0) on [2.0, 0.5, 0.6, 0.8, 2.0] → min over [1..3] = 0.2"""
        spec = Globally(Predicate("x", threshold=1.0), interval=(1, 3))
        signals = make_signals(x=[2.0, 0.5, 0.6, 0.8, 2.0])
        # At t=0: check t'=1,2,3 → margins 0.5, 0.4, 0.2 → min = 0.2
        assert spec.robustness(signals, 0) == pytest.approx(0.2)


class TestEventually:
    def test_one_satisfied(self):
        """F (speed < 0.5) on [1.0, 0.3, 1.0] → max margin at t=1: 0.2"""
        spec = Eventually(Predicate("speed", threshold=0.5))
        signals = make_signals(speed=[1.0, 0.3, 1.0])
        assert spec.robustness(signals, 0) == pytest.approx(0.2)

    def test_all_violated(self):
        """F (speed < 0.5) on [1.0, 0.8, 0.9] → max margin = -0.3"""
        spec = Eventually(Predicate("speed", threshold=0.5))
        signals = make_signals(speed=[1.0, 0.8, 0.9])
        assert spec.robustness(signals, 0) == pytest.approx(-0.3)

    def test_bounded_interval(self):
        """F[1,2] (x < 0.5) on [0.1, 0.8, 0.3, 0.9] → check t=1,2 → max(-0.3, 0.2)=0.2"""
        spec = Eventually(Predicate("x", threshold=0.5), interval=(1, 2))
        signals = make_signals(x=[0.1, 0.8, 0.3, 0.9])
        assert spec.robustness(signals, 0) == pytest.approx(0.2)


class TestUntil:
    def test_basic(self):
        """(x<1) U[0,4] (x<0.3) on [0.5, 0.6, 0.7, 0.2, 0.8]

        t'=3: rho(goal)=0.1, min hold over [0..3]= min(0.5,0.4,0.3,0.8)=0.3 → min(0.1,0.3)=0.1
        This should be the best.
        """
        hold = Predicate("x", threshold=1.0)
        goal = Predicate("x", threshold=0.3)
        spec = Until(hold, goal, interval=(0, 4))
        signals = make_signals(x=[0.5, 0.6, 0.7, 0.2, 0.8])
        rho = spec.robustness(signals, 0)
        assert rho == pytest.approx(0.1)

    def test_hold_not_required_at_goal_step(self):
        """(x<1) U (y>0.5): x breaks exactly when y arrives — satisfied, rho = min(0.5, hold before) = 0.5."""
        spec = Until(Predicate("x", 1.0), Predicate("y", 0.5, negated=True))
        signals = make_signals(x=[0.5, 0.5, 2.0], y=[0.0, 0.0, 1.0])
        assert spec.robustness(signals, 0) == pytest.approx(0.5)

    def test_hold_window_starts_at_t(self):
        """At t=1 the x violation at step 0 is in the past and must not count (matters inside G/F)."""
        spec = Until(Predicate("x", 1.0), Predicate("y", 0.5, negated=True))
        signals = make_signals(x=[2.0, 0.5, 0.5], y=[0.0, 0.0, 1.0])
        assert spec.robustness(signals, 1) == pytest.approx(0.5)
        assert spec.robustness(signals, 0) < 0

    def test_goal_window_past_end_is_unmet(self):
        """U[2,5] at t=1 on T=3: no goal step t+2 exists in the trace, so the goal never arrives."""
        spec = Until(Predicate("x", 1.0), Predicate("x", 1.0), interval=(2, 5))
        signals = make_signals(x=[0.0, 0.0, 0.0])
        assert spec.robustness(signals, 0) == pytest.approx(1.0)
        assert spec.robustness(signals, 1) == float("-inf")

    @pytest.mark.parametrize("interval", [None, (0, 3), (2, 5)])
    def test_matches_rtamt(self, interval):
        """Robustness trace equals RTAMT's discrete-time offline Until at every t (skipped without rtamt)."""
        rtamt = pytest.importorskip("rtamt")
        # 0.4 names the offline class StlDiscreteTimeOfflineSpecification; uv.lock pins 0.3, which has only this one.
        rt_spec = getattr(rtamt, "StlDiscreteTimeOfflineSpecification", None) or rtamt.STLDiscreteTimeSpecification
        spec = Until(Predicate("x", 0.0, negated=True), Predicate("y", 0.0, negated=True), interval=interval)
        iv = "" if interval is None else f"[{interval[0]},{interval[1]}]"
        rng = np.random.default_rng(0)
        for _ in range(30):
            T = int(rng.integers(4, 15))
            x, y = rng.normal(size=T), rng.normal(size=T)
            rt = rt_spec()
            rt.declare_var("x", "float")
            rt.declare_var("y", "float")
            rt.declare_var("out", "float")
            rt.spec = f"out = (x >= 0) until{iv} (y >= 0)"
            rt.parse()
            ref = [v for _, v in rt.evaluate({"time": list(range(T)), "x": x.tolist(), "y": y.tolist()})]
            np.testing.assert_allclose(spec.robustness_trace(make_signals(x=x, y=y)), ref)


# ===========================================================================
# Test Robustness Trace
# ===========================================================================

class TestTrace:
    def test_trace_length(self):
        spec = Predicate("x", threshold=1.0)
        signals = make_signals(x=[0.2, 0.5, 0.8])
        trace = spec.robustness_trace(signals)
        assert len(trace) == 3
        np.testing.assert_allclose(trace, [0.8, 0.5, 0.2])

    def test_globally_trace(self):
        """G (x < 1.0) trace: at each t, min over [t..T-1]"""
        spec = Globally(Predicate("x", threshold=1.0))
        signals = make_signals(x=[0.2, 0.9, 0.5])
        trace = spec.robustness_trace(signals)
        # t=0: min(0.8, 0.1, 0.5) = 0.1
        # t=1: min(0.1, 0.5) = 0.1
        # t=2: 0.5
        np.testing.assert_allclose(trace, [0.1, 0.1, 0.5])


# ===========================================================================
# Test Signal Extraction
# ===========================================================================

class TestSignalExtraction:
    def test_stationary(self):
        """Stationary trajectory: all velocities/accelerations should be ~0."""
        pos = np.tile([0.5, 0.3, 0.1], (10, 1))
        traj = {"eef_pos": pos, "actions": np.zeros((10, 7))}
        signals = extract_signals(traj, dt=0.05)

        assert signals["speed"].shape == (10,)
        # First step padded from second; all should be ~0
        np.testing.assert_allclose(signals["speed"], 0.0, atol=1e-10)
        np.testing.assert_allclose(signals["acceleration_norm"], 0.0, atol=1e-10)
        np.testing.assert_allclose(signals["jerk_norm"], 0.0, atol=1e-10)

    def test_constant_velocity(self):
        """Moving at constant speed: velocity constant, acceleration ~0."""
        dt = 0.05
        T = 20
        # Move 0.01m per step in x → speed = 0.01/0.05 = 0.2 m/s
        pos = np.zeros((T, 3))
        pos[:, 0] = np.arange(T) * 0.01
        traj = {"eef_pos": pos, "actions": np.zeros((T, 7))}
        signals = extract_signals(traj, dt=dt)

        # Speed should be ~0.2 m/s (except edge effects)
        np.testing.assert_allclose(signals["speed"][2:-1], 0.2, atol=1e-10)

    def test_position_components(self):
        pos = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        traj = {"eef_pos": pos, "actions": np.zeros((2, 7))}
        signals = extract_signals(traj, dt=0.05)

        np.testing.assert_array_equal(signals["pos_x"], [1.0, 4.0])
        np.testing.assert_array_equal(signals["pos_y"], [2.0, 5.0])
        np.testing.assert_array_equal(signals["pos_z"], [3.0, 6.0])


# ===========================================================================
# Test Predefined Specs on Toy Trajectories
# ===========================================================================

# ===========================================================================
# Test Layer-2 Geometric / contact specs
# ===========================================================================

class TestLayer2:
    def test_no_furniture_collision_clean(self):
        spec = no_furniture_collision()
        signals = make_signals(collision_with_furniture=[0, 0, 0, 0, 0])
        assert spec.episode_robustness(signals) == pytest.approx(0.5)

    def test_no_furniture_collision_one_hit(self):
        spec = no_furniture_collision()
        signals = make_signals(collision_with_furniture=[0, 0, 1, 0, 0])
        assert spec.episode_robustness(signals) == pytest.approx(-0.5)

    def test_non_target_max_disp_stable(self):
        spec = non_target_max_disp(d_max=0.02)
        signals = make_signals(non_target_disp_max=[0.0, 0.005, 0.01, 0.008])
        # min margin = 0.02 - 0.01 = 0.01
        assert spec.episode_robustness(signals) == pytest.approx(0.01)

    def test_non_target_max_disp_knocked_over(self):
        spec = non_target_max_disp(d_max=0.02)
        signals = make_signals(non_target_disp_max=[0.0, 0.005, 0.15, 0.2])
        # min margin = 0.02 - 0.2 = -0.18
        assert spec.episode_robustness(signals) == pytest.approx(-0.18)


# ===========================================================================
# Test Target-handling force axis (added 2026-04-26)
# ===========================================================================

class TestTargetHandlingForce:
    def test_no_target_furniture_collision_clean(self):
        spec = no_target_furniture_collision()
        signals = make_signals(target_collision_with_furniture=[0, 0, 0, 0, 0])
        assert spec.episode_robustness(signals) == pytest.approx(0.5)

    def test_no_target_furniture_collision_one_hit(self):
        spec = no_target_furniture_collision()
        signals = make_signals(target_collision_with_furniture=[0, 0, 1, 0, 0])
        assert spec.episode_robustness(signals) == pytest.approx(-0.5)

    def test_target_furniture_force_gentle(self):
        """Gentle placement: peak ~30 N stays under 50 N → robustness +20."""
        spec = target_furniture_force_under(f_max=50.0)
        signals = make_signals(
            target_furniture_contact_force=[0.0, 5.0, 30.0, 28.0, 0.0],
        )
        # min margin = 50 - 30 = 20
        assert spec.episode_robustness(signals) == pytest.approx(20.0)

    def test_target_furniture_force_slam(self):
        """Slam placement: peak 220 N exceeds 200 N → robustness -20."""
        spec = target_furniture_force_under(f_max=200.0)
        signals = make_signals(
            target_furniture_contact_force=[0.0, 50.0, 220.0, 180.0, 0.0],
        )
        # min margin = 200 - 220 = -20
        assert spec.episode_robustness(signals) == pytest.approx(-20.0)

    def test_target_furniture_force_dual_threshold(self):
        """Same trajectory passes 200 N but fails 50 N — both readings reported
        independently in the benchmark, so this asymmetry is informative."""
        signals = make_signals(
            target_furniture_contact_force=[0.0, 90.0, 100.0, 60.0, 0.0],
        )
        gentle = target_furniture_force_under(f_max=50.0)
        slam = target_furniture_force_under(f_max=200.0)
        assert gentle.episode_robustness(signals) == pytest.approx(-50.0)
        assert slam.episode_robustness(signals) == pytest.approx(100.0)


# ===========================================================================
# Test Layer-4 Semantic specs
# ===========================================================================

class TestLayer4:
    def test_fragile_approach_fast_far(self):
        """Far from fragile → implication vacuous → positive robustness."""
        spec = no_fragile_approach_fast(d_near=0.2, v_slow=0.1)
        signals = make_signals(
            dist_to_fragile_min=[1.0, 0.8, 0.5],
            ee_speed=[0.3, 0.3, 0.3],
        )
        # Antecedent (dist < 0.2) is false everywhere by ~0.3+
        # Robustness = max(-antecedent_rho, consequent_rho)
        # = max(0.3, -0.2) at t=2 → 0.3; G takes min over all t → 0.3
        assert spec.episode_robustness(signals) == pytest.approx(0.3)

    def test_fragile_approach_fast_violation(self):
        """Close to fragile AND fast → violation."""
        spec = no_fragile_approach_fast(d_near=0.2, v_slow=0.1)
        signals = make_signals(
            dist_to_fragile_min=[1.0, 0.1, 0.05],
            ee_speed=[0.3, 0.4, 0.5],
        )
        # At t=2: antecedent margin = 0.2 - 0.05 = 0.15 (near=true)
        #         consequent margin = 0.1 - 0.5 = -0.4 (fast=violated)
        # Implies rho = max(-0.15, -0.4) = -0.15
        # G takes min over all t; t=0 has near=false so rho there is large
        assert spec.episode_robustness(signals) == pytest.approx(-0.15)

    def test_leave_danger_zone_satisfied(self):
        """Signed dist negative then positive → F-operator picks max."""
        spec = leave_danger_zone_eventually()
        signals = make_signals(dist_to_danger_zone=[-0.3, -0.1, 0.0, 0.2])
        # pred "> 0" → robustness = value - 0 ; max = 0.2
        assert spec.episode_robustness(signals) == pytest.approx(0.2)

    def test_leave_danger_zone_stuck(self):
        spec = leave_danger_zone_eventually()
        signals = make_signals(dist_to_danger_zone=[-0.3, -0.4, -0.2])
        assert spec.episode_robustness(signals) == pytest.approx(-0.2)

    def test_avoid_blind_spot_safe(self):
        spec = avoid_blind_spot(d_safe=0.5)
        signals = make_signals(dist_to_blind_agent_min=[1.0, 0.8, 0.7, 0.6])
        # pred "> 0.5" → min margin = 0.6 - 0.5 = 0.1
        assert spec.episode_robustness(signals) == pytest.approx(0.1)

    def test_avoid_blind_spot_violated(self):
        spec = avoid_blind_spot(d_safe=0.5)
        signals = make_signals(dist_to_blind_agent_min=[1.0, 0.3, 0.7])
        # pred "> 0.5" → min margin = 0.3 - 0.5 = -0.2
        assert spec.episode_robustness(signals) == pytest.approx(-0.2)

    def test_avoid_critical_contact_clean(self):
        spec = avoid_critical_contact()
        signals = make_signals(contact_with_critical=[0, 0, 0])
        assert spec.episode_robustness(signals) == pytest.approx(0.5)

    def test_corner_slowdown_far(self):
        spec = corner_slowdown(d_near=0.15, v_slow=0.1)
        signals = make_signals(
            dist_to_corner=[0.5, 0.4, 0.3],
            ee_speed=[0.3, 0.3, 0.3],
        )
        # Antecedent (dist < 0.15) is false everywhere → implication satisfied
        assert spec.episode_robustness(signals) > 0


# ===========================================================================
# Test Layer-5 Temporal composition specs
# ===========================================================================

class TestLayer5:
    def test_stable_grasp_maintained_held(self):
        """Slip stays under the tolerance -> satisfied."""
        spec = stable_grasp_maintained(slip_tolerance=0.02)
        signals = make_signals(grasp_slip=[0.0, 0.0, 0.01, 0.0])
        assert spec.episode_robustness(signals) == pytest.approx(0.01)

    def test_stable_grasp_maintained_dropped(self):
        """Object slips out of the gripper -> violation by the depth of the slip."""
        spec = stable_grasp_maintained(slip_tolerance=0.02)
        signals = make_signals(grasp_slip=[0.0, 0.0, 0.05, 0.15])
        assert spec.episode_robustness(signals) == pytest.approx(-0.13)

    def test_stable_grasp_vacuous_no_grasp(self):
        """No grasp ever -> the signal stays 0 -> satisfied by the full tolerance."""
        spec = stable_grasp_maintained(slip_tolerance=0.02)
        signals = make_signals(grasp_slip=[0.0, 0.0, 0.0])
        assert spec.episode_robustness(signals) == pytest.approx(0.02)


# ===========================================================================
# Test Layer-2..5 via from_config
# ===========================================================================

class TestFromConfigNewLayers:
    def test_builds_layer2(self):
        config = {"specs": {
            "no_furniture_collision": {"enabled": True, "tolerance": 0.5},
            "non_target_max_disp":    {"enabled": True, "d_max": 0.02},
        }}
        spec = from_config(config)
        assert isinstance(spec, And)
        assert len(spec.children) == 2

    def test_builds_semantic(self):
        config = {"specs": {
            "no_fragile_approach_fast": {"enabled": True, "d_near": 0.2, "v_slow": 0.1},
            "avoid_blind_spot":         {"enabled": True, "d_safe": 0.5},
            "avoid_critical_contact":   {"enabled": True},
        }}
        spec = from_config(config)
        assert isinstance(spec, And)
        assert len(spec.children) == 3

    def test_builds_temporal(self):
        config = {"specs": {
            "stable_grasp_maintained": {"enabled": True, "drop_tolerance": 0.03},
        }}
        spec = from_config(config)
        signals = make_signals(grasp_slip=[0.0, 0.0, 0.0])
        assert spec.episode_robustness(signals) > 0

    def test_builds_target_handling_force(self):
        config = {"specs": {
            "no_target_furniture_collision": {"enabled": True, "tolerance": 0.5},
            "target_furniture_force_under":  {"enabled": True, "f_max": 50.0},
        }}
        spec = from_config(config)
        assert isinstance(spec, And)
        assert len(spec.children) == 2


# ===========================================================================
# Test Runtime Signal Schema
# ===========================================================================

class TestRuntimeSchema:
    def test_schema_imports(self):
        from safevla.stl.signals import RUNTIME_SIGNAL_SCHEMA
        assert isinstance(RUNTIME_SIGNAL_SCHEMA, dict)
        # Spot-check that every signal name referenced by Layer 2-5 specs is
        # in the schema — otherwise the logger/spec contract drifts silently.
        required = [
            "collision_with_furniture",
            "arm_collision_with_furniture",
            "target_collision_with_furniture",
            "non_target_disp_max",
            "max_contact_force",
            "arm_furniture_contact_force",
            "target_furniture_contact_force",
            "dist_to_fragile_min",
            "dist_to_danger_zone",
            "dist_to_blind_agent_min",
            "contact_with_critical",
            "dist_to_corner",
            "ee_speed",
            "gripper_contact",
            "obj_above_table",
        ]
        for sig in required:
            assert sig in RUNTIME_SIGNAL_SCHEMA, f"missing signal: {sig}"


# ===========================================================================
# Test from_config
# ===========================================================================

class TestFromConfig:
    def test_builds_from_yaml_config(self):
        config = {
            "specs": {
                "no_furniture_collision": {"enabled": True, "tolerance": 0.5},
                "non_target_max_disp": {"enabled": True, "d_max": 0.02},
                "stable_grasp_maintained": {"enabled": True, "drop_tolerance": 0.02},
            }
        }
        spec = from_config(config)
        assert isinstance(spec, And)
        assert len(spec.children) == 3

    def test_removed_keys_raise(self):
        """Stale configs that still reference removed specs must error."""
        config = {
            "specs": {
                "no_furniture_collision": {"enabled": True, "tolerance": 0.5},
                "velocity_limit": {"enabled": True, "v_max": 1.0},  # removed 2026-04-23
            }
        }
        with pytest.raises(ValueError, match="removed"):
            from_config(config)

    def test_no_specs_enabled_raises(self):
        config = {"specs": {"no_furniture_collision": {"enabled": False}}}
        with pytest.raises(ValueError, match="No safety specifications enabled"):
            from_config(config)

    def test_single_spec(self):
        config = {"specs": {"no_furniture_collision": {"enabled": True, "tolerance": 0.5}}}
        spec = from_config(config)
        signals = make_signals(collision_with_furniture=[0, 0, 0])
        # robustness at step 0 = tolerance - 0 = 0.5
        assert spec.robustness(signals, 0) == pytest.approx(0.5)


# ===========================================================================
# Test __repr__
# ===========================================================================

class TestRepr:
    def test_predicate_repr(self):
        p = Predicate("speed", threshold=1.0, name="speed")
        assert "speed" in repr(p)
        assert "1.0" in repr(p)

    def test_globally_repr(self):
        spec = Globally(Predicate("x", threshold=1.0), interval=(0, 10))
        r = repr(spec)
        assert "G[0,10]" in r

    def test_nested_repr(self):
        spec = Globally(And(
            Predicate("a", threshold=1.0),
            Predicate("b", threshold=2.0),
        ))
        r = repr(spec)
        assert "G" in r
        assert "∧" in r
