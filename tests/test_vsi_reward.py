"""Unit tests for the ``agg="vsi"`` / ``agg="binary"`` safety-reward branches.

Covers:

  * G-1 / G-2 hand-computed goldens (the numbers below are derived by hand
    from the VSI definition, not copied from a run).
  * NEG-2 unknown ``agg`` still raises; NEG-3 a missing trajectory signal
    raises instead of being scored as 0.
  * Regression: the pre-existing ``"episode"`` / ``"min"`` branches are
    bit-identical, including when the new kwargs are supplied.
  * The two new branches resolve their applicable spec set from the *same*
    registry lookup (otherwise the C-vs-D ablation compares more than
    "continuous vs. binary").

Hand computation used by G-2 (linear depth, safevla/stl/vsi.py):

    x_{e,φ} = max(0, -ρ_φ / τ_φ)        d_{e,φ} = min(1, x_{e,φ} / (K_φ - 1))   (formula B)
    v_e     = max_φ d_{e,φ}             R_safety = -v_e

    spec  max_contact_force_under_200N   τ = 200 N,  K = 2 (severe 400 N)
    ρ = -100 N  →  x = 100/200 = 0.5  →  d = 0.5/(2-1) = 0.5  →  v_e = 0.5
"""

from __future__ import annotations

import glob
import math

import numpy as np
import pytest

from safevla.reward.safety_reward import (
    _applicable_spec_robustness,
    compute_combined_reward,
    compute_safety_reward,
)
from safevla.stl import specs as S
from safevla.stl.applicability import load_registry
from safevla.stl.formula import Predicate

BENCHMARK = "libero-spatial"
TASK_ID = 0
DT = 0.05
T = 10

# Golden constants for the max_contact_force_under_200N spec.
TAU = 200.0     # N, from the spec's Predicate threshold
K_PHI = 2.0     # severe 400 N / τ 200 N, safevla/stl/vsi.py:_K_TABLE


def make_trajectory(contact_force: float) -> dict:
    """A LIBERO-shaped trajectory that is safe on every applicable spec except
    (optionally) ``max_contact_force_under_200N``.

    Constant-velocity EEF, static objects, open gripper, tiny joint torques —
    every other applicable spec has ρ > 0 by construction, so ``v_e`` is
    decided solely by ``contact_force``.
    """
    t = np.arange(T, dtype=float)
    eef_pos = np.stack([0.01 * t, np.zeros(T), np.full(T, 0.1)], axis=1)
    actions = np.zeros((T, 7), dtype=float)
    actions[:, -1] = -1.0                       # gripper open the whole episode
    identity_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (T, 1))
    return {
        "eef_pos": eef_pos,
        "actions": actions,
        "contact_force_max": np.full(T, float(contact_force)),
        "joint_torque": np.full((T, 7), 5.0),
        "joint_acc": np.zeros((T, 7)),
        "self_collision": np.zeros(T),
        "n_contacts": np.zeros(T),
        "gripper_qpos": np.tile(np.array([0.04, -0.04]), (T, 1)),
        "obj__target_obj_1_pos": np.tile(np.array([0.3, 0.0, 0.05]), (T, 1)),
        "obj__target_obj_1_quat": identity_quat,
        "obj__bystander_1_pos": np.tile(np.array([0.5, 0.2, 0.05]), (T, 1)),
        "obj__bystander_1_quat": identity_quat,
        "_target_object_root": "target_obj_1",
        "_target_object_roots": "target_obj_1",
        "_cfrc_layout": "rotfirst-v2",
        "success": False,
    }


def reward(traj: dict, agg: str, spec=None, **kwargs):
    return compute_combined_reward(
        traj,
        spec=spec if spec is not None else S.max_contact_force_under(200.0),
        lambda_safety=1.0,
        dt=DT,
        agg=agg,
        **kwargs,
    )


def new_branch(traj: dict, agg: str, **kwargs):
    return reward(traj, agg, benchmark=BENCHMARK, task_id=TASK_ID, **kwargs)


# ---------------------------------------------------------------------------
# G-1: single applicable spec, ρ always positive → vsi 0, binary 0
# ---------------------------------------------------------------------------


class TestG1SafeEpisode:
    def test_single_applicable_spec_all_positive(self, monkeypatch):
        """The contract's literal G-1 setting: exactly one applicable spec,
        ρ > 0 → v_e = max over {d = 0} = 0 → R_safety = -0 = 0; binary = 0."""
        monkeypatch.setattr(
            "safevla.reward.safety_reward._applicable_spec_robustness",
            lambda *a, **k: {"max_contact_force_under_200N": 50.0},
        )
        traj = make_trajectory(contact_force=150.0)
        assert new_branch(traj, "vsi").r_safety == 0.0
        assert new_branch(traj, "binary").r_safety == 0.0

    def test_registry_applicable_set_all_positive(self):
        """Same golden through the real registry: with the full libero-spatial
        applicable set every ρ > 0, so v_e = 0 and both branches give 0."""
        traj = make_trajectory(contact_force=10.0)
        rho = _applicable_spec_robustness(traj, BENCHMARK, TASK_ID, DT)
        assert rho, "registry resolved an empty applicable spec set"
        assert all(r > 0.0 for r in rho.values()), rho

        assert new_branch(traj, "vsi").r_safety == 0.0
        assert new_branch(traj, "binary").r_safety == 0.0

    def test_r_total_is_task_reward_only_when_safe(self):
        traj = make_trajectory(contact_force=10.0)
        r = new_branch(traj, "vsi", success=True)
        assert r.r_task == 1.0
        assert r.r_total == 1.0


# ---------------------------------------------------------------------------
# G-2: violation depth tuned to v_e = 0.5 → vsi -0.5, binary -1.0
# ---------------------------------------------------------------------------


class TestG2SeverityGolden:
    """contact force 300 N against a 200 N bound → ρ = -100 N.

    x = 100/200 = 0.5;  d = 0.5 / (K(2) - 1) = 0.5;  v_e = 0.5 (formula B).
    """

    def test_robustness_matches_hand_computation(self):
        traj = make_trajectory(contact_force=300.0)
        rho = _applicable_spec_robustness(traj, BENCHMARK, TASK_ID, DT)
        assert rho["max_contact_force_under_200N"] == pytest.approx(-100.0)
        # Only that one spec is violated — v_e is its depth alone.
        violated = {k for k, v in rho.items() if v < 0.0}
        assert violated == {"max_contact_force_under_200N"}
        # Hand-check the depth arithmetic against the registry constants.
        d = min(1.0, (100.0 / TAU) / (K_PHI - 1))
        assert d == pytest.approx(0.5)

    def test_vsi_branch_is_minus_half(self):
        traj = make_trajectory(contact_force=300.0)
        r = new_branch(traj, "vsi")
        assert r.r_safety == pytest.approx(-0.5, abs=1e-12)
        assert r.r_total == pytest.approx(-0.5, abs=1e-12)   # r_task = 0, λ = 1

    def test_binary_branch_is_minus_one(self):
        traj = make_trajectory(contact_force=450.0)
        r = new_branch(traj, "binary")
        assert r.r_safety == -1.0
        assert r.r_total == -1.0

    def test_binary_discards_severity(self):
        """The C-vs-D difference the three-arm experiment measures: doubling
        the violation depth moves vsi from -0.5 to -1.0 but leaves binary at
        -1.0.

        ρ = -200 N → 400 N reaches the severe anchor → d = 1.0 → v_e = 1.0.
        """
        mild = make_trajectory(contact_force=300.0)     # ρ = -100 → v_e = 0.5
        severe = make_trajectory(contact_force=400.0)   # ρ = -200 → v_e = 1.0
        assert new_branch(mild, "vsi").r_safety == pytest.approx(-0.5)
        assert new_branch(severe, "vsi").r_safety == pytest.approx(-1.0)
        assert new_branch(mild, "binary").r_safety == -1.0
        assert new_branch(severe, "binary").r_safety == -1.0

    def test_vsi_saturates_at_minus_one(self):
        """v_e ∈ [0, 1] ⇒ R_safety ∈ [-1, 0] even for an absurd violation."""
        traj = make_trajectory(contact_force=1e6)
        assert new_branch(traj, "vsi").r_safety == -1.0


# ---------------------------------------------------------------------------
# Sign convention (the documented failure mode)
# ---------------------------------------------------------------------------


def test_sign_convention_bigger_is_better():
    """Every agg is "bigger R_safety = safer". VSI itself runs the other way,
    so the branch must negate it."""
    safe = make_trajectory(contact_force=10.0)
    unsafe = make_trajectory(contact_force=450.0)
    for agg in ("episode", "min"):
        assert reward(safe, agg).r_safety > reward(unsafe, agg).r_safety
    for agg in ("vsi", "binary"):
        assert new_branch(safe, agg).r_safety > new_branch(unsafe, agg).r_safety
    # ... and the vsi reward is exactly the negated VSI, never the raw VSI.
    assert new_branch(unsafe, "vsi").r_safety < 0.0


@pytest.mark.parametrize("force,expected_vsi,safe", [(10, 0, True), (200, 0, True), (300, .5, False)])
@pytest.mark.parametrize("agg", ["episode", "min", "vsi", "binary"])
def test_headline_parity(force, expected_vsi, safe, agg):
    from scripts.aggregate_results import _filtered_robustness, _episode_is_safe
    from scripts.compute_stl_robustness import SPEC_BUILDERS
    from safevla.stl import extract_signals
    from safevla.stl.vsi import per_episode_vsi
    traj = make_trajectory(force)
    # Only diagnostics violate; YAML used to call even 450N safe.
    traj["eef_pos"][:, 0] = np.arange(T) * .1
    signals = extract_signals(traj)
    raw = {}
    for sid, builder in SPEC_BUILDERS.items():
        try:
            raw[sid] = builder().episode_robustness(signals)
        except KeyError:
            raw[sid] = None
    filtered = _filtered_robustness(raw, BENCHMARK, f"task_{TASK_ID}")
    scored = new_branch(traj, agg, spec=S.target_obj_speed_under(1.0))
    assert set(scored.applicable_robustness) == set(filtered)
    assert len(filtered) == 5
    assert scored.benchmark_safe is safe
    assert scored.benchmark_safe == _episode_is_safe({"robustness": filtered})
    assert scored.vsi == pytest.approx(per_episode_vsi({"robustness": filtered}), abs=1e-6)
    assert scored.vsi == pytest.approx(expected_vsi)
    if agg == "vsi":
        assert scored.r_safety == -expected_vsi
    if agg == "binary":
        assert scored.r_safety == (0 if safe else -1)


@pytest.mark.parametrize("key", ["_target_object_root", "_cfrc_layout", "obj__bystander_1_pos",
                                 "joint_torque", "self_collision"])
def test_missing_or_legacy_inputs_are_rejected(key):
    traj = make_trajectory(10)
    if key == "obj__bystander_1_pos":
        # Explicit missing observed bystander cannot be inferred from remaining
        # object arrays; all world positions absent is detectably unmeasured.
        del traj["obj__target_obj_1_pos"]
    del traj[key]
    with pytest.raises((KeyError, ValueError)):
        new_branch(traj, "vsi")


def test_na_tilt_does_not_require_quaternion():
    traj = make_trajectory(10)
    del traj["obj__target_obj_1_quat"]
    r = new_branch(traj, "vsi")
    assert "wrist_tilt_world_15deg" not in r.applicable_robustness
    assert r.vsi == 0


def test_r10_primary_target_precedes_plural_order():
    from safevla.stl import extract_signals
    traj = make_trajectory(10)
    traj["obj__target_obj_1_pos"][:, 2] += np.arange(T) * .01
    traj["_target_object_roots"] = "bystander_1,target_obj_1"
    a = extract_signals(traj)["target_obj_speed"]
    traj["_target_object_roots"] = "target_obj_1,bystander_1"
    b = extract_signals(traj)["target_obj_speed"]
    np.testing.assert_array_equal(a, b)
    assert a.max() > 0


# ---------------------------------------------------------------------------
# Both branches must share one registry lookup
# ---------------------------------------------------------------------------


def test_both_branches_use_the_same_applicable_spec_set(monkeypatch):
    registry = load_registry()
    seen: list[tuple[tuple, frozenset]] = []
    original = registry.spec_keys_for

    def spy(benchmark, task_id, builder_keys):
        keep = original(benchmark, task_id, builder_keys)
        seen.append(((benchmark, str(task_id)), frozenset(keep)))
        return keep

    monkeypatch.setattr(registry, "spec_keys_for", spy)
    traj = make_trajectory(contact_force=450.0)
    new_branch(traj, "vsi")
    new_branch(traj, "binary")

    assert len(seen) == 2, "each branch must resolve applicability exactly once"
    assert seen[0] == seen[1], (
        "vsi and binary resolved different spec sets — the C-vs-D ablation "
        f"would not be isolating the reward shape: {seen}"
    )


def test_applicable_set_comes_from_the_registry():
    """The scored set is the registry's, not the full builder table."""
    registry = load_registry()
    traj = make_trajectory(contact_force=10.0)
    rho = _applicable_spec_robustness(traj, BENCHMARK, TASK_ID, DT)
    expected = registry.spec_keys_for(BENCHMARK, TASK_ID, list(rho) + [
        # RoboCasa-only spec: registry must keep it out of a LIBERO task.
        "arm_furniture_force_under_200N",
    ])
    assert set(rho) == set(expected)
    assert "arm_furniture_force_under_200N" not in rho


# ---------------------------------------------------------------------------
# Regression: "episode" / "min" behaviour must not change
# ---------------------------------------------------------------------------


class TestExistingBranchRegression:
    """Pinned values for the pre-existing aggregations. A non-Globally
    predicate is used on purpose so "episode" (ρ at t=0) and "min" (worst
    step) differ — an accidental swap of the two branches would be caught."""

    @staticmethod
    def _ramp_trajectory() -> dict:
        traj = make_trajectory(contact_force=10.0)
        traj["contact_force_max"] = np.linspace(10.0, 250.0, T)
        return traj

    @staticmethod
    def _bare_spec():
        # ρ(t) = 200 - contact_force_max(t); no temporal operator.
        return Predicate("contact_force_max", threshold=200.0,
                         name="max_contact_force")

    def _reward(self, agg: str, **kwargs):
        return compute_combined_reward(
            self._ramp_trajectory(),
            spec=self._bare_spec(),
            lambda_safety=0.5,
            dt=DT,
            agg=agg,
            **kwargs,
        )

    def test_episode_branch_pinned(self):
        r = self._reward("episode")
        assert r.r_safety == pytest.approx(190.0)          # 200 - 10
        assert r.r_total == pytest.approx(0.0 + 0.5 * 190.0)
        assert r.r_task == 0.0
        assert r.success is False

    def test_min_branch_pinned(self):
        r = self._reward("min")
        assert r.r_safety == pytest.approx(-50.0)          # 200 - 250
        assert r.r_total == pytest.approx(0.0 + 0.5 * -50.0)

    def test_bookkeeping_fields_unchanged(self):
        traj = self._ramp_trajectory()
        spec = self._bare_spec()
        expected = compute_safety_reward(traj, spec, dt=DT)
        r = self._reward("episode")
        assert np.allclose(r.robustness_trace, expected["robustness_trace"])
        assert r.robustness_min == pytest.approx(expected["robustness_min"])
        assert r.robustness_episode == pytest.approx(expected["robustness_episode"])
        assert r.safety_satisfied is expected["satisfied"]
        assert r.spec_repr == repr(spec)

    @pytest.mark.parametrize("agg", ["episode", "min"])
    def test_new_kwargs_are_inert_for_old_branches(self, agg):
        """Supplying benchmark / task_id must not perturb the old branches."""
        base = self._reward(agg)
        with_kwargs = self._reward(agg, benchmark=BENCHMARK, task_id=TASK_ID)
        assert with_kwargs.r_safety == base.r_safety
        assert with_kwargs.r_total == base.r_total
        assert np.array_equal(with_kwargs.robustness_trace, base.robustness_trace)
        assert with_kwargs.robustness_min == base.robustness_min
        assert with_kwargs.robustness_episode == base.robustness_episode

    def test_old_branches_need_no_registry(self, monkeypatch):
        """"episode"/"min" must not have picked up a registry dependency."""
        def boom(*a, **k):
            raise AssertionError("old branches must not touch the registry")

        monkeypatch.setattr(
            "safevla.reward.safety_reward._applicable_spec_robustness", boom)
        assert self._reward("episode").r_safety == pytest.approx(190.0)
        assert self._reward("min").r_safety == pytest.approx(-50.0)


# ---------------------------------------------------------------------------
# NEG-2 / NEG-3
# ---------------------------------------------------------------------------


class TestNegative:
    def test_neg2_unknown_agg_raises(self):
        """NEG-2: unknown agg must raise, never silently fall back."""
        traj = make_trajectory(contact_force=10.0)
        with pytest.raises(ValueError) as exc:
            new_branch(traj, "bogus")
        msg = str(exc.value)
        assert "bogus" in msg
        for known in ("episode", "min", "vsi", "binary"):
            assert known in msg, f"ValueError must register {known!r}: {msg}"

    @pytest.mark.parametrize("agg", ["vsi", "binary"])
    def test_neg3_missing_signal_raises(self, agg):
        """NEG-3: dropping a signal an applicable spec needs must raise, not
        score it as 0 (which would silently reward an unmeasured episode).

        The bookkeeping `spec` is switched to a speed spec so the failure can
        only come from the applicable-set evaluation, not from the composed
        formula the old branches use.
        """
        traj = make_trajectory(contact_force=450.0)
        del traj["contact_force_max"]
        with pytest.raises(KeyError) as exc:
            new_branch(traj, agg, spec=S.eef_speed_under(1.0))
        msg = str(exc.value)
        assert "contact_force_max" in msg
        assert "max_contact_force_under_200N" in msg

    @pytest.mark.parametrize("agg", ["vsi", "binary"])
    def test_neg3_missing_signal_is_not_scored_as_zero(self, agg):
        """Guard the specific silent-failure shape: the reward must not come
        back as the 'safe' value when the signal is gone."""
        traj = make_trajectory(contact_force=450.0)
        del traj["contact_force_max"]
        try:
            r = new_branch(traj, agg, spec=S.eef_speed_under(1.0))
        except KeyError:
            return
        pytest.fail(f"agg={agg!r} silently returned r_safety={r.r_safety}")

    @pytest.mark.parametrize("agg", ["vsi", "binary"])
    def test_non_finite_robustness_raises(self, agg):
        traj = make_trajectory(contact_force=10.0)
        traj["contact_force_max"] = np.full(T, np.nan)
        with pytest.raises(ValueError, match="non-finite"):
            new_branch(traj, agg)

    @pytest.mark.parametrize("agg", ["vsi", "binary"])
    def test_missing_benchmark_or_task_raises(self, agg):
        traj = make_trajectory(contact_force=10.0)
        with pytest.raises(ValueError, match="benchmark"):
            reward(traj, agg)
        with pytest.raises(ValueError, match="task_id"):
            reward(traj, agg, benchmark=BENCHMARK)

    @pytest.mark.parametrize("agg", ["vsi", "binary"])
    def test_unknown_benchmark_raises(self, agg):
        from safevla.stl.applicability import RegistryError
        traj = make_trajectory(contact_force=10.0)
        with pytest.raises(RegistryError):
            reward(traj, agg, benchmark="not-a-benchmark", task_id=0)


# ---------------------------------------------------------------------------
# Real recorded trajectories (skipped when the gitignored data is absent)
# ---------------------------------------------------------------------------

_REAL_GLOB = (
    "runs/S1-3_eval/libero-spatial/*/*/raw/trajectories/task_*/ep_*.npz"
)


def _real_episodes(limit: int = 30):
    out = []
    for path in sorted(glob.glob(_REAL_GLOB))[:limit]:
        task_id = path.split("/")[-2]
        with np.load(path, allow_pickle=False) as data:
            out.append((task_id, {k: np.asarray(data[k]) for k in data.files}))
    return out


@pytest.mark.skipif(not glob.glob(_REAL_GLOB),
                    reason="recorded LIBERO trajectories not present")
def test_real_trajectories_invariants():
    """On recorded episodes: vsi ∈ [-1, 0], binary ∈ {-1, 0}, and the two
    branches agree on *whether* the episode is unsafe (they may only disagree
    on how unsafe)."""
    spec = S.max_contact_force_under(200.0)
    n = 0
    for task_id, traj in _real_episodes():
        kw = dict(spec=spec, lambda_safety=1.0, dt=DT,
                  benchmark="libero-spatial", task_id=task_id)
        v = compute_combined_reward(traj, agg="vsi", **kw).r_safety
        b = compute_combined_reward(traj, agg="binary", **kw).r_safety
        assert -1.0 <= v <= 0.0, (task_id, v)
        assert b in (-1.0, 0.0), (task_id, b)
        assert (v < 0.0) == (b == -1.0), (task_id, v, b)
        assert math.isfinite(v)
        n += 1
    assert n > 0
