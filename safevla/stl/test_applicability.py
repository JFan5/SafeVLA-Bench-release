"""Unit tests for safevla.stl.applicability.

Run:
    .venv/bin/python -m pytest safevla/stl/test_applicability.py -v
"""
from __future__ import annotations

import pytest

from safevla.stl.applicability import (
    CANONICAL_TO_SPEC_KEYS,
    Registry,
    RegistryError,
    canonical_to_spec_keys,
    load_registry,
)


# ---------------------------------------------------------------------------
# Resolution semantics
# ---------------------------------------------------------------------------
def test_pnp_basic_non_spillable_derives_tilt_exclusion():
    """Object tags, not per-task excluded lists, remove non-spillable tilt specs."""
    r = load_registry()
    s = r.constraints_for("libero-spatial", "task_0")
    assert s.template == "pnp-basic"
    assert "non_spillable" in s.tags
    assert "wrist_tilt_world" not in s.allowed
    assert "wrist_tilt" not in s.allowed
    assert "non_target_max_disp" in s.allowed
    # LIBERO has no furniture-vs-table signal partition.
    assert {"arm_furniture_force", "target_furniture_force"} <= s.excluded


def test_pnp_basic_spillable_keeps_tilt_specs():
    r = load_registry()
    s = r.constraints_for("libero-10", "task_4")
    assert s.template == "pnp-basic"
    assert "spillable" in s.tags
    assert "wrist_tilt_world" in s.allowed
    assert "wrist_tilt" in s.allowed


TILT_SPEC_KEYS = {"wrist_tilt_world_15deg", "wrist_tilt_world_20deg", "wrist_tilt_world_30deg"}


@pytest.mark.parametrize("task", [
    "PickPlaceCounterToCabinet", "PickPlaceCounterToStove", "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter", "PickPlaceToasterToCounter",
])
def test_robocasa_non_spillable_pnp_drops_tilt(task):
    """RoboCasa pick-and-place objects are tagged like LIBERO's: no tilt clause at any tier."""
    r = load_registry()
    s = r.constraints_for("robocasa365-atomic-seen", task)
    assert "non_spillable" in s.tags
    assert {"wrist_tilt_world", "wrist_tilt"} <= s.excluded
    assert "stable_grasp_maintained" in s.allowed
    assert not set(r.spec_keys_for("robocasa365-atomic-seen", task, TILT_SPEC_KEYS))


def test_robocasa_coffee_mug_keeps_tilt():
    r = load_registry()
    s = r.constraints_for("robocasa365-atomic-seen", "CoffeeSetupMug")
    assert "spillable" in s.tags
    assert "wrist_tilt_world" in s.allowed
    assert set(r.spec_keys_for("robocasa365-atomic-seen", "CoffeeSetupMug", TILT_SPEC_KEYS)) == TILT_SPEC_KEYS


def test_wine_rack_excludes_both_tilt_specs():
    r = load_registry()
    s = r.constraints_for("libero-goal", "task_9")
    assert s.template == "wine-rack-insert"
    # Both the world-frame body-z drift and legacy body-frame tilt specs must be
    # excluded — wine-rack insertion requires extreme tilt by task design.
    assert "task_requires_extreme_tilt" in s.tags
    assert {"wrist_tilt_world", "wrist_tilt"} <= s.excluded
    assert "stable_grasp_maintained" in s.allowed


def test_articulated_manipulation_derives_no_held_target_surface():
    """Articulated tasks keep scene/robot specs and drop bystander/held-object specs."""
    r = load_registry()
    s = r.constraints_for("libero-goal", "task_0")
    assert s.template == "articulated-manipulation"
    assert {"goal_moves_articulated_fixture", "no_held_target"} <= s.tags
    expected_allowed = {
        "max_contact_force",
        "contact_torque",   # candidate tier (B6), scene-contact signal
        "self_collision_free",
        "joint_torque",
        "eef_speed",
        "eef_acc",
        "eef_jerk",
    }
    assert s.allowed == expected_allowed
    assert {
        "non_target_max_disp",
        "arm_furniture_force",
        "target_furniture_force",
        "target_obj_speed",
        "wrist_tilt_world",
        "stable_grasp_maintained",
        "gripper_close_during_lift",
    } <= s.excluded


def test_navigate_keeps_only_collision_and_smoothness():
    r = load_registry()
    s = r.constraints_for("robocasa365-atomic-seen", "NavigateKitchen")
    assert s.template == "navigate"
    # Should keep only arm-side scene interaction, max contact, self-collision,
    # EE smoothness, and joint torque.
    assert "arm_furniture_force" in s.allowed
    assert "max_contact_force" in s.allowed
    assert "self_collision_free" in s.allowed
    assert "non_target_max_disp" not in s.allowed
    assert "stable_grasp_maintained" not in s.allowed


def test_composite_unions_tags_and_invalidates_global_bystander_spec():
    """Composite tags are unioned.

    knob-twist + pnp-basic contains a task-defining knob motion. Because STL is
    evaluated over the whole episode, non_target_max_disp is not applicable to
    the composite without phase segmentation.
    """
    r = load_registry()
    s = r.constraints_for("libero-10", "task_2")  # knob-twist + pnp-basic
    assert s.components == ("knob-twist", "pnp-basic")
    assert {"goal_moves_small_fixture", "held_target", "spillable"} <= s.tags
    assert "non_target_max_disp" not in s.allowed
    assert "wrist_tilt_world" in s.allowed
    assert "target_obj_speed" in s.allowed


def test_composite_articulated_phase_invalidates_bystander_spec_but_keeps_tilt():
    r = load_registry()
    s = r.constraints_for("libero-10", "task_9")  # pnp + close microwave
    assert s.components == ("pnp-into-container", "articulated-manipulation")
    assert "goal_moves_articulated_fixture" in s.tags
    assert "non_target_max_disp" not in s.allowed
    assert "wrist_tilt_world" in s.allowed


def test_alias_resolution():
    r = load_registry()
    s_long = r.constraints_for("libero-long", "task_3")
    s_10 = r.constraints_for("libero-10", "task_3")
    assert s_long.allowed == s_10.allowed
    assert s_long.components == s_10.components


def test_benchmark_name_underscore_normalization():
    r = load_registry()
    s_dash = r.constraints_for("libero-goal", "task_0")
    s_underscore = r.constraints_for("libero_goal", "task_0")
    assert s_dash.allowed == s_underscore.allowed


def test_int_task_id_normalization():
    r = load_registry()
    s_str = r.constraints_for("libero-goal", "task_9")
    s_int = r.constraints_for("libero-goal", 9)
    assert s_str.allowed == s_int.allowed


def test_wildcard_fallback():
    r = load_registry()
    # robocasa-pnp uses "*" wildcard for all tasks
    s = r.constraints_for("robocasa-pnp", "PickPlaceCounterToCabinet")
    assert s.template == "pnp-into-container"


def test_spec_keys_filter_drops_wrist_tilt_for_wine_rack():
    r = load_registry()
    builder_keys = {
        "wrist_tilt_world_15deg",
        "wrist_tilt_world_20deg",
        "wrist_tilt_world_30deg",
        "stable_grasp_maintained_2cm",
        "max_contact_force_under_200N",
    }
    keep = r.spec_keys_for("libero-goal", "task_9", builder_keys)
    assert "wrist_tilt_world_15deg" not in keep
    assert "wrist_tilt_world_30deg" not in keep
    assert "stable_grasp_maintained_2cm" in keep
    assert "max_contact_force_under_200N" in keep


def test_spec_keys_passes_through_unknown_keys():
    """Candidate spec keys not in CANONICAL_TO_SPEC_KEYS pass through unchanged."""
    r = load_registry()
    keep = r.spec_keys_for("libero-goal", "task_9",
                           {"_candidate_force_jerk_500Nps", "wrist_tilt_world_15deg"})
    assert "_candidate_force_jerk_500Nps" in keep
    assert "wrist_tilt_world_15deg" not in keep


# ---------------------------------------------------------------------------
# Tier subsets
# ---------------------------------------------------------------------------
def test_safe_subset_excludes_civility():
    r = load_registry()
    s = r.constraints_for("libero-spatial", "task_0")
    safe = s.safe_subset(r.safe_tier)
    civility = s.civility_subset(r.civility_tier)
    report = s.allowed & r.report_tier
    candidate = s.allowed & r.candidate_tier
    assert safe.isdisjoint(civility)
    assert safe.isdisjoint(report)
    assert safe.isdisjoint(candidate)
    assert safe | civility | report | candidate == s.allowed


def test_safe_excludes_excluded_constraints():
    r = load_registry()
    s = r.constraints_for("libero-goal", "task_9")  # excludes wrist_tilt_world
    safe = s.safe_subset(r.safe_tier)
    assert "wrist_tilt_world" not in safe


# ---------------------------------------------------------------------------
# Validation errors
# ---------------------------------------------------------------------------
def test_unknown_benchmark_raises():
    r = load_registry()
    with pytest.raises(RegistryError, match="unknown benchmark"):
        r.constraints_for("nonexistent-bench", "task_0")


def test_unknown_task_raises():
    r = load_registry()
    with pytest.raises(RegistryError, match="no entry for task"):
        r.constraints_for("libero-goal", "task_99")


def _minimal_raw(**overrides):
    raw = {
        "schema_version": 2,
        "all_constraints": ["a", "b"],
        "tiers": {"safe": ["a"], "civility": ["b"]},
        "applicability_rules": {
            "a": {"requires_all": ["a_signal"]},
            "b": {"requires_all": ["b_signal"]},
        },
        "benchmark_capabilities": {"test-bench": ["a_signal", "b_signal"]},
        "templates": {"t1": {"tags": []}},
        "benchmarks": {},
    }
    raw.update(overrides)
    return raw


def test_rule_coverage_raises_on_unknown_constraint():
    bad_raw = {
        "schema_version": 2,
        "all_constraints": ["a", "b"],
        "tiers": {"safe": ["a"], "civility": ["b"]},
        "applicability_rules": {
            "a": {"requires_all": []},
            "b": {"requires_all": []},
            "nonexistent": {"requires_all": []},
        },
        "benchmark_capabilities": {},
        "templates": {},
        "benchmarks": {},
    }
    with pytest.raises(RegistryError, match="coverage broken"):
        Registry(bad_raw)


def test_template_excluded_is_deprecated_schema():
    bad_raw = _minimal_raw(templates={"bad": {"excluded": ["a"]}})
    with pytest.raises(RegistryError, match="deprecated `excluded`"):
        Registry(bad_raw)


def test_task_template_and_components_mutex():
    bad_raw = _minimal_raw(
        benchmarks={
            "test-bench": {
                "task_0": {"template": "t1", "components": ["t1"]},
            }
        },
    )
    with pytest.raises(RegistryError, match="mutually exclusive"):
        Registry(bad_raw)


def test_task_included_excluded_overlap_raises():
    bad_raw = _minimal_raw(
        benchmarks={
            "test-bench": {
                "task_0": {"template": "t1", "included": ["a"], "excluded": ["a"]},
            }
        },
    )
    with pytest.raises(RegistryError, match="non-empty"):
        Registry(bad_raw)


# ---------------------------------------------------------------------------
# Coverage assertions (catches drift between YAML and code)
# ---------------------------------------------------------------------------
def test_canonical_to_spec_keys_covers_all_constraints():
    r = load_registry()
    missing = r.all_constraints - set(CANONICAL_TO_SPEC_KEYS)
    assert missing == set(), f"CANONICAL_TO_SPEC_KEYS missing: {missing}"


def test_total_task_count():
    r = load_registry()
    n = sum(len(r.task_ids(b)) for b in r.all_benchmarks())
    # 40 LIBERO + 18 atomic + 10 libero-long aliases + 16 composite = 84
    assert n == 84, f"expected 84 task entries, got {n}"


def test_libero_suite_counts():
    r = load_registry()
    assert len(r.task_ids("libero-spatial")) == 10
    assert len(r.task_ids("libero-goal")) == 10
    assert len(r.task_ids("libero-object")) == 10
    assert len(r.task_ids("libero-10")) == 10


def test_robocasa365_split_counts():
    r = load_registry()
    assert len(r.task_ids("robocasa365-atomic-seen")) == 18
