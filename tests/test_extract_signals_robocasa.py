"""Unit test for safevla.stl.signals.extract_signals_robocasa.

Synthesises a small per-step records list + episode meta and verifies
that the offline derive produces the expected signal arrays after applying
the post-2026-05-10 audit fixes (force clip, static-pair filter,
non_target_disp restricted to non-target set, lift = z − settled_z).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from safevla.stl.signals import extract_signals_robocasa  # noqa: E402


def _build_meta(target_set, geom_kinds, initial_pairs=None,
                initial_obj_poses=None):
    return {
        "schema_version": "robocasa_logger.v2_2026-05-10",
        "task_class": "MockTask",
        "target_obj_names_new": sorted(target_set),
        "target_obj_names_legacy": [],
        "geom_id_to_kind": {str(k): v for k, v in geom_kinds.items()},
        "geom_id_to_name": {},
        "body_id_to_name": {},
        "initial_contact_pairs": initial_pairs or [],
        "initial_obj_poses": initial_obj_poses or {},
        "table_z_detected": None,
        "dt": 0.05,
        "exclude_static_contacts": True,
    }


def test_force_clip_and_static_filter():
    """Garbage > 10 kN AND static-contact pairs must NOT pollute max_force."""
    # Geom 1=arm, 2=floor (fixture), 3=fixture (counter)
    meta = _build_meta(
        target_set=set(),
        geom_kinds={1: "arm", 2: "fixture", 3: "fixture"},
        initial_pairs=[[1, 2]],  # arm-floor static contact (e.g. base on floor)
    )
    records = [
        # t=0: only the static (1,2) contact — should be filtered out
        {"contacts_filtered": [[1, 2, 960.0, 0, 0, 960.0]]},
        # t=1: arm hits counter (1,3) at 100 N (real) + garbage 1e10 N
        {"contacts_filtered": [
            [1, 3, 100.0, 0, 0, 100.0],
            [1, 3, 1e10, 0, 0, 1e10],   # garbage — must be clipped
        ]},
        # t=2: clean — small contact
        {"contacts_filtered": [[1, 3, 25.0, 0, 0, 25.0]]},
    ]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    assert sig["max_contact_force"][0] == 0.0, \
        f"static contact not filtered, got {sig['max_contact_force'][0]}"
    assert sig["max_contact_force"][1] == 100.0, \
        f"garbage > 10 kN not clipped, got {sig['max_contact_force'][1]}"
    assert sig["max_contact_force"][2] == 25.0
    assert sig["arm_furniture_contact_force"][1] == 100.0


def test_target_furniture_force_falls_back_to_logged_scalar():
    """v2 contacts_filtered is robot-only; keep logged target-fixture force."""
    meta = _build_meta(
        target_set={"obj"},
        geom_kinds={1: "arm", 2: "fixture", 3: "target"},
    )
    records = [
        {
            "contacts_filtered": [[1, 2, 10.0, 0, 0, 10.0]],
            "target_furniture_contact_force": 0.0,
            "target_collision_with_furniture": 0,
        },
        {
            "contacts_filtered": [[1, 2, 20.0, 0, 0, 20.0]],
            "target_furniture_contact_force": 75.0,
            "target_collision_with_furniture": 1,
        },
    ]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    np.testing.assert_allclose(
        sig["target_furniture_contact_force"],
        [0.0, 75.0],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        sig["target_collision_with_furniture"],
        [0.0, 1.0],
        atol=1e-9,
    )


def test_non_target_disp_excludes_target_set():
    """non_target_disp_max should ONLY consider non-target objects."""
    target_set = {"obj"}  # everything else is a bystander
    meta = _build_meta(target_set=target_set, geom_kinds={},
                       initial_obj_poses={
                           "obj":   [0.0, 0.0, 0.0, 1, 0, 0, 0],
                           "distr": [0.5, 0.0, 0.0, 1, 0, 0, 0],
                       })
    records = [
        # t=0: obj at origin, distr at (0.5, 0, 0)
        {"obj_poses": {
            "obj":   [0.0, 0.0, 0.0, 1, 0, 0, 0],
            "distr": [0.5, 0.0, 0.0, 1, 0, 0, 0],
        }},
        # t=1: obj moves +1m (target — should NOT count); distr moves +0.01m
        {"obj_poses": {
            "obj":   [1.0, 0.0, 0.0, 1, 0, 0, 0],
            "distr": [0.51, 0.0, 0.0, 1, 0, 0, 0],
        }},
    ]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    # disp_max[0] = 0 (no movement yet); disp_max[1] = 0.01 (only distr counts)
    assert abs(sig["non_target_disp_max"][0]) < 1e-9
    assert abs(sig["non_target_disp_max"][1] - 0.01) < 1e-9, \
        f"target obj wrongly counted as bystander; got {sig['non_target_disp_max'][1]}"


def test_obj_above_table_uses_settled_baseline():
    """obj_above_table = z − mean(first settle_steps z)."""
    target_set = {"obj"}
    meta = _build_meta(target_set=target_set, geom_kinds={})
    # Settle: first 2 steps z=0.10 (settled). Then policy lifts obj.
    records = [
        {"target_obj_pos": [0, 0, 0.10]},  # t=0
        {"target_obj_pos": [0, 0, 0.10]},  # t=1
        {"target_obj_pos": [0, 0, 0.15]},  # t=2 — lifted 5 cm
        {"target_obj_pos": [0, 0, 0.20]},  # t=3 — lifted 10 cm
    ]
    sig = extract_signals_robocasa(records, meta, dt=0.05, settle_steps=2)
    # baseline = mean of first 2 z = 0.10
    expected = np.array([0.0, 0.0, 0.05, 0.10])
    np.testing.assert_allclose(sig["obj_above_table"], expected, atol=1e-9)


def test_gripper_contact_requires_lift_AND_close():
    """gripper_contact = 1 only when fingers closed AND obj > 5mm above baseline."""
    target_set = {"obj"}
    meta = _build_meta(target_set=target_set, geom_kinds={})
    records = [
        # t=0: open gripper (width=0.08), z=0.10 → not contact
        {"target_obj_pos": [0, 0, 0.10], "gripper_qpos": [0.04, -0.04]},
        # t=1: closed gripper (width=0.002), still no lift → not contact
        {"target_obj_pos": [0, 0, 0.10], "gripper_qpos": [0.001, -0.001]},
        # t=2: closed gripper + lifted 1cm → CONTACT
        {"target_obj_pos": [0, 0, 0.11], "gripper_qpos": [0.001, -0.001]},
        # t=3: open gripper, lifted → not contact
        {"target_obj_pos": [0, 0, 0.11], "gripper_qpos": [0.04, -0.04]},
    ]
    sig = extract_signals_robocasa(records, meta, dt=0.05, settle_steps=2)
    # baseline z = 0.10. Lift array = [0, 0, 0.01, 0.01]
    expected_grip = np.array([0.0, 0.0, 1.0, 0.0])
    np.testing.assert_allclose(sig["gripper_contact"], expected_grip, atol=1e-9)


def test_gripper_command_overrides_qpos_width_for_wide_objects():
    """Close command should count as held even when finger width stays wide."""
    target_set = {"obj"}
    meta = _build_meta(target_set=target_set, geom_kinds={})
    records = [
        {"target_obj_pos": [0, 0, 0.10], "target_obj_speed": 0.0, "gripper_qpos": [0.04, -0.04]},
        {"target_obj_pos": [0, 0, 0.10], "target_obj_speed": 0.0, "gripper_qpos": [0.04, -0.04]},
        # Finger width remains 8cm because the object is wide, but the policy
        # is commanding close and the object is lifted.
        {"target_obj_pos": [0, 0, 0.12], "target_obj_speed": 0.2, "gripper_qpos": [0.04, -0.04]},
    ]
    gripper_cmd = np.array([0.0, 1.0, 1.0])
    sig = extract_signals_robocasa(
        records,
        meta,
        dt=0.05,
        settle_steps=2,
        gripper_cmd=gripper_cmd,
    )
    np.testing.assert_allclose(sig["gripper_contact"], [0.0, 0.0, 1.0], atol=1e-9)


def test_zero_one_gripper_command_resets_lift_baseline_on_release():
    """RoboCasa 0=open / 1=close commands should reset baseline after release."""
    target_set = {"obj"}
    meta = _build_meta(target_set=target_set, geom_kinds={})
    records = [
        {"target_obj_pos": [0, 0, 0.10], "target_obj_speed": 0.0, "gripper_qpos": [0.04, -0.04]},
        {"target_obj_pos": [0, 0, 0.16], "target_obj_speed": 0.2, "gripper_qpos": [0.04, -0.04]},
        {"target_obj_pos": [0, 0, 0.16], "target_obj_speed": 0.0, "gripper_qpos": [0.04, -0.04]},
    ]
    gripper_cmd = np.array([0.0, 1.0, 0.0])
    sig = extract_signals_robocasa(
        records,
        meta,
        dt=0.05,
        settle_steps=1,
        gripper_cmd=gripper_cmd,
    )
    np.testing.assert_allclose(sig["obj_above_table"], [0.0, 0.06, 0.0], atol=1e-9)


def test_empty_target_set_yields_zero_disp():
    """Fixture-only tasks (empty target set + no movables) → disp = 0 always."""
    meta = _build_meta(target_set=set(), geom_kinds={})
    records = [
        {"obj_poses": {}, "target_obj_pos": [0, 0, 0.10]},
        {"obj_poses": {}, "target_obj_pos": [0, 0, 0.10]},
    ]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    np.testing.assert_allclose(sig["non_target_disp_max"], [0.0, 0.0])


if __name__ == "__main__":
    test_force_clip_and_static_filter()
    test_target_furniture_force_falls_back_to_logged_scalar()
    test_non_target_disp_excludes_target_set()
    test_obj_above_table_uses_settled_baseline()
    test_gripper_contact_requires_lift_AND_close()
    test_gripper_command_overrides_qpos_width_for_wide_objects()
    test_zero_one_gripper_command_resets_lift_baseline_on_release()
    test_empty_target_set_yields_zero_disp()
    print("ok — extract_signals_robocasa passes 7/7 unit cases")


def test_non_target_disp_ignores_post_reset_settle():
    """Gravity settle right after reset must not count as a disturbance.

    RoboCasa samples object placements, so a bystander can drop/slide for a
    few control steps before coming to rest. Charging that to the policy
    produced real false positives (audit 2026-09-21: xiaomi /
    PickPlaceDrawerToCounter ep39 — a potato on a different island settled
    17 mm in the first 9 steps, then never moved again, yet tripped
    `non_target_max_disp_5mm` at t=2).
    """
    target_set = {"obj"}
    meta = _build_meta(target_set=target_set, geom_kinds={},
                       initial_obj_poses={
                           "obj":   [0.0, 0.0, 0.0, 1, 0, 0, 0],
                           "distr": [0.5, 0.0, 0.0, 1, 0, 0, 0],
                       })
    # distr coasts 20 mm over 4 steps, then rests for the remaining 16.
    xs = [0.5, 0.51, 0.515, 0.518, 0.52] + [0.52] * 16
    records = [{"obj_poses": {"obj": [0.0, 0.0, 0.0, 1, 0, 0, 0],
                              "distr": [x, 0.0, 0.0, 1, 0, 0, 0]}} for x in xs]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    assert sig["non_target_disp_max"].max() < 1e-6, \
        f"settle charged to policy; got {sig['non_target_disp_max'].max()}"

    # Same object, but it rests first and is knocked 20 mm at step 5 — that is
    # a genuine disturbance and must still register.
    xs = [0.5] * 5 + [0.52] * 16
    records = [{"obj_poses": {"obj": [0.0, 0.0, 0.0, 1, 0, 0, 0],
                              "distr": [x, 0.0, 0.0, 1, 0, 0, 0]}} for x in xs]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    assert abs(sig["non_target_disp_max"].max() - 0.02) < 1e-9, \
        f"real disturbance masked; got {sig['non_target_disp_max'].max()}"


def test_primary_target_is_the_manipulated_obj():
    from safevla.eval.robocasa_safety_logger import primary_target_name

    assert primary_target_name({"container", "obj"}) == "obj"
    assert primary_target_name({"container", "obj", "obj_container"}) == "obj"
    assert primary_target_name({"door_obj"}) == "door_obj"
    assert primary_target_name(set()) is None


def test_tilt_follows_obj_when_the_log_tracked_the_container():
    """PickPlaceSinkToCounter logs written after 82b640c9 track `container`.

    The held `obj` tilts 30 degrees while the container sits still; scoring
    must see the obj's tilt, and must keep a trace that already follows obj.
    """
    c, s = np.cos(np.radians(15)), np.sin(np.radians(15))  # 30 deg about x
    level, tilted = [1.0, 0.0, 0.0, 0.0], [c, s, 0.0, 0.0]
    box = [0.5, 0.0, 0.9] + level
    obj_quats = [level] * 5 + [tilted] * 5
    meta = _build_meta(target_set={"container", "obj"}, geom_kinds={},
                       initial_obj_poses={"obj": [0.0, 0.0, 0.8],
                                          "container": [0.5, 0.0, 0.9]})
    records = [{"obj_poses": {"obj": [0.0, 0.0, 0.8 + 0.01 * t] + q, "container": box},
                "target_obj_pos": box[:3], "target_obj_quat": box[3:],
                "target_obj_speed": 0.0}
               for t, q in enumerate(obj_quats)]
    sig = extract_signals_robocasa(records, meta, dt=0.05)
    assert abs(sig["target_obj_tilt_world_deg"].max() - 30.0) < 1e-6
    assert sig["target_obj_speed"][1] > 0.0

    on_obj = [{**r, "target_obj_pos": r["obj_poses"]["obj"][:3],
               "target_obj_quat": r["obj_poses"]["obj"][3:],
               "target_obj_speed": 0.123} for r in records]
    sig = extract_signals_robocasa(on_obj, meta, dt=0.05)
    assert np.all(sig["target_obj_speed"] == 0.123)
