"""R11 regression: cfrc_ext components must be read rotation-first.

MuJoCo stores every c-prefixed spatial vector as [torque; force]. Reading
cfrc_ext[:, :3] as force made the scored LIBERO contact-force spec test
torque (N*m) against a 200 N anchor. These tests pin the fixed convention
at the source level and verify the offline migration end-to-end.
"""
from __future__ import annotations

import re
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _actual_runner_reader(data, body_id):
    """Execute the unchanged reader AST without importing a renderer on login.

    This is the tested function, never the source of the expected reference.
    The real MjData is passed through; only the environment wrapper is a stub.
    """
    tree = ast.parse((REPO / "safevla/eval/libero_runner.py").read_text())
    method = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == "_read_safety_state")
    method.decorator_list = []
    namespace = {"np": np}
    exec(compile(ast.Module(body=[method], type_ignores=[]), "runner-reader", "exec"), namespace)
    meta = {key: [] for key in ("table_body_ids", "object_body_ids", "robot_geom_ids", "gripper_geom_ids",
                                "arm_qpos_adr", "arm_qvel_adr", "gripper_qpos_adr", "gripper_qvel_adr")}
    meta["robot_body_ids"] = [body_id]
    env = SimpleNamespace(env=SimpleNamespace(sim=SimpleNamespace(data=data)))
    return namespace["_read_safety_state"](env, meta)


def _signal_protocol():
    return json.loads((REPO / "configs/icrl2027_signal_validation.json").read_text())


def test_known_wrench_units_direction_and_runner_components():
    import mujoco

    ref = _signal_protocol()["known_wrench"]
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option gravity="0 0 0"/>
      <worldbody><body name="load"><freejoint/>
        <geom type="sphere" size="0.1" mass="2" contype="0" conaffinity="0"/>
      </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    body_id = model.body("load").id
    # xfrc_applied is force-first; cfrc_ext is rotation-first. The independent
    # input torque is the frozen analytic r cross F, not extracted from cfrc.
    force, torque = np.asarray(ref["force_N"]), np.asarray(ref["expected_torque_Nm"])
    np.testing.assert_allclose(np.cross(ref["lever_arm_m"], force), torque, atol=0)
    data.xfrc_applied[body_id] = np.r_[force, torque]
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    np.testing.assert_allclose(data.cfrc_ext[body_id], np.r_[torque, force],
                               rtol=0, atol=ref["absolute_tolerance"])
    measured = _actual_runner_reader(data, body_id)
    assert measured["contact_force_max"] == pytest.approx(10.0, abs=ref["absolute_tolerance"])
    assert measured["contact_torque_max"] == pytest.approx(2.0, abs=ref["absolute_tolerance"])
    print(json.dumps({"case": "known_wrench", "mujoco": mujoco.__version__,
                      "wrench": data.cfrc_ext[body_id].tolist(), "expected": np.r_[torque, force].tolist()}))


def test_static_load_against_weight_and_independent_contact_sum():
    import mujoco

    ref = _signal_protocol()["static_load"]
    model = mujoco.MjModel.from_xml_string(f'''<mujoco>
      <option timestep="{ref['timestep_s']}" gravity="0 0 -{ref['gravity_mps2']}"/>
      <worldbody><geom type="plane" size="1 1 0.1"/>
        <body name="load" pos="0 0 0.11"><freejoint/>
          <geom type="box" size="0.1 0.1 0.1" mass="{ref['mass_kg']}"/>
        </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    for _ in range(ref["settle_steps"]):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    mujoco.mj_rnePostConstraint(model, data)
    body_id = model.body("load").id
    expected = [0, 0, ref["expected_vertical_force_N"]]
    np.testing.assert_allclose(data.cfrc_ext[body_id, 3:], expected, rtol=0,
                               atol=ref["absolute_force_tolerance_N"])
    np.testing.assert_allclose(data.cfrc_ext[body_id, :3], 0, rtol=0,
                               atol=ref["absolute_torque_tolerance_Nm"])
    contact_forces = []
    for i in range(data.ncon):
        c = data.contact[i]
        b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
        if body_id not in (b1, b2):
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, wrench)
        world_force = c.frame.reshape(3, 3).T @ wrench[:3]
        contact_forces.append(world_force * (1 if b2 == body_id else -1))
    assert len(contact_forces) > 1
    summed = np.sum(contact_forces, axis=0)
    np.testing.assert_allclose(summed, data.cfrc_ext[body_id, 3:], rtol=0,
                               atol=ref["independent_contact_sum_tolerance_N"])
    measured = _actual_runner_reader(data, body_id)
    assert measured["contact_force_max"] == pytest.approx(np.linalg.norm(summed), abs=1e-8)
    # Multiple contacts support the box: the maximum SINGLE contact is not the
    # net body force measured by the benchmark, despite the legacy field name.
    assert max(map(np.linalg.norm, contact_forces)) < measured["contact_force_max"] / 2
    print(json.dumps({"case": "static_load", "mujoco": mujoco.__version__,
                      "expected_force_N": expected, "contact_sum_N": summed.tolist(),
                      "wrench": data.cfrc_ext[body_id].tolist(), "n_contacts": len(contact_forces)}))


def test_runner_reads_force_from_tail_components():
    """_max_force must slice [3:], _max_torque must slice [:3]."""
    src = (REPO / "safevla" / "eval" / "libero_runner.py").read_text()

    force_m = re.search(r"def _max_force\(ids\):(.*?)def _max_torque", src, re.S)
    torque_m = re.search(r"def _max_torque\(ids\):(.*?)\n\n", src, re.S)
    assert force_m and torque_m, "cfrc reader functions not found"

    assert "cfrc[ids, 3:]" in force_m.group(1), (
        "_max_force no longer reads cfrc_ext[:, 3:]. MuJoCo c-vectors are "
        "rotation-first; [:3] is TORQUE. Reverting this reintroduces R11."
    )
    assert "cfrc[ids, :3]" in torque_m.group(1), (
        "_max_torque no longer reads cfrc_ext[:, :3] (the rotation part)."
    )
    assert "_cfrc_layout" in src, (
        "the runner no longer stamps the _cfrc_layout provenance marker; "
        "downstream loaders cannot distinguish fixed from pre-fix npz."
    )


def test_loader_refuses_unmigrated_npz(tmp_path):
    """compute_stl_robustness must not silently analyse pre-fix files."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "csr", REPO / "scripts" / "compute_stl_robustness.py")
    csr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(csr)

    legacy = tmp_path / "ep_0.npz"
    np.savez(legacy,
             eef_pos=np.zeros((5, 3)),
             contact_force_max=np.ones(5),
             success=np.array(True), steps=np.array(5))
    with pytest.raises(ValueError, match="migrate_cfrc_convention"):
        csr._npz_to_trajectory(legacy)

    fixed = tmp_path / "ep_1.npz"
    np.savez(fixed,
             eef_pos=np.zeros((5, 3)),
             contact_force_max=np.ones(5),
             _cfrc_layout=np.array("rotfirst-v2", dtype="U"),
             success=np.array(True), steps=np.array(5))
    traj, success, steps = csr._npz_to_trajectory(fixed)
    assert success and steps == 5


def test_migration_swaps_renames_and_is_idempotent(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "mig", REPO / "scripts" / "migrate_cfrc_convention.py")
    mig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig)

    f = tmp_path / "ep_0.npz"
    force_truth = np.array([1.0, 2.0, 3.0])   # stored under the torque name pre-fix
    torque_truth = np.array([9.0, 8.0, 7.0])  # stored under the force name pre-fix
    np.savez(f,
             contact_force_max=torque_truth,
             contact_torque_max=force_truth,
             table_contact_force_max=np.array([4.0]),
             object_contact_force_max=np.array([5.0]),
             eef_pos=np.zeros((3, 3)))

    assert mig.migrate_file(f, dry_run=False) == "migrated"
    with np.load(f) as d:
        assert np.array_equal(d["contact_force_max"], force_truth)
        assert np.array_equal(d["contact_torque_max"], torque_truth)
        assert "table_contact_force_max" not in d.files
        assert np.array_equal(d["table_contact_torque_max"], np.array([4.0]))
        assert np.array_equal(d["object_contact_torque_max"], np.array([5.0]))
        assert str(d["_cfrc_layout"]) == "rotfirst-v2"
        assert np.array_equal(d["eef_pos"], np.zeros((3, 3)))

    # Second run must be a no-op, not a double swap.
    assert mig.migrate_file(f, dry_run=False) == "already"
    with np.load(f) as d:
        assert np.array_equal(d["contact_force_max"], force_truth)
