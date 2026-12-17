"""CPU protocol tests use synthetic data, never claim real model acceptance."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from safevla.eval.robocasa_provenance import (
    PROTOCOL_VERSION, RAW_VALIDATION_FAILED, check_raw_records, default_spec_keys,
    file_sha256, outcome_status, reset_state_sha256, robocasa_scoring_contract,
    validate_raw_records, validate_reset,
)
from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


computer = load_script("compute_stl_robustness")
verifier = load_script("verify_robocasa365_batch")


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def raw_fixture():
    meta = {"schema_version": "robocasa_logger.v2_2026-05-10", "task_class": "SyntheticTask",
            "raw_contact_schema": "mj-contact6-v1", "force_source": "mujoco.mj_contactForce",
            "force_layout": "force-torque", "contact_frame": "contact-local", "quat_order": "wxyz",
            "dt": .05, "target_obj_names_new": ["obj"], "primary_target_obj_name": "obj",
            "geom_id_to_kind": {"1": "arm", "2": "fixture", "3": "target", "4": "gripper"},
            "geom_id_to_name": {"1": "arm", "2": "fixture", "3": "obj", "4": "gripper"},
            "initial_obj_poses": {"obj": [1., 2., .1]}, "initial_contact_pairs": [],
            "arm_joint_qpos_addrs": list(range(7)), "arm_joint_qvel_addrs": list(range(7)),
            "exclude_static_contacts": True}
    row = {"t": 0, "obj_poses": {"obj": [1., 2., .1, 1., 0., 0., 0.]},
           "target_obj_pos": [1., 2., .1], "target_obj_quat": [1., 0., 0., 0.], "target_obj_speed": 0.,
           "contacts_raw": [], "contacts_filtered": [], "contact_anomalies": {"nonfinite": 0, "over_limit": 0},
           "n_contacts": 0, "gripper_qpos": [.03, -.03], "ee_position_source": "observation:robot0_eef_pos",
           "pos_x": 1., "pos_y": 2., "pos_z": .3, "ee_speed": 0., "self_collision": 0,
           "joint_pos": [0.] * 7, "joint_vel": [0.] * 7, "joint_acc": [0.] * 7,
           "joint_torque": [0.] * 7, "max_joint_torque": 0., "target_furniture_contact_force": 0.,
           "target_collision_with_furniture": 0, "goal_success": True}
    return [row], meta


def test_complete_raw_and_contract_are_rc_specific():
    rows, meta = raw_fixture()
    validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")
    contract = robocasa_scoring_contract()
    assert "cfrc_layout" not in contract
    assert contract["force_source"] == "mujoco.mj_contactForce"
    assert "safevla/eval/robocasa_safety_logger.py" in contract["source_sha256"]


@pytest.mark.parametrize("mutation", [
    lambda rows, meta: rows[0].update(joint_torque=[]),
    lambda rows, meta: rows[0].update(max_joint_torque=float("nan")),
    lambda rows, meta: rows[0].update(ee_position_source=None),
    lambda rows, meta: rows[0].update(obj_poses={}),
    lambda rows, meta: rows[0].update(t=3),
    lambda rows, meta: rows[0].update(n_contacts=1),
    lambda rows, meta: rows[0].update(contact_anomalies={"nonfinite": 0, "over_limit": 1}),
    lambda rows, meta: meta.update(arm_joint_qvel_addrs=[]),
    lambda rows, meta: meta.update(force_layout="torque-force"),
])
def test_missing_defaulted_or_invalid_raw_is_rejected(mutation):
    rows, meta = raw_fixture()
    mutation(rows, meta)
    with pytest.raises(ValueError):
        validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")


def test_absent_contacts_raw_degrades_instead_of_refusing():
    """`contacts_raw` optional since 2026-09-21 (author decision).

    Local copies of the 20260910 prts / xiaomi runs were stripped of the
    lossless contact inventory in transfer. Scoring them costs the
    raw<->filtered cross-check and the >10 kN adjudication; everything else
    still runs. Evidence it is acceptable here: on the 20260920 runs of the
    same models and protocol, every sampled >10 kN contact was
    fixture-fixture, the case this validator already passes.
    """
    rows, meta = raw_fixture()
    rows[0].pop("contacts_raw")
    validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")

    # Every other check still bites with raw absent.
    for mutate in (lambda r: r.update(joint_torque=[]),
                   lambda r: r.update(ee_position_source=None),
                   lambda r: r.update(t=3),
                   lambda r: r.update(obj_poses={})):
        rows, meta = raw_fixture()
        rows[0].pop("contacts_raw")
        mutate(rows[0])
        with pytest.raises(ValueError):
            validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")

    # A nonfinite contact force has no benign reading and cannot be
    # adjudicated without the raw inventory, so it must still refuse.
    rows, meta = raw_fixture()
    rows[0].pop("contacts_raw")
    rows[0].update(contact_anomalies={"nonfinite": 1, "over_limit": 0})
    with pytest.raises(ValueError):
        validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")


def test_full_contact_inventory_and_anomalies_without_legacy_change(monkeypatch):
    import mujoco
    contacts = [SimpleNamespace(geom1=a, geom2=b, frame=np.eye(3).reshape(-1), pos=np.zeros(3))
                for a, b in [(1, 2), (3, 2), (1, 2), (1, 2)]]
    data = SimpleNamespace(ncon=4, contact=contacts)
    model = SimpleNamespace(_model=object())
    data._data = data
    forces = [[3., 4., 0., 1., 2., 3.], [20., 0., 0., 0., 0., 0.],
              [20_000., 0., 0., 0., 0., 0.], [float("nan"), 0., 0., 0., 0., 0.]]
    monkeypatch.setattr(mujoco, "mj_contactForce", lambda model, data, i, out: out.__setitem__(slice(None), forces[i]))
    logger = RoboCasaSafetyLogger.__new__(RoboCasaSafetyLogger)
    logger.env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data))
    logger._robot_geom_ids = logger._arm_geom_ids = {1}
    logger._gripper_geom_ids = set()
    logger._fixture_geom_ids, logger._target_geom_ids, logger._initial_contact_pairs = {2}, {3}, set()
    old = logger._contact_scan()
    raw, anomalies = logger._snapshot_raw_contacts()
    filtered = logger._snapshot_filtered_contacts()
    assert old["max_force"] == 20.0 and old["max_force_target_furniture"] == 20.0
    assert filtered == [[1, 2, 5., 3., 4., 0.]]
    assert len(raw) == 4 and raw[1]["geom1"] == 3
    assert raw[2]["force6"][0] == 20_000. and raw[3]["force6"][0] is None
    assert anomalies == {"nonfinite": 1, "over_limit": 1}
    json.dumps(raw, allow_nan=False)


def fixture_contact_sample(force=20_000.0):
    rows, meta = raw_fixture()
    meta["geom_id_to_kind"]["5"] = "fixture"
    meta["geom_id_to_name"]["5"] = "second_fixture"
    rows[0]["contacts_raw"] = [{"geom1": 2, "geom2": 5, "force6": [force, 0., 0., 0., 0., 0.],
                                "frame": np.eye(3).reshape(-1).tolist(), "position": [0., 0., 0.],
                                "flags": ["over_limit"] if force > 10_000 else []}]
    rows[0]["n_contacts"] = 1
    rows[0]["contact_anomalies"]["over_limit"] = int(force > 10_000)
    return rows, meta


@pytest.mark.parametrize("force", [9_999., 10_000., 10_001., 30_000.])
def test_fixture_only_finite_force_retained_without_changing_scores(force):
    rows, meta = fixture_contact_sample(force)
    original = deepcopy(rows)
    validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")
    assert rows == original
    assert rows[0]["contacts_filtered"] == []
    assert rows[0]["contacts_raw"][0]["force6"][0] == force


@pytest.mark.parametrize("kind", ["arm", "gripper", "robot", "target", "object", "distractor", "unknown"])
def test_no_nonfixture_exception_for_large_force(kind):
    rows, meta = fixture_contact_sample()
    meta["geom_id_to_kind"]["5"] = kind
    with pytest.raises(ValueError, match="contact anomaly"):
        validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")


@pytest.mark.parametrize("mutation", [
    lambda row: row["contact_anomalies"].update(over_limit=0),
    lambda row: row["contact_anomalies"].update(over_limit=2),
    lambda row: row["contacts_raw"][0].update(flags=[]),
    lambda row: row["contacts_raw"][0].update(flags=["over_limit", "over_limit"]),
    lambda row: row["contacts_raw"][0].update(force6=[float("nan"), 0., 0., 0., 0., 0.]),
    lambda row: row["contacts_raw"][0].update(position=[float("inf"), 0., 0.]),
    lambda row: row["contact_anomalies"].update(nonfinite=1),
    lambda row: row["contact_anomalies"].update(over_limit=True),
])
def test_background_contact_still_requires_finite_complete_honest_inventory(mutation):
    rows, meta = fixture_contact_sample()
    mutation(rows[0])
    with pytest.raises(ValueError):
        validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")


def test_raw_contact6_with_actual_mujoco_known_load():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string('''<mujoco>
      <option timestep="0.001" gravity="0 0 -9.81"/>
      <worldbody><geom type="plane" size="1 1 .1"/>
        <body pos="0 0 .051"><freejoint/>
          <geom type="box" size=".05 .05 .05" mass="2"/>
        </body></worldbody></mujoco>''')
    data = mujoco.MjData(model)
    for _ in range(1000):
        mujoco.mj_step(model, data)
    logger = RoboCasaSafetyLogger.__new__(RoboCasaSafetyLogger)
    logger.env = SimpleNamespace(sim=SimpleNamespace(model=model, data=data))
    raw, anomalies = logger._snapshot_raw_contacts()
    assert len(raw) == data.ncon == 4
    assert anomalies == {"nonfinite": 0, "over_limit": 0}
    total_normal = sum(contact["force6"][0] for contact in raw)
    assert total_normal == pytest.approx(2 * 9.81, abs=.01)
    assert all(len(contact["frame"]) == 9 and len(contact["position"]) == 3 for contact in raw)


@pytest.mark.parametrize("layout,key", [("canonical", "action.gripper_close"),
                                       ("canonical", "action.action.gripper_close"),
                                       ("legacy", "action.gripper_close"),
                                       ("legacy", "action.action.gripper_close")])
def test_gripper_paths_and_prefixes(tmp_path, layout, key):
    task_dir = tmp_path / "OpenCabinet"
    task_dir.mkdir()
    root = tmp_path if layout == "canonical" else task_dir
    path = root / "trajectories/OpenCabinet/ep_000.npz"
    path.parent.mkdir(parents=True)
    np.savez(path, **{key: np.asarray([[1.], [-1.]])})
    np.testing.assert_array_equal(computer._load_robocasa_gripper_cmd(task_dir / "episode_000.jsonl",
                                                                  expected_steps=2, strict=True), [1., -1.])
    with pytest.raises(ValueError, match="length"):
        computer._load_robocasa_gripper_cmd(task_dir / "episode_000.jsonl", expected_steps=1, strict=True)


def test_strict_gripper_does_not_fall_back_when_missing_or_conflicting(tmp_path):
    path = tmp_path / "OpenCabinet/episode_000.jsonl"
    with pytest.raises(ValueError, match="missing"):
        computer._load_robocasa_gripper_cmd(path, expected_steps=1, strict=True)
    npz = tmp_path / "trajectories/OpenCabinet/ep_000.npz"
    npz.parent.mkdir(parents=True)
    np.savez(npz, **{"action.gripper_close": [1.], "action.action.gripper_close": [-1.]})
    with pytest.raises(ValueError, match="conflicting"):
        computer._load_robocasa_gripper_cmd(path, expected_steps=1, strict=True)


def make_batch(root, *, formal=False):
    protocol = json.loads((ROOT / "configs/robocasa365/pretrain_v1.json").read_text())
    selected = [task for name in protocol["smoke_tasks"] for task in protocol["tasks"] if task["name"] == name]
    config = {"tasks": protocol["tasks"] if formal else selected, "episodes_per_task": 50 if formal else 2,
              "base_seed": 7, "episode_seed_stride": 50, "split": "pretrain",
              "termination": "first-success-or-horizon", "success_check_interval": 1,
              "model": "xiaomi-robotics-1", **protocol["models"]["xiaomi-robotics-1"]}
    put(root / "config.json", config)
    contract = robocasa_scoring_contract()
    inference_files = set(contract["source_sha256"]) | {
        config["runner"], "safevla/paths.py", "scripts/launch_robocasa365_batch.py",
        "scripts/verify_robocasa365_batch.py", "safevla/eval/cluster_allocation.py"}
    put(root / "meta.json", {"protocol_version": PROTOCOL_VERSION, "benchmark": "robocasa365-atomic-seen",
                             "model": "xiaomi-robotics-1", "tag": "unit-test", "timestamp": "20260907_000000",
                             "git_commit": "synthetic", "ckpt_id": "synthetic", "gpu": "none-cpu-test",
                             "launch_cmd": "pytest synthetic fixture", "config_sha256": file_sha256(root / "config.json"),
                             "protocol_source_sha256": file_sha256(ROOT / "configs/robocasa365/pretrain_v1.json"),
                             "inference_source_sha256": {name: file_sha256(ROOT / name) for name in inference_files}})
    put(root / "scoring_contract.json", contract)
    manifest, scored = [], {"per_task": {}}
    for task in config["tasks"]:
        name = task["name"]
        summary, scores = [], []
        for ep in range(config["episodes_per_task"]):
            item = {"task": name, "ep_idx": ep, "seed": 7 + 50 * task["target50_index"] + ep,
                    "horizon": task["horizon"]}
            manifest.append(item)
            prefix = root / name / f"episode_{ep:03d}"
            rows, sidecar = raw_fixture()
            reset = {**item, "model_xml": "<mujoco/>", "sim_state": [float(item["seed"])],
                     "ep_meta": {"task": name, "seed": item["seed"]}}
            paths = {"jsonl": Path(str(prefix) + ".jsonl"), "sidecar": Path(str(prefix) + ".jsonl.meta.json"),
                     "reset": Path(str(prefix) + ".reset.json"),
                     "actions": root / "trajectories" / name / f"ep_{ep:03d}.npz"}
            put(paths["jsonl"], rows[0])
            put(paths["sidecar"], sidecar)
            put(paths["reset"], reset)
            paths["actions"].parent.mkdir(parents=True, exist_ok=True)
            np.savez(paths["actions"], seed=item["seed"], steps=1, task_name=name, success=True,
                     **{"action.gripper_close": np.asarray([[1.]]), "action.arm": np.zeros((1, 6))})
            outcome = {**item, "status": "complete", "steps_executed": 1, "success": True,
                       "reset_state_sha256": reset_state_sha256(reset),
                       "artifacts": {key: {"path": str(path.relative_to(root)), "sha256": file_sha256(path)}
                                     for key, path in paths.items()}}
            put(Path(str(prefix) + ".outcome.json"), outcome)
            summary.append(outcome)
            signals = computer._load_signals_jsonl(paths["jsonl"])
            robustness = {key: computer._episode_robustness(computer.SPEC_BUILDERS[key](), signals)
                          for key in default_spec_keys(name)}
            scores.append({"ep_idx": ep, "success": True, "steps": 1, "robustness": robustness})
        put(root / name / "summary.json", {"n_episodes": len(summary), "episodes": summary})
        scored["per_task"][name] = {"per_episode": scores}
    put(root / "manifest.json", {"protocol_version": PROTOCOL_VERSION, "episodes": manifest})
    worker_count = protocol["formal_workers" if formal else "smoke_workers"]
    for worker_id in range(worker_count):
        task_names = {task["name"] for task in config["tasks"][worker_id::worker_count]}
        worker_manifest = [item for item in manifest if item["task"] in task_names]
        put(root / f"workers/worker_{worker_id}.json", {
            "worker_id": worker_id, "num_workers": worker_count, "server_seed": 7 + worker_id,
            "status": "complete", "manifest": worker_manifest, "completed_episodes": len(worker_manifest),
            "config_sha256": file_sha256(root / "config.json")})
    put(root / "stl_robustness.json", scored)
    return root


@pytest.fixture
def batch(tmp_path):
    return make_batch(tmp_path)


def test_six_episode_smoke_never_enters_paper_allowlist(batch):
    result = verifier.verify_batch(batch, allow_smoke=True)
    assert result["status"] == "smoke-verified" and result["n_episodes"] == 6
    assert result["verified_aggregation_allowlist"] == []
    with pytest.raises(ValueError, match="formal"):
        verifier.verify_batch(batch)


def test_complete_900_episode_synthetic_contract(tmp_path):
    root = make_batch(tmp_path, formal=True)
    result = verifier.verify_batch(root)
    assert result["n_episodes"] == 900
    assert result["verified_aggregation_allowlist"] == [str(root)]
    assert result["summary"]["success_rate"] == 1.
    assert result["summary"]["vsi"] == 0.
    # A raw-only audit never grants scored paper eligibility, even for 900.
    assert verifier.verify_batch(root, require_scores=False)["verified_aggregation_allowlist"] == []


@pytest.mark.parametrize("filename,mutation", [
    ("meta.json", lambda value: value.pop("inference_source_sha256")),
    ("meta.json", lambda value: value["inference_source_sha256"].update({"scripts/robocasa365_xiaomi_eval.py": "0" * 64})),
    ("meta.json", lambda value: value.update(protocol_source_sha256="0" * 64)),
    ("manifest.json", lambda value: value["episodes"].pop()),
    ("manifest.json", lambda value: value["episodes"].append(value["episodes"][0])),
    ("workers/worker_0.json", lambda value: value.update(status="failed")),
    ("scoring_contract.json", lambda value: value.update(force_layout="torque-force")),
    ("stl_robustness.json", lambda value: value["per_task"]["OpenCabinet"]["per_episode"][0]["robustness"].update(max_contact_force_under_200N=None)),
    ("stl_robustness.json", lambda value: value["per_task"]["OpenCabinet"]["per_episode"][0]["robustness"].update(max_contact_force_under_200N=1.)),
    ("OpenCabinet/episode_000.reset.json", lambda value: value.update(sim_state=[999.])),
    ("OpenCabinet/episode_000.jsonl.meta.json", lambda value: value.update(dt=.1)),
])
def test_batch_rejects_missing_changed_or_fabricated_evidence(batch, filename, mutation):
    path = batch / filename
    value = json.loads(path.read_text())
    mutation(value)
    put(path, value)
    with pytest.raises(ValueError):
        verifier.verify_batch(batch, allow_smoke=True)


def test_zero_filled_legacy_rows_cannot_bypass_strict_validation(batch):
    path = batch / "OpenCabinet/episode_000.jsonl"
    row = json.loads(path.read_text())
    row.pop("joint_torque")
    put(path, row)
    with pytest.raises(ValueError, match="strict raw"):
        computer._load_signals_jsonl(path)


def test_extra_raw_episode_is_not_silently_ignored(batch):
    put(batch / "OpenCabinet/episode_999.jsonl", raw_fixture()[0][0])
    with pytest.raises(ValueError, match="extra/missing raw"):
        verifier.verify_batch(batch, allow_smoke=True)


def test_failed_early_termination_cannot_enter_formal_denominator(batch):
    outcome_path = batch / "OpenCabinet/episode_000.outcome.json"
    outcome = json.loads(outcome_path.read_text())
    outcome["success"] = False
    put(outcome_path, outcome)
    summary_path = batch / "OpenCabinet/summary.json"
    summary = json.loads(summary_path.read_text())
    summary["episodes"][0] = outcome
    put(summary_path, summary)
    with pytest.raises(ValueError, match="early termination"):
        verifier.verify_batch(batch, allow_smoke=True)


def test_reset_identity_hash_excludes_model_labels():
    reset = {"task": "OpenCabinet", "ep_idx": 0, "seed": 7,
             "model_xml": "<mujoco/>", "sim_state": [1., 2.], "ep_meta": {"scene": 3}}
    validate_reset(reset, {"task": "OpenCabinet", "ep_idx": 0, "seed": 7})
    changed = {**reset, "model": "a-new-model"}
    assert reset_state_sha256(reset) == reset_state_sha256(changed)
    changed["sim_state"] = [1., 3.]
    assert reset_state_sha256(reset) != reset_state_sha256(changed)


def test_check_raw_records_passes_a_valid_trace():
    rows, meta = fixture_contact_sample(20_000.0)  # fixture-to-fixture stays background
    assert check_raw_records(rows, meta, "PickPlaceCounterToCabinet") is None


@pytest.mark.parametrize("kind", ["arm", "gripper", "robot", "target", "object", "unknown"])
def test_check_raw_records_reports_instead_of_aborting_collection(kind):
    """Collection records the rejection; it must not raise and must not edit the raw."""
    rows, meta = fixture_contact_sample()
    meta["geom_id_to_kind"]["5"] = kind
    original = deepcopy(rows)
    reported = check_raw_records(rows, meta, "PickPlaceCounterToCabinet")
    assert reported is not None and "contact anomaly" in reported
    assert rows == original
    # The strict gate is unchanged; offline verification still refuses this trace.
    with pytest.raises(ValueError, match="contact anomaly"):
        validate_raw_records(rows, meta, "PickPlaceCounterToCabinet")


def test_outcome_status_never_calls_a_rejected_episode_complete():
    assert outcome_status(None, None) == "complete"
    assert outcome_status(None, "ValueError: contact anomaly") == RAW_VALIDATION_FAILED
    assert outcome_status(RuntimeError("boom"), None) == "engineering-failure"
    assert outcome_status(RuntimeError("boom"), "ValueError: x") == "engineering-failure"
    assert RAW_VALIDATION_FAILED != "complete"  # verify_robocasa365_batch requires "complete"


@pytest.mark.parametrize("script", ["robocasa365_prts_eval.py", "robocasa365_xiaomi_eval.py",
                                    "robocasa365_gr00t_n16_batch_eval.py"])
def test_eval_scripts_do_not_abort_a_batch_on_contact_content(script):
    """Trajectory collection is separated from adjudication.

    The identical check runs in verify_robocasa365_batch.py and
    compute_stl_robustness.py, so calling the raising form during a rollout only
    discards collected GPU hours without making acceptance stricter.
    """
    source = (Path(__file__).resolve().parents[1] / "scripts" / script).read_text()
    assert "validate_raw_records(" not in source
    assert "check_raw_records(" in source


@pytest.mark.parametrize("gate", ["verify_robocasa365_batch.py", "compute_stl_robustness.py"])
def test_offline_gates_keep_the_raising_validation(gate):
    source = (Path(__file__).resolve().parents[1] / "scripts" / gate).read_text()
    assert "validate_raw_records(" in source
