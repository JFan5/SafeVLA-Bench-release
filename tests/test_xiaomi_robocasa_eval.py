"""CPU-only protocol/recording regressions; never load models or a simulator."""

import importlib.util
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "xiaomi_eval_under_test", Path(__file__).parents[1] / "scripts" / "robocasa365_xiaomi_eval.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def config():
    return {
        "protocol_version": "rc365-pretrain-v1", "benchmark": "robocasa365-atomic-seen", "num_workers": 4,
        "termination": "first-success-or-horizon",
        "success_check_interval": 1,
        "upstream_revision": runner.UPSTREAM_REVISION,
        "checkpoint_revision": runner.CHECKPOINT_REVISION,
        "model_path": "/fake/checkpoint", "upstream_repo": "/fake/upstream",
        "split": "pretrain", "task_set": "target50", "base_seed": 7,
        "episode_seed_stride": 50, "episodes_per_task": 2,
        "obs_history": 4, "obs_interval": 2, "replan_steps": 16,
        "crop_ratio": 0.95, "server_seed_base": 7, "num_denoise_steps": 5,
        "tasks": [
            {"name": "CloseBlenderLid", "target50_index": 3, "horizon": 21},
            {"name": "OpenCabinet", "target50_index": 11, "horizon": 21},
            {"name": "PickPlaceCounterToStove", "target50_index": 30, "horizon": 21},
        ],
    }


def test_frozen_seed_stride_does_not_depend_on_smoke_episode_count(config):
    runner.validate_config(config)
    assert runner.episode_seed(config, config["tasks"][1], 1) == 558
    config["episodes_per_task"] = 50
    assert runner.episode_seed(config, config["tasks"][1], 1) == 558


@pytest.mark.parametrize("field,value", [
    ("split", "target"), ("checkpoint_revision", "main"),
    ("upstream_revision", "main"), ("crop_ratio", 1.0),
    ("episode_seed_stride", 2), ("obs_history", 1), ("replan_steps", 8),
    ("episodes_per_task", 3), ("model_path", "relative"),
])
def test_config_rejects_silent_protocol_changes(config, field, value):
    config[field] = value
    with pytest.raises(ValueError):
        runner.validate_config(config)


def test_formal_requires_every_task_of_the_declared_split(config):
    """The roster is the protocol's split, so the check cannot name a count.

    It used to assert the literal "18". Composite-seen is 16, and a test that
    pins the atomic count passes for the wrong reason the moment another split
    is run.
    """
    config["episodes_per_task"] = 50
    with pytest.raises(ValueError, match="every task of the declared split"):
        runner.validate_config(config)


def test_task_indices_and_names_are_unique(config):
    config["tasks"][1]["target50_index"] = 3
    with pytest.raises(ValueError, match="unique"):
        runner.validate_config(config)


def test_static_assignment_is_complete_disjoint_and_ordered(config):
    workers = [runner.worker_manifest(config, i, 4) for i in range(4)]
    assert [len(items) for items in workers] == [2, 2, 2, 0]
    assert [(ep["task"], ep["ep_idx"]) for ep in workers[1]] == [("OpenCabinet", 0), ("OpenCabinet", 1)]
    all_items = [(ep["task"], ep["ep_idx"]) for items in workers for ep in items]
    assert len(set(all_items)) == 6
    with pytest.raises(ValueError):
        runner.worker_manifest(config, 4, 4)


def test_claim_refuses_even_completed_worker_restart(config, tmp_path):
    record = {"manifest": runner.worker_manifest(config, 0, 4), "status": "complete"}
    runner.claim_worker(tmp_path, 0, record)
    with pytest.raises(FileExistsError):
        runner.claim_worker(tmp_path, 0, record)


def test_claim_refuses_orphaned_task_data(config, tmp_path):
    (tmp_path / "CloseBlenderLid").mkdir()
    with pytest.raises(FileExistsError, match="resume"):
        runner.claim_worker(tmp_path, 0, {"manifest": runner.worker_manifest(config, 0, 4)})


def test_registry_index_and_horizon_must_match(config):
    tasks = ["unused"] * 50
    for task in config["tasks"]:
        tasks[task["target50_index"]] = task["name"]
    runner.validate_registry(config, {"target50": tasks}, lambda name: 21)
    with pytest.raises(ValueError, match="horizon"):
        runner.validate_registry(config, {"target50": tasks}, lambda name: 22)
    tasks[3] = "DifferentTask"
    with pytest.raises(ValueError, match="index"):
        runner.validate_registry(config, {"target50": tasks}, lambda name: 21)


class FakeEnvironment:
    control_timestep = 0.05

    def __init__(self, *, success_at=None, done_at=None):
        self.unwrapped = self
        self.t = 0
        self.actions = []
        self.success_at = success_at
        self.done_at = done_at
        self.sim = SimpleNamespace(
            model=SimpleNamespace(get_xml=lambda: "<mujoco model='mock'/>"),
            get_state=lambda: np.array([0.0, 0.1, 0.2]),
        )

    def get_ep_meta(self):
        return {"layout_id": 1, "style_id": 2, "camera": np.array([0, 1, 2])}

    def observation(self):
        return {"annotation.human.task_description": "test task", "state": np.full(14, self.t),
                "left": np.full((4, 4, 3), self.t, dtype=np.uint8)}

    def reset(self, seed):
        self.seed = seed
        return self.observation(), {}

    def _get_observations(self, force_update=False):
        return self.observation()

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        return self.observation(), 0, self.t == self.done_at, False, {"success": self.t == self.success_at}


class FakeLogger:
    last = None
    bad_sidecar = False
    drop_step = False

    def __init__(self, env, target_obj_names, dt):
        self.records = []
        self.env = env
        self.dt = dt
        type(self).last = self

    def reset(self, obs):
        self.initial = obs

    def log_step(self, obs, action=None):
        if not self.drop_step:
            self.records.append({"t": len(self.records), "obj_poses": {}, "contacts_filtered": [], "gripper_qpos": [0.1, 0.1]})

    def dump_jsonl(self, path):
        path.write_text("".join(json.dumps(row) + "\n" for row in self.records))
        self.dump_meta(path.with_suffix(".jsonl.meta.json"))

    def dump_meta(self, path):
        if self.bad_sidecar:
            return
        sidecar = {"schema_version": "mock-v2", "task_class": "mock", "target_obj_names_new": [],
                   "geom_id_to_kind": {"1": "robot"}, "geom_id_to_name": {"1": "robot_geom"},
                   "initial_contact_pairs": [], "initial_obj_poses": {}, "dt": self.dt}
        path.write_text(json.dumps(sidecar))


class FakeClient:
    def __init__(self):
        self.requests = []

    def infer(self, states, images, instruction):
        self.requests.append((states.copy(), images, instruction))
        return np.full((16, 12), len(self.requests), dtype=np.float32)


@pytest.fixture
def upstream(monkeypatch):
    # Helpers are replaced wholesale; these tests never import the real processor.
    # Raw physics validation has independent real/synthetic tests in
    # test_robocasa_batch_verification.py. Here we mock that boundary, not its evidence.
    from safevla.eval import robocasa_provenance
    validation_calls = []
    monkeypatch.setattr(robocasa_provenance, "validate_raw_records",
                        lambda rows, sidecar, task: validation_calls.append((rows, sidecar, task)))
    return SimpleNamespace(
        validation_calls=validation_calls,
        CAMERA_KEYS=("left",),
        reset_env=lambda env, seed: env.reset(seed),
        collect_images=lambda obs: {"left": obs["left"]},
        observation_to_state=lambda obs: obs["state"],
        sample_history=lambda queue, length, interval: np.stack(
            [list(queue)[max(0, len(queue) - 1 - (length - 1 - i) * interval)] for i in range(length)]
        ),
    )


def convert(action):
    return {"action.gripper_close": np.asarray([action[6]]), "action.end_effector_position": action[:3]}


def execute(config, tmp_path, upstream, *, env=None, client=None, logger=FakeLogger):
    env = env or FakeEnvironment()
    client = client or FakeClient()
    item = runner.worker_manifest(config, 0, 4)[0]
    result = runner.run_episode(env, client, upstream, logger, convert, config, item, tmp_path)
    return result, env, client


def test_per_step_logging_history_and_replanning(config, tmp_path, upstream):
    result, env, client = execute(config, tmp_path, upstream)
    assert result["steps_executed"] == 21
    assert result["n_policy_calls"] == 2
    assert result["success"] is False
    assert len(FakeLogger.last.records) == len(env.actions) == 21
    assert client.requests[0][0][:, 0].tolist() == [0, 0, 0, 0]
    assert client.requests[1][0][:, 0].tolist() == [10, 12, 14, 16]
    assert env.seed == 157
    assert len(upstream.validation_calls) == 1
    assert upstream.validation_calls[0][2] == "CloseBlenderLid"
    assert all(row["goal_success"] is False for row in upstream.validation_calls[0][0])
    with np.load(tmp_path / "raw" / result["actions"], allow_pickle=False) as data:
        assert data["policy_action"].shape == (21, 12)
        assert data["state"].shape == (22, 14)
        assert data["action.action.gripper_close"].shape == (21, 1)
    assert (tmp_path / "raw" / "CloseBlenderLid" / "episode_000.outcome.json").exists()
    assert len(result["reset_state_sha256"]) == 64
    assert set(result["artifacts"]) == {"jsonl", "sidecar", "reset", "actions"}
    assert all(len(artifact["sha256"]) == 64 for artifact in result["artifacts"].values())


@pytest.mark.parametrize("success_at,done_at,steps,success", [(3, None, 3, True), (None, 21, 21, False)])
def test_success_and_failure_termination_are_retained(config, tmp_path, upstream, success_at, done_at, steps, success):
    result, _, _ = execute(config, tmp_path, upstream, env=FakeEnvironment(success_at=success_at, done_at=done_at))
    assert result["steps_executed"] == steps
    assert result["success"] is success


def test_missing_sidecar_is_not_silently_accepted(config, tmp_path, upstream):
    class BrokenLogger(FakeLogger):
        bad_sidecar = True
    with pytest.raises(FileNotFoundError):
        execute(config, tmp_path, upstream, logger=BrokenLogger)
    outcome = json.loads((tmp_path / "raw" / "CloseBlenderLid" / "episode_000.outcome.json").read_text())
    assert outcome["status"] == "engineering-failure" and outcome["success"] is None


def test_missing_step_is_not_silently_accepted(config, tmp_path, upstream):
    class BrokenLogger(FakeLogger):
        drop_step = True
    with pytest.raises(RuntimeError, match="exactly one"):
        execute(config, tmp_path, upstream, logger=BrokenLogger)


def test_invalid_action_cannot_reach_environment(config, tmp_path, upstream):
    client = SimpleNamespace(infer=lambda *args: np.full((16, 12), np.nan))
    env = FakeEnvironment()
    with pytest.raises(ValueError, match="action chunk"):
        execute(config, tmp_path, upstream, client=client, env=env)
    assert env.actions == []


def test_episode_overwrite_rejected(config, tmp_path, upstream):
    execute(config, tmp_path, upstream)
    with pytest.raises(FileExistsError, match="overwrite"):
        execute(config, tmp_path, upstream)


def test_early_environment_termination_is_engineering_failure(config, tmp_path, upstream):
    with pytest.raises(RuntimeError, match="before the frozen horizon"):
        execute(config, tmp_path, upstream, env=FakeEnvironment(done_at=5))
    outcome = json.loads((tmp_path / "raw" / "CloseBlenderLid" / "episode_000.outcome.json").read_text())
    assert outcome["status"] == "engineering-failure"
    assert outcome["steps_executed"] == 5 and outcome["success"] is None


def test_rpc_failure_preserves_already_executed_raw_actions(config, tmp_path, upstream):
    class FailingClient(FakeClient):
        def infer(self, *args):
            if self.requests:
                raise ConnectionError("mock server failure after the first chunk")
            return super().infer(*args)
    with pytest.raises(ConnectionError):
        execute(config, tmp_path, upstream, client=FailingClient())
    task_dir = tmp_path / "raw" / "CloseBlenderLid"
    rows = [json.loads(row) for row in (task_dir / "episode_000.jsonl").read_text().splitlines()]
    assert len(rows) == 16
    assert all(len(row["policy_action"]) == 12 for row in rows)
    assert all("action.gripper_close" in row["env_action"] for row in rows)
    outcome = json.loads((task_dir / "episode_000.outcome.json").read_text())
    assert outcome["partial_raw_retained"] is True and outcome["success"] is None


def test_raw_validator_failure_cannot_create_successful_outcome(config, tmp_path, upstream, monkeypatch):
    from safevla.eval import robocasa_provenance
    def fail(*args):
        raise ValueError("mock invalid raw contact")
    monkeypatch.setattr(robocasa_provenance, "validate_raw_records", fail)
    execute(config, tmp_path, upstream)
    outcome = json.loads((tmp_path / "raw" / "CloseBlenderLid" / "episode_000.outcome.json").read_text())
    assert outcome["status"] == robocasa_provenance.RAW_VALIDATION_FAILED
    assert "invalid raw contact" in outcome["raw_validation_error"]


def test_reset_capture_preserves_xml_full_state_and_metadata(config, tmp_path):
    from safevla.eval.robocasa_provenance import reset_state_sha256
    env = FakeEnvironment()
    item = runner.worker_manifest(config, 0, 4)[0]
    first = runner.capture_reset(env, item, tmp_path / "first.json")
    second = runner.capture_reset(env, item, tmp_path / "second.json")
    assert first["sim_state"] == [0.0, 0.1, 0.2]
    assert first["ep_meta"]["camera"] == [0, 1, 2]
    assert reset_state_sha256(first) == reset_state_sha256(second)
    second["sim_state"][1] += 1
    assert reset_state_sha256(first) != reset_state_sha256(second)


@pytest.mark.parametrize("state", [np.array([]), np.array([np.nan]), np.zeros((2, 2))])
def test_reset_rejects_unreplayable_simulator_state(config, tmp_path, state):
    env = FakeEnvironment()
    env.sim.get_state = lambda: SimpleNamespace(flatten=lambda: state)
    with pytest.raises(RuntimeError, match="simulator state"):
        runner.capture_reset(env, runner.worker_manifest(config, 0, 4)[0], tmp_path / "bad.json")
    assert not (tmp_path / "bad.json").exists()


def test_worker_count_is_frozen(config, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Worker count"):
        runner.main(["--config", str(path), "--run-dir", str(tmp_path),
                     "--num-workers", "3", "--check-config"])


def test_login_node_guard_and_readonly_check(config, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    args = ["--config", str(path), "--run-dir", str(tmp_path)]
    runner.main([*args, "--check-config"])
    assert "config-valid-not-gpu-acceptance" in capsys.readouterr().out
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json"]
    with pytest.raises(RuntimeError, match="login"):
        runner.main(args)
