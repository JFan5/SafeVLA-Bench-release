"""CPU-only PRTS wire/termination/provenance tests; no model or simulator."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "prts_eval_under_test", Path(__file__).parents[1] / "scripts/robocasa365_prts_eval.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def config():
    return {"protocol_version": runner.PROTOCOL_VERSION, "benchmark": "robocasa365-atomic-seen", "num_workers": 4,
            "upstream_revision": runner.UPSTREAM_REVISION,
            "checkpoint_revision": runner.CHECKPOINT_REVISION,
            "fast_tokenizer_revision": runner.FAST_TOKENIZER_REVISION,
            "upstream_repo": "/fake/upstream", "model_path": "/fake/checkpoint",
            "split": "pretrain", "task_set": "target50", "base_seed": 7,
            "episode_seed_stride": 50, "episodes_per_task": 2, "server_seed_base": 7,
            "state_mode": "MIN_MAX", "action_mode": "MEAN_STD", "state_relative_action": False,
            "replan_steps": 32, "num_denoise_steps": 5, "success_check_interval": 1,
            "termination": "first-success-or-horizon", "official_termination": "full-horizon-success-check-32",
            "tasks": [{"name": "CloseBlenderLid", "target50_index": 3, "horizon": 65},
                      {"name": "OpenCabinet", "target50_index": 11, "horizon": 65},
                      {"name": "PickPlaceCounterToStove", "target50_index": 30, "horizon": 65}]}


def test_seed_stride_and_whole_task_assignment(config):
    runner.validate_config(config)
    assert runner.episode_seed(config, config["tasks"][1], 1) == 558
    workers = [runner.worker_manifest(config, worker, 4) for worker in range(4)]
    assert [len(items) for items in workers] == [2, 2, 2, 0]
    assert len({(ep["task"], ep["ep_idx"]) for items in workers for ep in items}) == 6
    config["episodes_per_task"] = 50
    assert runner.episode_seed(config, config["tasks"][1], 1) == 558


@pytest.mark.parametrize("field,value", [
    ("split", "target"), ("upstream_revision", "main"), ("checkpoint_revision", "main"),
    ("state_mode", "QUANTILE"), ("action_mode", "MIN_MAX"), ("replan_steps", 16),
    ("state_relative_action", True), ("state_relative_action", 0), ("num_denoise_steps", 10),
    ("episode_seed_stride", 2), ("base_seed", 0), ("episodes_per_task", 3),
    ("success_check_interval", 32), ("termination", "full-horizon"), ("model_path", "relative"),
    ("protocol_version", "legacy"), ("success_check_interval", True), ("num_workers", 0),
])
def test_silent_protocol_changes_rejected(config, field, value):
    config[field] = value
    with pytest.raises(ValueError):
        runner.validate_config(config)


def test_formal_roster_and_unique_indices(config):
    config["episodes_per_task"] = 50
    with pytest.raises(ValueError, match="every task of the declared split"):
        runner.validate_config(config)
    config["episodes_per_task"] = 2
    config["tasks"][1]["target50_index"] = 3
    with pytest.raises(ValueError, match="unique"):
        runner.validate_config(config)


def test_registry_check(config):
    registry = ["unused"] * 50
    for task in config["tasks"]:
        registry[task["target50_index"]] = task["name"]
    runner.validate_registry(config, {"target50": registry}, lambda name: 65)
    with pytest.raises(ValueError, match="horizon"):
        runner.validate_registry(config, {"target50": registry}, lambda name: 64)
    registry[3] = "Other"
    with pytest.raises(ValueError, match="index"):
        runner.validate_registry(config, {"target50": registry}, lambda name: 65)


def test_refuse_restart_and_orphaned_data(config, tmp_path):
    record = {"manifest": runner.worker_manifest(config, 0, 4), "status": "complete"}
    runner.claim_worker(tmp_path, 0, record)
    with pytest.raises(FileExistsError):
        runner.claim_worker(tmp_path, 0, record)
    (tmp_path / "OpenCabinet").mkdir()
    with pytest.raises(FileExistsError, match="RNG"):
        runner.claim_worker(tmp_path, 1, {"manifest": runner.worker_manifest(config, 1, 4)})


def observation(t=0):
    obs = {"annotation.human.task_description": "Move the object."}
    for index, key in enumerate(runner.CAMERA_KEYS):
        image = np.full((256, 256, 3), index, dtype=np.uint8)
        image[0, :, :] = 255
        obs[f"video.{key}"] = image
    start = t
    for key, width in runner.STATE_KEYS:
        obs[key] = np.arange(start, start + width, dtype=np.float32)
        start += width
    return obs


def test_observation_preserves_order_pixels_and_instruction():
    obs = observation()
    native = runner.build_native_observation(obs)
    assert list(native) == [f"observation/{key}" for key in runner.CAMERA_KEYS] + ["observation/state", "prompt"]
    np.testing.assert_array_equal(native["observation/state"], np.arange(16))
    for key in runner.CAMERA_KEYS:
        np.testing.assert_array_equal(native[f"observation/{key}"], obs[f"video.{key}"])
    assert native["prompt"] == "Move the object."


@pytest.mark.parametrize("bad", ["image_shape", "image_dtype", "state", "instruction"])
def test_invalid_observation_fails_closed(bad):
    obs = observation()
    if bad == "image_shape":
        obs[f"video.{runner.CAMERA_KEYS[0]}"] = np.zeros((128, 128, 3), dtype=np.uint8)
    if bad == "image_dtype":
        obs[f"video.{runner.CAMERA_KEYS[0]}"] = np.zeros((256, 256, 3), dtype=np.float32)
    if bad == "state":
        obs[runner.STATE_KEYS[0][0]][0] = np.nan
    if bad == "instruction":
        obs["annotation.human.task_description"] = ""
    with pytest.raises(ValueError):
        runner.build_native_observation(obs)


@pytest.mark.parametrize("mode,grip,expected_mode,expected_grip", [
    (-0.3, 0.2, -1, 1), (0, -0.01, 1, -1), (-4, 4, -1, 1)])
def test_native_action_layout_and_binary_commands(mode, grip, expected_mode, expected_grip):
    action = np.arange(12, dtype=np.float32)
    action[4], action[11] = mode, grip
    named, actual = runner.native_to_environment(action)
    assert actual[4] == expected_mode and actual[11] == expected_grip
    assert named["action.control_mode"][0] == (expected_mode + 1) / 2
    assert named["action.gripper_close"][0] == (expected_grip + 1) / 2
    np.testing.assert_array_equal(named["action.base_motion"], action[:4])
    np.testing.assert_array_equal(named["action.end_effector_position"], action[5:8])
    np.testing.assert_array_equal(named["action.end_effector_rotation"], action[8:11])
    assert action[4] == mode and action[11] == grip  # never mutate policy output


class FakeEnvironment:
    control_timestep = 0.05

    def __init__(self, success_at=None, done_at=None):
        self.unwrapped = self
        self.success_at, self.done_at = success_at, done_at
        self.t, self.actions = 0, []
        self.sim = SimpleNamespace(model=SimpleNamespace(get_xml=lambda: "<mujoco/>"),
                                   get_state=lambda: np.asarray([0.0, 1.0, 2.0]))

    def reset(self, seed):
        self.seed, self.t = seed, 0
        return observation(), {}

    def get_ep_meta(self):
        return {"layout_id": 2, "style_id": 3}

    def _get_observations(self, force_update=False):
        return {"t": self.t}

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        return observation(self.t), 0, self.t == self.done_at, False, {"success": self.t == self.success_at}


class FakeLogger:
    def __init__(self, env, target_obj_names, dt):
        self.records = []
        self.dt = dt

    def reset(self, obs):
        pass

    def log_step(self, obs, action=None):
        self.records.append({"t": len(self.records), "actual_action": action.tolist()})

    def dump_jsonl(self, path):
        path.write_text("".join(json.dumps(row) + "\n" for row in self.records))
        path.with_suffix(".jsonl.meta.json").write_text(json.dumps({"dt": self.dt}))


class FakeClient:
    def __init__(self):
        self.requests = []

    def infer(self, obs):
        self.requests.append(obs)
        return np.full((32, 12), len(self.requests) / 10, dtype=np.float32)


@pytest.fixture
def raw_boundary(monkeypatch):
    # Raw physics validation has independent real-format tests; this suite
    # isolates wire/episode behavior without fabricating a full physics trace.
    from safevla.eval import robocasa_provenance
    def validate(rows, meta, task):
        assert meta["dt"] == 0.05
        assert all(type(row["goal_success"]) is bool for row in rows)
    monkeypatch.setattr(robocasa_provenance, "validate_raw_records", validate)


def execute(config, tmp_path, *, env=None, client=None, logger=FakeLogger):
    env, client = env or FakeEnvironment(), client or FakeClient()
    result = runner.run_episode(env, client, logger, config, runner.worker_manifest(config, 0, 4)[0], tmp_path)
    return result, env, client


def test_full_failure_horizon_chunking_per_step_signals_and_provenance(config, tmp_path, raw_boundary):
    from safevla.eval.robocasa_provenance import file_sha256, reset_state_sha256
    result, env, client = execute(config, tmp_path)
    assert result["steps_executed"] == 65 and result["n_policy_calls"] == 3
    assert result["success"] is False and result["horizon_reached"] is True
    assert env.seed == 157
    assert [req["observation/state"][0] for req in client.requests] == [0, 32, 64]
    rows = [json.loads(line) for line in (tmp_path / "raw" / result["jsonl"]).read_text().splitlines()]
    assert len(rows) == len(env.actions) == 65
    assert all(row["goal_success"] is False for row in rows)
    for artifact in result["artifacts"].values():
        assert file_sha256(tmp_path / "raw" / artifact["path"]) == artifact["sha256"]
    reset = json.loads((tmp_path / "raw" / result["artifacts"]["reset"]["path"]).read_text())
    assert reset["reset_state_sha256"] == reset_state_sha256(reset) == result["reset_state_sha256"]
    with np.load(tmp_path / "raw" / result["actions"], allow_pickle=False) as data:
        assert data["policy_action"].shape == (65, 12)
        assert data["state"].shape == (66, 16)
        assert data["action.gripper_close"].shape == (65, 1)
        assert set(data["environment_action"][:, 11]) == {1}


def test_first_success_is_not_delayed_to_chunk_end(config, tmp_path, raw_boundary):
    result, env, client = execute(config, tmp_path, env=FakeEnvironment(success_at=3))
    assert result["success"] and result["steps_executed"] == 3
    assert len(client.requests) == 1 and len(env.actions) == 3
    rows = [json.loads(line) for line in (tmp_path / "raw" / result["jsonl"]).read_text().splitlines()]
    assert [row["goal_success"] for row in rows] == [False, False, True]
    assert result["termination_protocol"] == "first-success-or-horizon"
    assert result["official_termination"] == "full-horizon-success-check-32"


def test_premature_environment_stop_is_engineering_failure(config, tmp_path, raw_boundary):
    with pytest.raises(RuntimeError, match="terminated"):
        execute(config, tmp_path, env=FakeEnvironment(done_at=5))
    outcome = json.loads((tmp_path / "raw" / "CloseBlenderLid/episode_000.outcome.json").read_text())
    assert outcome["status"] == "engineering-failure" and outcome["steps_executed"] == 5


def test_server_failure_retains_partial_trace(config, tmp_path, raw_boundary):
    class BrokenClient(FakeClient):
        def infer(self, obs):
            if self.requests:
                raise RuntimeError("server unavailable")
            return super().infer(obs)
    with pytest.raises(RuntimeError, match="unavailable"):
        execute(config, tmp_path, client=BrokenClient())
    outcome = json.loads((tmp_path / "raw" / "CloseBlenderLid/episode_000.outcome.json").read_text())
    assert outcome["status"] == "engineering-failure" and outcome["steps_executed"] == 32
    assert (tmp_path / "raw" / outcome["artifacts"]["reset"]["path"]).is_file()


def test_invalid_chunk_never_reaches_simulator(config, tmp_path, raw_boundary):
    env = FakeEnvironment()
    with pytest.raises(ValueError, match="chunk"):
        execute(config, tmp_path, env=env, client=SimpleNamespace(infer=lambda obs: np.full((32, 12), np.nan)))
    assert env.actions == []


def test_overwrite_is_forbidden(config, tmp_path, raw_boundary):
    execute(config, tmp_path)
    with pytest.raises(FileExistsError, match="overwrite"):
        execute(config, tmp_path)


def test_missing_sidecar_blocks_acceptance(config, tmp_path, raw_boundary):
    class BrokenLogger(FakeLogger):
        def dump_jsonl(self, path):
            path.write_text("".join(json.dumps(row) + "\n" for row in self.records))
    with pytest.raises(FileNotFoundError):
        execute(config, tmp_path, logger=BrokenLogger)
    assert not (tmp_path / "raw" / "CloseBlenderLid/episode_000.outcome.json").exists()


def test_invalid_reset_fails_before_policy(config, tmp_path, raw_boundary):
    env, client = FakeEnvironment(), FakeClient()
    env.sim.get_state = lambda: np.asarray([np.nan])
    with pytest.raises(ValueError, match="Reset"):
        execute(config, tmp_path, env=env, client=client)
    assert client.requests == []


def test_login_guard_and_readonly_config_check(config, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    args = ["--config", str(path), "--run-dir", str(tmp_path)]
    runner.main([*args, "--check-config"])
    assert "config-valid-not-gpu-acceptance" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(RuntimeError, match="login"):
        runner.main(args)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setitem(sys.modules, "robocasa365_prts_eval", runner)
    spec = importlib.util.spec_from_file_location(
        "prts_server_under_test", Path(__file__).parents[1] / "scripts/serve_prts_robocasa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def checkpoint(config, tmp_path, monkeypatch):
    root = tmp_path / "checkpoint"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "action_chunk_size": 32, "max_action_dim": 32, "num_denoise_steps": 5,
        "embodiment_tag": "full_absolute", "dtype": "bfloat16"}))
    (root / "statistics.json").write_text(json.dumps({
        "features": {"observation.state": {"shape": [16]}, "action": {"shape": [12]}},
        "action_mode": "MEAN_STD", "observation_state_mode": "MIN_MAX"}))
    fast = tmp_path / "models--physical-intelligence--fast"
    fast.mkdir()
    (fast / "processor_config.json").write_text("{}")
    metadata = fast / ".cache/huggingface/download"
    metadata.mkdir(parents=True)
    for filename in ("processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        (metadata / f"{filename}.metadata").write_text(runner.FAST_TOKENIZER_REVISION + "\n")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    config["model_path"] = str(root)
    return root


def test_server_checkpoint_contract_without_cuda(server, checkpoint, config):
    server.validate_checkpoint(config)


@pytest.mark.parametrize("field,value", [("action_chunk_size", 16), ("embodiment_tag", "libero_panda"),
                                         ("num_denoise_steps", 10), ("dtype", "float32")])
def test_server_rejects_different_checkpoint_semantics(server, checkpoint, config, field, value):
    path = checkpoint / "config.json"
    model = json.loads(path.read_text())
    model[field] = value
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="contract"):
        server.validate_checkpoint(config)


def test_server_does_not_confuse_legacy_action_mode_with_observation_mode(server, checkpoint, config):
    path = checkpoint / "statistics.json"
    stats = json.loads(path.read_text())
    stats["state_mode"] = "MEAN_STD"  # historical field describes actions.
    path.write_text(json.dumps(stats))
    server.validate_checkpoint(config)
    stats["observation_state_mode"] = "QUANTILE"
    path.write_text(json.dumps(stats))
    with pytest.raises(ValueError, match="contract"):
        server.validate_checkpoint(config)


def test_server_login_guard_precedes_torch_import(server, monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    with pytest.raises(RuntimeError, match="compute node"):
        server.main(["--config", "/absent/config.json", "--worker-id", "0", "--port", "19300"])
