"""Mock-only tests of the WorldDreamer batch worker; no model/GPU imports."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


SPEC = importlib.util.spec_from_file_location(
    "worlddreamer_under_test", Path(__file__).parents[1] / "scripts" / "robocasa365_worlddreamer_eval.py"
)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


@pytest.fixture
def config():
    return {"protocol_version": "rc365-pretrain-v1", "benchmark": "robocasa365-atomic-seen", "split": "pretrain", "task_set": "target50",
            "termination": "first-success-or-horizon", "success_check_interval": 1,
            "upstream_revision": runner.UPSTREAM_REVISION, "checkpoint_revision": runner.CHECKPOINT_REVISION,
            "model_path": "/fake/checkpoint-120000", "upstream_repo": "/fake/upstream",
            "base_seed": 7, "episode_seed_stride": 50, "server_seed_base": 7,
            "episodes_per_task": 2, "num_workers": 3, "replan_steps": 8, "embodiment_tag": "general_embodiment",
            "num_denoise_steps": 4, "video_delta_indices": [-6, -4, -2, 0],
            "geometry_strict": True, "attention_implementation": "flash_attention_2",
            "tasks": [{"name": "OpenCabinet", "target50_index": 5, "horizon": 21},
                      {"name": "PickPlaceCounterToCabinet", "target50_index": 8, "horizon": 21},
                      {"name": "TurnOnSinkFaucet", "target50_index": 17, "horizon": 21}]}


@pytest.mark.parametrize("key,value", [("embodiment_tag", "robocasa_panda_omron"),
                                     ("replan_steps", 16), ("split", "target"),
                                     ("upstream_revision", "main"), ("base_seed", 0)])
def test_reject_wrong_embedding_or_protocol(config, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        runner.validate_config(config)


def observation(t=0):
    obs = {f"video.{key}": np.full((4, 4, 3), t, dtype=np.uint8) for key in runner.VIDEO_KEYS}
    obs.update({f"state.{key}": np.arange(dim, dtype=np.float64) + t for key, dim in runner.STATE_DIMS.items()})
    obs.update({key: np.full(shape, t + 1, dtype=np.float32) for key, shape in runner.GEOMETRY_SHAPES.items()})
    obs[runner.LANGUAGE] = "open the cabinet"
    return obs


def chunk(value=1):
    return {f"action.{key}": np.full((1, 16, dim), value, dtype=np.float32)
            for key, dim in runner.ACTION_DIMS.items()}


def test_temporal_history_padding_and_stride():
    history = runner.ObservationHistory(observation())
    first = history.policy_input()
    key = "video.robot0_eye_in_hand"
    assert first[key].shape == (1, 4, 4, 4, 3)
    for t in range(1, 9):
        history.append(observation(t))
        values = history.policy_input()[key][0, :, 0, 0, 0].tolist()
        assert values == [max(0, t + d) for d in [-6, -4, -2, 0]]
    assert history.policy_input()["state.base_position"][0, 0, 0] == 8
    assert history.policy_input()["robo_rayrope_K"][0, 0, 0, 0] == 9
    assert history.policy_input()[runner.LANGUAGE] == ["open the cabinet"]


@pytest.mark.parametrize("key", list(runner.GEOMETRY_SHAPES))
def test_geometry_is_required_and_must_be_finite(key):
    obs = observation()
    del obs[key]
    with pytest.raises(ValueError, match="geometry"):
        runner.ObservationHistory(obs)
    obs = observation()
    obs[key].flat[0] = np.nan
    with pytest.raises(ValueError, match="geometry"):
        runner.ObservationHistory(obs)


def test_history_copies_simulator_buffers():
    obs = observation()
    history = runner.ObservationHistory(obs)
    obs["video.robot0_eye_in_hand"].fill(255)
    assert not history.policy_input()["video.robot0_eye_in_hand"].any()


def test_decode_preserves_values_executes_eight_of_sixteen():
    steps = runner.decode_chunk(chunk(value=0.375))
    assert len(steps) == 8
    assert steps[0]["action.gripper_close"].tolist() == [0.375]
    assert sum(value.size for value in steps[0].values()) == 12


@pytest.mark.parametrize("kind", ["missing-key", "short-chunk", "nan", "wrong-dim"])
def test_bad_action_chunks_rejected(kind):
    action = chunk()
    if kind == "missing-key":
        del action["action.gripper_close"]
    elif kind == "short-chunk":
        action["action.gripper_close"] = np.ones((1, 8, 1))
    elif kind == "nan":
        action["action.gripper_close"][0, 0, 0] = np.nan
    else:
        action["action.gripper_close"] = np.ones((1, 16, 2))
    with pytest.raises(ValueError):
        runner.decode_chunk(action)


class FakeEnvironment:
    control_timestep = 0.05

    def __init__(self, success_at=None):
        self.t, self.success_at, self.actions = 0, success_at, []
        self.unwrapped = self
        self.sim = SimpleNamespace(model=SimpleNamespace(get_xml=lambda: "<mujoco/>"),
                                   get_state=lambda: np.array([0.0, 0.1, 0.2]))

    def reset(self, seed):
        self.seed = seed
        return observation(), {}

    def get_ep_meta(self):
        return {"layout_id": 1}

    def _get_observations(self, force_update=False):
        return observation(self.t)

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        return observation(self.t), 0, False, False, {"success": self.t == self.success_at}


class FakeLogger:
    def __init__(self, *args, **kwargs):
        self.records = []

    def reset(self, obs):
        pass

    def log_step(self, obs, action=None):
        self.records.append({"t": len(self.records), "mock_measurement": True})

    def dump_meta(self, path):
        path.write_text(json.dumps({"mock_only": True}))


class FakePolicy:
    def __init__(self):
        self.calls, self.resets = [], 0

    def reset(self):
        self.resets += 1

    def get_action(self, obs):
        self.calls.append(obs)
        return chunk(len(self.calls)), {}


@pytest.fixture
def validator_boundary(monkeypatch):
    # Real provenance checks have separate tests. Assert this worker calls them.
    calls = []
    monkeypatch.setattr(runner, "check_raw_records", lambda *args: calls.append(args))
    return calls


def test_actualstep_logging_and_official_replan_length(config, tmp_path, validator_boundary):
    runner.validate_config(config)
    env, policy = FakeEnvironment(), FakePolicy()
    item = runner.worker_manifest(config, 0, 3)[0]
    result = runner.run_episode(env, policy, FakeLogger, config, item, tmp_path)
    assert result["steps_executed"] == 21 and result["success"] is False
    assert result["n_policy_calls"] == 3 and policy.resets == 1
    assert env.seed == 257
    assert [call["state.base_position"][0, 0, 0] for call in policy.calls] == [0, 8, 16]
    assert [call["video.robot0_eye_in_hand"][0, :, 0, 0, 0].tolist() for call in policy.calls] == [[0, 0, 0, 0], [2, 4, 6, 8], [10, 12, 14, 16]]
    assert len(validator_boundary) == 1 and len(validator_boundary[0][0]) == 21
    assert all(row["goal_success"] is False for row in validator_boundary[0][0])
    with np.load(tmp_path / result["artifacts"]["actions"]["path"], allow_pickle=False) as data:
        assert data["action.action.gripper_close"].shape == (21, 1)
        assert data["robo_rayrope_K"].shape == (21, 3, 3, 3)
        assert data["robo_rayrope_K"][:, 0, 0, 0].tolist() == list(range(1, 22))
    assert set(result["artifacts"]) == {"jsonl", "sidecar", "actions", "reset"}


def test_success_inside_chunk_stops_at_actual_success_step(config, tmp_path, validator_boundary):
    item = runner.worker_manifest(config, 0, 3)[0]
    result = runner.run_episode(FakeEnvironment(success_at=3), FakePolicy(), FakeLogger, config, item, tmp_path)
    assert result["success"] is True and result["steps_executed"] == 3
    assert [row["goal_success"] for row in validator_boundary[0][0]] == [False, False, True]


def test_rpc_failure_leaves_partial_raw_and_engineering_failure(config, tmp_path, validator_boundary):
    class BrokenPolicy(FakePolicy):
        def get_action(self, obs):
            if self.calls:
                raise ConnectionError("mock RPC broke")
            return super().get_action(obs)
    item = runner.worker_manifest(config, 0, 3)[0]
    with pytest.raises(ConnectionError):
        runner.run_episode(FakeEnvironment(), BrokenPolicy(), FakeLogger, config, item, tmp_path)
    task_dir = tmp_path / "OpenCabinet"
    assert len((task_dir / "episode_000.jsonl").read_text().splitlines()) == 8
    outcome = json.loads((task_dir / "episode_000.outcome.json").read_text())
    assert outcome["status"] == "engineering-failure" and outcome["success"] is None


def test_server_provenance_fixes_new_embedding_and_worker_seed(config):
    info = runner.server_provenance(config, 2)
    assert info["embodiment_tag"] == "general_embodiment"
    assert info["seed"] == 9 and info["checkpoint_revision"] == runner.CHECKPOINT_REVISION


def test_check_config_safe_on_login_but_both_runtime_modes_blocked(config, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    args = ["--config", str(path), "--run-dir", str(tmp_path), "--num-workers", "3"]
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("JOB_ID", raising=False)
    runner.main([*args, "--check-config"])
    assert "config-valid-not-gpu-acceptance" in capsys.readouterr().out
    for extra in ([], ["--server"]):
        with pytest.raises(RuntimeError, match="Slurm"):
            runner.main([*args, *extra])


def test_raw_validation_failure_is_preserved_and_not_accepted(config, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "check_raw_records", lambda *args: "ValueError: contact anomaly")
    item = runner.worker_manifest(config, 0, 3)[0]
    result = runner.run_episode(FakeEnvironment(), FakePolicy(), FakeLogger, config, item, tmp_path)
    assert result["status"] == "raw-validation-failed"
    assert result["raw_validation_error"] == "ValueError: contact anomaly"
    assert result["steps_executed"] == 21
