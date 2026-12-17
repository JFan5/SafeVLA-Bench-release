"""evalkit contracts: wire format, chunking, LIBERO gripper mapping, run naming, end-to-end output.

The end-to-end tests run the zero-action model through eval's real benchmark loop and scorer; each
needs its own benchmark venv and skips elsewhere (LIBERO: libero-bench, RoboCasa: robocasa-bench).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from safevla.evalkit.policy import Policy
from safevla.evalkit.transports import packb, unpackb

ROOT = Path(__file__).resolve().parents[1]
OPENPI_CLIENT = Path("/path/to/safevla-bench/deps/openpi/packages/openpi-client/src")


def test_wire_format_is_openpi_client_byte_for_byte():
    if not OPENPI_CLIENT.is_dir():
        pytest.skip("openpi checkout not present")
    sys.path.insert(0, str(OPENPI_CLIENT))
    from openpi_client import msgpack_numpy

    obs = {"observation/image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
           "observation/state": np.linspace(0, 1, 8, dtype=np.float32), "prompt": "pick", "t": np.int64(3)}
    assert packb(obs) == msgpack_numpy.packb(obs)
    back = unpackb(msgpack_numpy.packb(obs))
    assert np.array_equal(back["observation/image"], obs["observation/image"]) and back["prompt"] == "pick"


class _Transport:
    def __init__(self, chunk):
        self.chunk, self.requests = chunk, []

    def infer(self, request):
        self.requests.append(request)
        return {"actions": self.chunk}


class _Client:
    def request(self, obs):
        return obs

    def actions(self, reply):
        return list(reply["actions"])


def test_policy_executes_prefix_then_replans_and_builds_obs_lazily():
    transport = _Transport(np.arange(10, dtype=float)[:, None] * np.ones(7))
    policy = Policy(_Client(), transport, execute_steps=3)
    built = []
    out = [policy.act(lambda: built.append(1) or {"t": len(built)})[0] for _ in range(7)]
    assert out == [0, 1, 2, 0, 1, 2, 0] and len(built) == 3 and policy.calls == 3
    policy.reset()
    assert policy.act(lambda: {})[0] == 0  # reset drops the remaining plan


def test_libero_gripper_mapping_matches_run_pi05_eval():
    pytest.importorskip("libero")
    from safevla.eval.libero_runner import LiberoEvalRunner
    from safevla.evalkit.benchmarks.libero import _PolicyFn

    rng = np.random.default_rng(0)
    chunk = rng.uniform(-1, 1, (8, 7))
    fn = _PolicyFn(Policy(_Client(), _Transport(chunk), 8), "libero_spatial", "libero")
    fn._last_env_obs = {"agentview_image": np.zeros((2, 2, 3), np.uint8), "robot0_eef_pos": np.zeros(3)}
    controller = SimpleNamespace(ee_ori_mat=np.eye(3), use_delta=True)
    fn.bind_env(SimpleNamespace(env=SimpleNamespace(robots=[SimpleNamespace(controller=controller)])))
    for row in chunk:
        legacy = np.array(row, dtype=np.float64)
        legacy[-1] = (1.0 - legacy[-1]) / 2.0          # scripts/run_pi05_eval.py
        ours = fn(None, "pick")
        assert ours.tobytes() == legacy.tobytes()
        assert LiberoEvalRunner._postprocess_action(ours)[-1] == (1.0 if row[-1] > 0 else -1.0)


def test_run_dir_naming():
    from safevla.evalkit.run import run_dir_for
    from safevla.paths import eval_run_dir

    assert run_dir_for("libero_spatial", "pi05", "pretrained", "20261015_000000") == \
        eval_run_dir("libero_spatial", "pi05", "pretrained", "20261015_000000")
    assert run_dir_for("libero-10", "fake", "smoke", "x").parts[-3:] == ("libero-10", "fake", "smoke_x")
    for bad in ("Fake", "my_model", "a b"):
        with pytest.raises(ValueError):
            run_dir_for("libero-10", bad, "smoke", "x")


def _remove(run: Path) -> None:
    shutil.rmtree(run)
    if not any(run.parent.iterdir()):
        run.parent.rmdir()


def _eval(*args) -> Path:
    out = subprocess.run([sys.executable, "-m", "safevla.evalkit.run", "--model", "fake", "--tag", "pytest", *args],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    run = Path(next(line for line in out.stdout.splitlines() if "evalkit: run: " in line).split("run: ")[1])
    assert "[score]" in out.stdout
    return run


def test_end_to_end_libero_output_contract():
    pytest.importorskip("libero")
    run = _eval("--benchmark", "libero_goal", "--task-ids", "3", "--episodes", "1", "--max-steps", "30")
    try:
        meta = json.loads((run / "meta.json").read_text())
        for key in ("benchmark", "model", "tag", "timestamp", "git_commit", "ckpt_id", "gpu", "launch_cmd"):
            assert meta[key], key
        traj = np.load(run / "raw/trajectories/task_3/ep_0.npz")
        assert int(traj["steps"]) == 30 and traj["_cfrc_layout"] == "rotfirst-v2"
        stl = json.loads((run / "derived/stl_robustness.json").read_text())
        assert len(stl["per_task"]["task_3"]["per_episode"]) == 1
        assert (run / "derived/safety_analysis.json").exists()
    finally:
        _remove(run)


def test_end_to_end_robocasa_output_contract():
    pytest.importorskip("robocasa")
    run = _eval("--benchmark", "robocasa365_atomic_seen", "--tasks", "TurnOnSinkFaucet", "--episodes", "1")
    try:
        config = json.loads((run / "config.json").read_text())
        assert config["phase"] == "custom" and config["num_workers"] == 1
        outcome = json.loads((run / "raw/TurnOnSinkFaucet/episode_000.outcome.json").read_text())
        assert outcome["seed"] == 7 + 17 * 50 and outcome["status"] == "complete"
        assert outcome["steps_executed"] == outcome["horizon"]
        npz = np.load(run / "raw/trajectories/TurnOnSinkFaucet/ep_000.npz")
        assert "action.gripper_close" in npz.files
        assert json.loads((run / "workers/worker_0.json").read_text())["render_guard"]["unwritten_reads"] == 0
        assert json.loads((run / "derived/stl_robustness.json").read_text())["per_task"]
    finally:
        _remove(run)
