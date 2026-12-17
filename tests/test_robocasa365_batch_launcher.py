"""Read-only configuration and mocked lifecycle tests; no GPU/jobs launched."""
import contextlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("rc365_launcher_tests", ROOT / "scripts/launch_robocasa365_batch.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


def connected_socket():
    return contextlib.nullcontext(SimpleNamespace(getsockname=lambda: ("127.0.0.1", 11111),
                                                  getpeername=lambda: ("127.0.0.1", 22222)))


@pytest.fixture
def protocol():
    return json.loads((ROOT / "configs/robocasa365/pretrain_v1.json").read_text())


@pytest.mark.parametrize("model", ["xiaomi-robotics-1", "prts", "gr00t-n1.6", "worlddreamer"])
def test_frozen_formal_is_900_and_smoke_is_six_with_same_resets(protocol, model):
    formal = launcher.build_config(protocol, model, "formal")
    smoke = launcher.build_config(protocol, model, "smoke")
    assert formal["num_workers"] == 4 and smoke["num_workers"] == 3
    full = launcher.manifest_for(formal)["episodes"]
    small = launcher.manifest_for(smoke)["episodes"]
    assert len(full) == 900 and len(small) == 6
    assert all(episode in full for episode in small)
    assert len({(ep["task"], ep["ep_idx"], ep["seed"]) for ep in full}) == 900
    assert formal["split"] == "pretrain" and formal["termination"] == "first-success-or-horizon"
    assert formal["success_check_interval"] == 1


def test_all_models_share_task_seed_horizon_manifest(protocol):
    manifests = [launcher.manifest_for(launcher.build_config(protocol, model, "formal"))
                 for model in protocol["models"]]
    assert all(manifest == manifests[0] for manifest in manifests)


def test_checkpoint_revision_is_immutable_path_not_main(protocol):
    config = launcher.build_config(protocol, "gr00t-n1.6", "smoke")
    assert config["model_path"].endswith(config["checkpoint_revision"] + "/checkpoint-120000")
    assert config["replan_steps"] == 8
    config = launcher.build_config(protocol, "prts", "smoke")
    assert config["replan_steps"] == 32 and config["state_mode"] == "MIN_MAX"


@pytest.mark.parametrize("model,expected_server", [("xiaomi-robotics-1", "server.py"),
                                                    ("prts", "serve_prts_robocasa.py"),
                                                    ("gr00t-n1.6", "robocasa365_gr00t_n16_batch_eval.py")])
def test_commands_isolate_servers_on_localhost_per_worker(protocol, model, expected_server, tmp_path):
    config = launcher.build_config(protocol, model, "smoke")
    server, client = launcher.process_commands(config, tmp_path, 2, 21000)
    assert any(arg.endswith(expected_server) for arg in server)
    if model == "gr00t-n1.6":
        assert "--server" in server and server[server.index("--base-port") + 1] == "21000"
    else:
        assert server[server.index("--port") + 1] == "21002"
    assert client[client.index("--server-host") + 1] == "127.0.0.1"
    assert client[client.index("--num-workers") + 1] == "3"
    assert client[client.index("--worker-id") + 1] == "2"
    assert str(tmp_path / "config.json") in server or model == "xiaomi-robotics-1"


def test_formal_requires_prior_smoke_run(protocol):
    with pytest.raises(ValueError, match="smoke"):
        launcher.check_smoke(launcher.build_config(protocol, "xiaomi-robotics-1", "formal"), None)


def test_main_cannot_start_gpu_without_allocation(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("JOB_ID", raising=False)
    monkeypatch.setattr(launcher, "load_runner", lambda config: None)
    monkeypatch.setattr(launcher, "check_sources", lambda config: pytest.fail("must not check/load model resources"))
    with pytest.raises(RuntimeError, match="Slurm"):
        launcher.main(["--model", "xiaomi-robotics-1"])


def test_check_config_never_starts_processes(monkeypatch, capsys):
    monkeypatch.setattr(launcher, "load_runner", lambda config: None)
    monkeypatch.setattr(launcher, "execute", lambda *args: pytest.fail("read-only check must not execute"))
    launcher.main(["--model", "xiaomi-robotics-1", "--check-config"])
    output = json.loads(capsys.readouterr().out)
    assert len(output["manifest"]["episodes"]) == 6


@pytest.mark.parametrize("client_code", [0, 1])
@pytest.mark.parametrize("scheduler", ["slurm", "sge"])
@pytest.mark.parametrize("phase", ["smoke", "formal"])
def test_execute_cleans_all_servers_and_clients(protocol, tmp_path, monkeypatch, client_code, scheduler, phase):
    config = launcher.build_config(protocol, "xiaomi-robotics-1", phase)
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    if scheduler == "slurm":
        monkeypatch.setenv("SLURM_JOB_ID", "123456")
    else:
        monkeypatch.setenv("JOB_ID", "123456")
        monkeypatch.setenv("ENVIRONMENT", "BATCH")
        monkeypatch.setenv("SGE_ROOT", "/opt/sge")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(launcher.socket, "create_connection", lambda *a, **k: connected_socket())
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(launcher, "command_output", lambda command: "0, 0")
    started, stopped, environments = [], [], []

    def fake_popen(command, **kwargs):
        index = len(started)
        if index % 2 == 0:
            assert len(stopped) == index
            port = command[command.index("--port") + 1]
            kwargs["stdout"].write(f"Server running on 127.0.0.1:{port}...\n")
            kwargs["stdout"].flush()
        code = None if index % 2 == 0 else client_code
        proc = SimpleNamespace(pid=1000 + index, returncode=code, poll=lambda: code)
        started.append(proc)
        environments.append(kwargs["env"])
        assert kwargs["start_new_session"] is True
        return proc

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(launcher, "stop_process", lambda process: stopped.append(process.pid))
    if client_code:
        with pytest.raises(RuntimeError, match="worker failed"):
            launcher.execute(config, tmp_path)
    else:
        launcher.execute(config, tmp_path)
    completed_workers = 1 if client_code else config["num_workers"]
    assert len(started) == len(stopped) == 2 * completed_workers
    assert set(stopped) == {proc.pid for proc in started}
    assert [env["MIBOT_SERVER_SEED"] for env in environments] == [
        str(7 + worker) for worker in range(completed_workers) for role in ("server", "client")]
    assert all(env["PARALLEL"] == "1" for env in environments)
    if scheduler == "sge":
        assert all(env["CUDA_VISIBLE_DEVICES"] == "2" for env in environments)
    assert len(list((tmp_path / "logs").glob("*.log"))) == 2 * completed_workers


def test_finalize_verifies_before_scoring_and_reverifies_after(protocol, tmp_path, monkeypatch):
    config = launcher.build_config(protocol, "xiaomi-robotics-1", "smoke")
    calls = []

    def run(command, **kwargs):
        assert kwargs["check"] is True
        calls.append(command)
        if "--out" in command and command[-1].endswith("verification.json") and "--raw-only" not in command:
            report = {"status": "smoke-verified", "n_episodes": 6, "verified_aggregation_allowlist": [],
                      "summary": {"total_episodes": 6, "success_rate": .5, "safety_rate": .5, "vsi": .2},
                      "episodes": []}
            (tmp_path / "verification.json").write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(launcher.subprocess, "run", run)
    launcher.finalize(config, tmp_path)
    assert "--raw-only" in calls[0]
    assert any(command.endswith("compute_stl_robustness.py") for command in calls[1])
    assert "--allow-smoke" in calls[2] and "--raw-only" not in calls[2]
    result = json.loads((tmp_path / "derived" / "safety_analysis.json").read_text())
    assert result["paper_eligible"] is False
    assert result["summary"]["total_episodes"] == 6 and "per_task" in result


def test_stop_process_tolerates_process_exit_race(monkeypatch):
    def missing_group(pid, sig):
        raise ProcessLookupError()
    monkeypatch.setattr(launcher.os, "killpg", missing_group)
    launcher.stop_process(SimpleNamespace(pid=123, poll=lambda: None))


def test_stop_process_targets_descendants_after_leader_exit(monkeypatch):
    groups = []
    monkeypatch.setattr(launcher.os, "killpg", lambda pid, sig: groups.append((pid, sig)))
    launcher.stop_process(SimpleNamespace(pid=123, poll=lambda: 1))
    assert groups == [(123, launcher.signal.SIGTERM)]


def test_slurm_wrapper_is_compute_only_and_keeps_job_logs():
    shell = (ROOT / "shells/robocasa365_batch.sbatch").read_text()
    assert "#SBATCH --gpus-per-node=1" in shell
    assert "#SBATCH --partition=ghx4" in shell
    assert "#SBATCH --output=logs/" in shell
    assert "set -euo pipefail" in shell and "export PARALLEL=4" in shell


@pytest.mark.parametrize("model", ["xiaomi-robotics-1", "prts", "gr00t-n1.6", "worlddreamer"])
def test_runtime_relocation_preserves_frozen_protocol_and_resets(protocol, model):
    runtime = {"runtime_root": "/crc/models", "hf_cache": "/crc/hub",
               "client_python": "/crc/client/bin/python"}
    original = launcher.build_config(protocol, model, "formal")
    relocated = launcher.build_config(protocol, model, "formal", runtime)
    path_keys = set(runtime) | {"upstream_repo", "server_python", "model_path"}
    assert {key: value for key, value in original.items() if key not in path_keys} == {
        key: value for key, value in relocated.items() if key not in path_keys}
    assert launcher.manifest_for(original) == launcher.manifest_for(relocated)
    assert relocated["server_python"].startswith("/crc/models/")
    assert relocated["model_path"].startswith("/crc/hub/")
    assert relocated["upstream_repo"].startswith("/crc/models/")
    assert protocol["runtime_root"].startswith("/projects/")


@pytest.mark.parametrize("key,value", [("base_seed", 999), ("num_workers", 1),
                                      ("checkpoint_revision", "main"), ("runtime_root", "relative")])
def test_runtime_config_rejects_scientific_changes_and_relative_paths(protocol, key, value):
    runtime = {"runtime_root": "/crc/models", "hf_cache": "/crc/hub",
               "client_python": "/crc/client/bin/python", key: value}
    with pytest.raises(ValueError, match="Runtime"):
        launcher.build_config(protocol, "prts", "smoke", runtime)


def test_sge_metadata_does_not_impersonate_slurm(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    for key, value in {"JOB_ID": "1428000", "ENVIRONMENT": "BATCH", "SGE_ROOT": "/opt/sge",
                       "NSLOTS": "24", "QUEUE": "gpu", "CUDA_VISIBLE_DEVICES": "3"}.items():
        monkeypatch.setenv(key, value)
    allocation = launcher.scheduler_allocation()
    assert allocation["scheduler"] == "sge" and allocation["scheduler_job_id"] == "1428000"
    assert allocation["sge_job_id"] == "1428000" and allocation["slots"] == 24
    assert allocation["cuda_visible_devices"] == "3" and "slurm_job_id" not in allocation


def test_sge_login_environment_is_not_compute_allocation(monkeypatch):
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("SGE_ROOT", "/opt/sge")
    monkeypatch.setenv("JOB_ID", "123")
    monkeypatch.setenv("ENVIRONMENT", "INTERACTIVE")
    with pytest.raises(RuntimeError, match="compute allocation"):
        launcher.scheduler_allocation()


def test_preflight_checks_resources_without_gpu_or_new_run(monkeypatch, capsys):
    checked = []
    monkeypatch.setattr(launcher, "load_runner", lambda config: None)
    monkeypatch.setattr(launcher, "check_sources", lambda config: checked.append(config["model"]))
    monkeypatch.setattr(launcher, "scheduler_allocation", lambda: pytest.fail("preflight must be CPU-only"))
    monkeypatch.setattr(launcher, "initialize_run", lambda *args: pytest.fail("preflight cannot create a run"))
    launcher.main(["--model", "prts", "--preflight"])
    assert checked == ["prts"]
    assert json.loads(capsys.readouterr().out)["status"] == "preflight-passed-not-gpu-acceptance"


def test_formal_preflight_still_requires_verified_smoke(monkeypatch):
    monkeypatch.setattr(launcher, "load_runner", lambda config: None)
    monkeypatch.setattr(launcher, "check_sources", lambda config: None)
    with pytest.raises(ValueError, match="smoke"):
        launcher.main(["--model", "prts", "--phase", "formal", "--preflight"])


@pytest.mark.parametrize("model", ["xiaomi-robotics-1", "prts", "gr00t-n1.6", "worlddreamer"])
def test_sge_workers_accept_allocation_before_loading_resources(protocol, model, tmp_path, monkeypatch):
    config = launcher.build_config(protocol, model, "smoke")
    runner = launcher.load_runner(config)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setenv("JOB_ID", "1428000")
    monkeypatch.setenv("SGE_ROOT", "/opt/sge")
    monkeypatch.setenv("ENVIRONMENT", "BATCH")

    def stop_before_resources(*args, **kwargs):
        raise LookupError("allocation accepted; stop before loading model or simulator")

    monkeypatch.setattr(runner, "validate_run_root", stop_before_resources)
    with pytest.raises(LookupError, match="allocation accepted"):
        runner.main(["--config", str(path), "--run-dir", str(tmp_path), "--num-workers", "3"])


def test_multigpu_workers_use_only_their_sge_allocated_device(protocol, monkeypatch):
    config = launcher.build_config(protocol, "prts", "formal")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,6,7")
    servers = [launcher.child_environment(config, config["server_python"], worker) for worker in range(4)]
    clients = [launcher.child_environment(config, config["client_python"], worker) for worker in range(4)]
    assert [env["CUDA_VISIBLE_DEVICES"] for env in servers] == ["3", "5", "6", "7"]
    assert [env["CUDA_VISIBLE_DEVICES"] for env in clients] == ["3", "5", "6", "7"]
    assert [env["MIBOT_SERVER_SEED"] for env in servers] == ["7", "8", "9", "10"]
    assert launcher.os.environ["CUDA_VISIBLE_DEVICES"] == "3,5,6,7"


def test_insufficient_multigpu_allocation_is_rejected(protocol, monkeypatch):
    config = launcher.build_config(protocol, "prts", "formal")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    with pytest.raises(ValueError, match="one allocated GPU per worker"):
        launcher.child_environment(config, config["server_python"], 0)


@pytest.mark.parametrize("failure", ["server_exit", "timeout", "client_start", "cleanup"])
def test_serial_failures_stop_before_next_worker(protocol, tmp_path, monkeypatch, failure):
    config = launcher.build_config(protocol, "prts", "smoke")
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "123456")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)
    timestamps = iter([0, config["server_start_timeout_s"] + 1])
    monkeypatch.setattr(launcher.time, "monotonic", lambda: next(timestamps))
    calls, stopped = [], []

    def connect(*args, **kwargs):
        if failure == "timeout":
            raise OSError("not ready")
        return connected_socket()

    def popen(command, **kwargs):
        calls.append(command)
        assert kwargs["env"]["MIBOT_SERVER_SEED"] == "7"
        if failure == "client_start" and len(calls) == 2:
            raise OSError("client launch failed")
        code = 1 if failure == "server_exit" else (None if len(calls) == 1 else 0)
        return SimpleNamespace(pid=1000 + len(calls), returncode=code, poll=lambda: code)

    def stop(process):
        stopped.append(process.pid)
        if failure == "cleanup":
            raise OSError("cleanup failed")

    monkeypatch.setattr(launcher.socket, "create_connection", connect)
    monkeypatch.setattr(launcher.subprocess, "Popen", popen)
    monkeypatch.setattr(launcher, "stop_process", stop)
    expected_error, message = {
        "server_exit": (RuntimeError, "Policy server 0 exited"),
        "timeout": (TimeoutError, "Server not listening"),
        "client_start": (OSError, "client launch failed"),
        "cleanup": (RuntimeError, "Worker cleanup failed"),
    }[failure]
    with pytest.raises(expected_error, match=message):
        launcher.execute(config, tmp_path)
    assert 1 <= len(calls) <= 2
    assert 1001 in stopped


def test_crc_job_rejects_extra_gpu_allocation_before_python(tmp_path):
    import os
    import subprocess

    env = os.environ.copy()
    env.update(BASH_ENV="/dev/null", SGE_O_WORKDIR=str(tmp_path), ENVIRONMENT="BATCH",
               JOB_ID="123", CUDA_VISIBLE_DEVICES="0,1", NSLOTS="8")
    result = subprocess.run(["bash", str(ROOT / "shells/robocasa365_batch.job")],
                            env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert not list(tmp_path.iterdir())
