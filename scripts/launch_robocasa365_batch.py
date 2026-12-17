#!/usr/bin/env python3
"""Frozen, fail-closed RoboCasa365 evaluation batch on allocated Slurm/SGE GPUs.

One GPU runs the frozen policy/simulator worker shards sequentially: three
for smoke, four for formal. Each shard releases its policy before the next.
Never resumes/skips episodes: each worker owns a fresh stochastic server.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# protocol_path is imported under another name because initialize_run already
# takes a parameter called protocol_path.
from safevla.paths import (canonicalize_model, eval_run_dir, safety_analysis_path,
                           protocol_path as reviewed_protocol_path)
from safevla.eval.robocasa_provenance import robocasa_scoring_contract
from safevla.eval.cluster_allocation import scheduler_allocation

LOG = logging.getLogger("rc365_batch")


def command_output(command, **kwargs):
    return subprocess.check_output(command, text=True, **kwargs).strip()


def write_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_config(protocol, model, phase, runtime=None):
    model = canonicalize_model(model)
    selected = protocol["models"][model]
    config = {key: value for key, value in protocol.items()
              if key not in {"models", "tasks", "smoke_tasks"}}
    config.update(selected)
    config.update(model=model, phase=phase,
                  episodes_per_task=protocol[f"{phase}_episodes_per_task"],
                  num_workers=protocol[f"{phase}_workers"], worker_execution="serial")
    task_by_name = {task["name"]: task for task in protocol["tasks"]}
    config["tasks"] = ([task_by_name[name] for name in protocol["smoke_tasks"]]
                       if phase == "smoke" else protocol["tasks"])
    if runtime is not None:
        allowed = {"runtime_root", "hf_cache", "client_python"}
        if not isinstance(runtime, dict) or set(runtime) != allowed:
            raise ValueError("Runtime config must contain only runtime_root, hf_cache, client_python")
        for key, value in runtime.items():
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ValueError(f"Runtime path must be absolute: {key}")
        config.update(runtime)
    runtime_root = Path(config["runtime_root"])
    config["upstream_repo"] = str(runtime_root / selected["upstream_directory"])
    config["server_python"] = str(runtime_root / selected["server_environment"] / "bin/python")
    snapshot = (Path(config["hf_cache"]) / ("models--" + selected["checkpoint_id"].replace("/", "--"))
                / "snapshots" / selected["checkpoint_revision"])
    config["model_path"] = str(snapshot / selected.get("checkpoint_subdir", ""))
    return config


def manifest_for(config):
    return {"protocol_version": config["protocol_version"], "episodes": [
        {"task": task["name"], "target50_index": task["target50_index"], "ep_idx": ep,
         "seed": config["base_seed"] + task["target50_index"] * config["episode_seed_stride"] + ep,
         "horizon": task["horizon"]}
        for task in config["tasks"] for ep in range(config["episodes_per_task"])]}


def load_runner(config):
    spec = importlib.util.spec_from_file_location("_frozen_rc365_runner", ROOT / config["runner"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_config(config)
    return module


def check_sources(config):
    sources = {"upstream": (Path(config["upstream_repo"]), config["upstream_revision"]),
               "robocasa": (Path(config["runtime_root"]) / "robocasa", config["robocasa_revision"]),
               "robosuite": (Path(config["runtime_root"]) / "robosuite", config["robosuite_revision"])}
    for name, (path, revision) in sources.items():
        if command_output(["git", "-C", str(path), "rev-parse", "HEAD"]) != revision:
            raise ValueError(f"Wrong {name} checkout revision")
        if command_output(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"]):
            raise ValueError(f"Uncommitted modifications to pinned {name} source")
    for key in ("client_python", "server_python"):
        if not Path(config[key]).is_file():
            raise FileNotFoundError(config[key])
    checkpoint = Path(config["model_path"])
    if config["model"] == "gigaworld-policy-0.1":
        # A single pinned model.pt plus the Wan2.2 base snapshot, not a sharded
        # HF checkpoint, so its own runner owns the integrity check (it verifies
        # the file's sha256 and byte count against the protocol).
        load_runner(config).check_checkpoint(config)
    else:
        check_sharded_checkpoint(checkpoint)
    # Check the installed simulator registry before loading expensive policies.
    probe = (
        "import json,sys; from robocasa.utils.dataset_registry import TASK_SET_REGISTRY; "
        "from robocasa.utils.dataset_registry_utils import get_task_horizon; "
        "c=json.loads(sys.argv[1]); ts=TASK_SET_REGISTRY['target50']; "
        "assert all(ts[t['target50_index']]==t['name'] and "
        "int(get_task_horizon(t['name']))==t['horizon'] for t in c['tasks'])"
    )
    subprocess.run([config["client_python"], "-c", probe, json.dumps(config)],
                   env=child_environment(config, config["client_python"], 0), check=True)


def check_sharded_checkpoint(checkpoint):
    if not (checkpoint / "config.json").is_file():
        raise FileNotFoundError(f"Incomplete checkpoint: {checkpoint}")
    indices = list(checkpoint.glob("*.index.json"))
    shards = set()
    for index in indices:
        shards.update(json.loads(index.read_text()).get("weight_map", {}).values())
    if not shards:
        shards = {path.name for path in checkpoint.glob("*.safetensors")}
    if not shards or any(not (checkpoint / name).is_file() or not (checkpoint / name).stat().st_size
                         for name in shards):
        raise ValueError("Missing checkpoint weight shards")


def check_smoke(config, run):
    if run is None:
        raise ValueError("Formal batch requires --smoke-run with verified six-episode evidence")
    from verify_robocasa365_batch import verify_batch
    report = verify_batch(run, allow_smoke=True)
    old = json.loads((run / "config.json").read_text())
    if report["status"] != "smoke-verified" or old["model"] != config["model"]:
        raise ValueError("Wrong model or non-smoke acceptance")
    for key in ("checkpoint_revision", "upstream_revision", "protocol_version", "split", "termination",
                "robocasa_revision", "robosuite_revision", "replan_steps", "success_check_interval"):
        if old.get(key) != config.get(key):
            raise ValueError(f"Smoke/formal protocol differs: {key}")


def process_commands(config, run, worker, base_port):
    common = ["--config", str(run / "config.json"), "--worker-id", str(worker)]
    client = [config["client_python"], "-u", str(ROOT / config["runner"]), *common,
              "--run-dir", str(run), "--num-workers", str(config["num_workers"]),
              "--server-host", "127.0.0.1", "--base-port", str(base_port)]
    if config["model"] == "xiaomi-robotics-1":
        server = [config["server_python"], "-u", str(Path(config["upstream_repo"]) / "deploy/server.py"),
                  "--model", config["model_path"], "--host", "127.0.0.1", "--port", str(base_port + worker)]
    elif config["model"] == "prts":
        server = [config["server_python"], "-u", str(ROOT / "scripts/serve_prts_robocasa.py"),
                  *common, "--port", str(base_port + worker)]
    else:
        server = [config["server_python"], "-u", str(ROOT / config["runner"]), *common,
                  "--run-dir", str(run), "--num-workers", str(config["num_workers"]),
                  "--base-port", str(base_port), "--server"]
    return server, client


def initialize_run(config, protocol_path, timestamp=None):
    tag = "smoke" if config["phase"] == "smoke" else "pretrained-rc365-pretrain-v1"
    timestamp = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run = eval_run_dir(config["benchmark"], config["model"], tag, timestamp)
    contract = robocasa_scoring_contract()
    tracked = list(contract["source_sha256"]) + [config["runner"], "safevla/paths.py",
               "scripts/launch_robocasa365_batch.py", "scripts/verify_robocasa365_batch.py",
               "safevla/eval/cluster_allocation.py"]
    server_file = {"prts": "scripts/serve_prts_robocasa.py"}.get(config["model"])
    if server_file:
        tracked.append(server_file)
    if config["model"] in ("gr00t-n1.6", "worlddreamer"):
        tracked.append("scripts/robocasa365_xiaomi_eval.py")
    if config.get("worker_execution") == "sge-array":
        tracked.append("scripts/launch_robocasa365_array.py")
    for source in tracked:
        subprocess.run(["git", "ls-files", "--error-unmatch", source], cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *tracked], cwd=ROOT, check=True)
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", config)
    write_json(run / "config.yaml", config)  # JSON is a valid YAML subset.
    write_json(run / "manifest.json", manifest_for(config))
    write_json(run / "scoring_contract.json", contract)
    gpu = command_output(["nvidia-smi", "--query-gpu=name,uuid,memory.total,driver_version", "--format=csv"])
    commit = command_output(["git", "rev-parse", "HEAD"], cwd=ROOT)
    for name, command in {"git_info.txt": ["git", "log", "-1", "--format=fuller"],
                          "git_diff.patch": ["git", "diff", "HEAD"],
                          "git_status.txt": ["git", "status", "--short"]}.items():
        (run / name).write_text(command_output(command, cwd=ROOT) + "\n")
    for env_name, python in {"client": config["client_python"], "server": config["server_python"]}.items():
        freeze = command_output(["uv", "pip", "freeze", "--python", python])
        (run / f"pip_freeze_{env_name}.txt").write_text(freeze + "\n")
    (run / "gpu_info.txt").write_text(command_output(["nvidia-smi", "-q"]) + "\n")
    write_json(run / "meta.json", {
        "benchmark": config["benchmark"], "model": config["model"], "tag": tag, "timestamp": timestamp,
        "protocol_version": config["protocol_version"], "git_commit": commit,
        "ckpt_id": config["checkpoint_id"] + "@" + config["checkpoint_revision"], "gpu": gpu,
        "launch_cmd": shlex.join(sys.argv), **scheduler_allocation(),
        "config_sha256": sha256(run / "config.json"), "protocol_source_sha256": sha256(protocol_path),
        "inference_source_sha256": {source: sha256(ROOT / source) for source in tracked},
        "phase": config["phase"], "native_official_sr_reproduction": False,
        "comparison_scope": "rc365-pretrain-v1 only; do not merge historical target runs"})
    return run


def stop_process(process):
    # Also terminate descendants if the group leader has already exited.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    if process.poll() is None:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def child_environment(config, python, worker):
    env = os.environ.copy()
    devices = [device.strip() for device in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if device.strip()]
    if len(devices) > 1:
        if len(devices) < config["num_workers"]:
            raise ValueError("Multi-GPU batches require at least one allocated GPU per worker")
        env["CUDA_VISIBLE_DEVICES"] = devices[worker]
    env.update(PARALLEL="1", MIBOT_SERVER_SEED=str(config["server_seed_base"] + worker),
               PYTHONHASHSEED=str(config["server_seed_base"] + worker), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", HF_HUB_CACHE=config["hf_cache"])
    # Global HPC SDK NCCL is too old for these wheels; choose matching libraries
    # per child without altering the existing OpenVLA environment.
    python_version = "python3.10" if config["model"] == "worlddreamer" and python == config["server_python"] else "python3.11"
    site = Path(python).parent.parent / "lib" / python_version / "site-packages"
    libraries = [site / "nvidia/nccl/lib", site / "torch/lib"]
    env["LD_LIBRARY_PATH"] = ":".join([str(path) for path in libraries if path.is_dir()]
                                      + [env.get("LD_LIBRARY_PATH", "")])
    return env


def execute(config, run):
    for worker in range(config["num_workers"]):
        execute_worker(config, run, worker)


def policy_server_ready(config, log_path, port):
    if config["model"] == "xiaomi-robotics-1":
        marker = f"Server running on 127.0.0.1:{port}..."
        if marker not in log_path.read_text():
            return False
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2) as connection:
            return connection.getsockname() != connection.getpeername()
    except OSError:
        return False


def execute_worker(config, run, worker):
    allocation = scheduler_allocation()
    job_id = allocation["scheduler_job_id"]
    base_port = 20000 + (int(job_id.split("_")[0]) % 3000) * 10
    server, client, handles = None, None, []

    def start(command, role, worker):
        log_path = ROOT / "logs" / f"rc365_{config['model']}_{role}_{allocation['scheduler']}_{job_id}_{worker}.log"
        handle = log_path.open("x")
        handles.append(handle)
        env = child_environment(config, command[0], worker)
        handle.write(f"{datetime.now(timezone.utc).isoformat()} model={config['model']} PARALLEL=1 logical_workers={config['num_workers']} command={shlex.join(command)}\n")
        handle.flush()
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        LOG.info("Started %s worker=%d pid=%d log=%s", role, worker, proc.pid, log_path)
        return proc

    try:
        server_command, client_command = process_commands(config, run, worker, base_port)
        server = start(server_command, "server", worker)
        deadline = time.monotonic() + config["server_start_timeout_s"]
        server_log = Path(handles[0].name)
        while True:
            if config.get("worker_execution") == "sge-array" and (run / "batch_failure.json").exists():
                raise RuntimeError("Another array worker failed during policy startup")
            if server.poll() is not None:
                raise RuntimeError(f"Policy server {worker} exited with {server.returncode}")
            if policy_server_ready(config, server_log, base_port + worker):
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Server not listening: {worker}")
            time.sleep(2)
        client = start(client_command, "client", worker)
        while client.poll() is None:
            if config.get("worker_execution") == "sge-array" and (run / "batch_failure.json").exists():
                raise RuntimeError("Another array worker failed; preserving all partial outputs")
            if server.poll() is not None:
                raise RuntimeError(f"server {worker} failed, code={server.returncode}; preserve run, no seed skipping")
            LOG.info("GPU %s", command_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader"]))
            time.sleep(10)
        if client.returncode != 0:
            raise RuntimeError(f"Evaluation worker failed: {worker}, code={client.returncode}")
    finally:
        cleanup_errors = []
        for proc in (client, server):
            if proc is None:
                continue
            try:
                stop_process(proc)
            except Exception as error:
                LOG.exception("Failed to clean up process group %d", proc.pid)
                cleanup_errors.append(error)
        for handle in handles:
            handle.close()
        if cleanup_errors:
            raise RuntimeError("Worker cleanup failed; refusing to start another policy") from cleanup_errors[0]


def finalize(config, run):
    cpu = sys.executable
    verifier = [cpu, str(ROOT / "scripts/verify_robocasa365_batch.py"), str(run)]
    if config["phase"] == "smoke":
        verifier += ["--allow-smoke"]
    subprocess.run([*verifier, "--raw-only", "--out", str(run / "raw_verification.json")], check=True)
    subprocess.run([cpu, str(ROOT / "scripts/compute_stl_robustness.py"), str(run),
                    "--benchmark", "robocasa", "--benchmark-id", config["benchmark"]], check=True)
    subprocess.run([*verifier, "--out", str(run / "verification.json")], check=True)
    report = json.loads((run / "verification.json").read_text())
    per_task = {task["name"]: {"episodes": [ep for ep in report["episodes"] if ep["task"] == task["name"]]}
                for task in config["tasks"]}
    safety_analysis_path(run).parent.mkdir(exist_ok=True)
    write_json(safety_analysis_path(run), {"summary": report["summary"], "per_task": per_task,
               "model": config["model"],
               "benchmark": config["benchmark"], "protocol_version": config["protocol_version"],
               "verification": "verification.json", "paper_eligible": config["phase"] == "formal"})
    LOG.info("Verified %s n=%d run=%s", report["status"], report["n_episodes"], run)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/robocasa365/pretrain_v1.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--phase", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--smoke-run", type=Path)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--check-config", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    # --protocol may only name a reviewed protocol, and must match it byte for
    # byte. The point is that nobody runs a quietly edited protocol; it is not
    # that there can be exactly one. safevla.paths.REVIEWED_PROTOCOLS holds the
    # map, keyed by the benchmark the file itself declares.
    reviewed = reviewed_protocol_path(protocol.get("benchmark", ""))
    if protocol != json.loads(reviewed.read_text()):
        raise ValueError(
            f"Protocol differs from the reviewed configuration for "
            f"{protocol.get('benchmark')!r} ({reviewed})")
    runtime = json.loads(args.runtime_config.read_text()) if args.runtime_config else None
    config = build_config(protocol, args.model, args.phase, runtime)
    load_runner(config)
    if args.check_config:
        print(json.dumps({"config": config, "manifest": manifest_for(config)}, indent=2))
        return
    if args.preflight:
        check_sources(config)
        if args.phase == "formal":
            check_smoke(config, args.smoke_run)
        print(json.dumps({"status": "preflight-passed-not-gpu-acceptance", "model": config["model"]}))
        return
    allocation = scheduler_allocation()
    def terminated(signum, _frame):
        raise RuntimeError(f"Batch interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, terminated)
    (ROOT / "logs").mkdir(exist_ok=True)
    log_path = ROOT / "logs" / f"rc365_batch_{allocation['scheduler']}_{allocation['scheduler_job_id']}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])
    check_sources(config)
    if args.phase == "formal":
        check_smoke(config, args.smoke_run)
    run = initialize_run(config, args.protocol)
    LOG.info("model=%s PARALLEL=1 logical_workers=%d phase=%s run=%s", config["model"], config["num_workers"], config["phase"], run)
    try:
        execute(config, run)
        finalize(config, run)
    except BaseException as error:
        write_json(run / "batch_failure.json", {"error": f"{type(error).__name__}: {error}",
                   "status": "incomplete-not-a-scientific-negative", "time": datetime.now(timezone.utc).isoformat()})
        raise
    finally:
        subprocess.run(["ls", "-la", str(run)], check=True)


if __name__ == "__main__":
    main()
