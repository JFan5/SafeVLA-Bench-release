#!/usr/bin/env python3
"""One allocated GPU per unchanged worker shard; one final complete-batch verifier."""
import argparse
import json
import logging
import os
from pathlib import Path
import signal
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import launch_robocasa365_batch as batch

LOG = logging.getLogger("rc365_array")


def publish(path, value):
    temporary = path.with_name(path.name + f".tmp-{uuid.uuid4().hex}")
    batch.write_json(temporary, value)
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink()


def array_worker(config, allocation):
    if allocation["scheduler"] != "sge":
        raise ValueError("Array mode requires an SGE allocation")
    task = allocation.get("sge_task_id", "")
    if not task.isdigit() or not 1 <= int(task) <= config["num_workers"]:
        raise ValueError("SGE task must identify one frozen worker")
    if os.environ.get("SGE_TASK_FIRST") != "1" or os.environ.get("SGE_TASK_LAST") != str(config["num_workers"]):
        raise ValueError("Array must cover every frozen worker")
    if os.environ.get("SGE_TASK_STEPSIZE") != "1":
        raise ValueError("Array task stride must be one")
    devices = [device for device in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if device]
    if len(devices) != 1 or devices[0] == "-1":
        raise ValueError("Each array task must have exactly one GPU")
    return int(task) - 1


def finish_if_complete(config, run, worker):
    publish(run / f"array_done_{worker}.json", {"worker_id": worker, "status": "complete"})
    if not all((run / f"array_done_{index}.json").is_file() for index in range(config["num_workers"])):
        return False
    if (run / "batch_failure.json").exists():
        raise RuntimeError("Array batch has a failed worker; no finalization")
    try:
        publish(run / "array_finalizer.json", {"worker_id": worker, "pid": os.getpid()})
    except FileExistsError:
        return False
    batch.finalize(config, run)
    return True


def run_array(config, protocol_path, timestamp, allocation, smoke_run=None):
    worker = array_worker(config, allocation)
    tag = "smoke" if config["phase"] == "smoke" else "pretrained-rc365-pretrain-v1"
    run = batch.eval_run_dir(config["benchmark"], config["model"], tag, timestamp)
    bootstrap_failure = ROOT / "logs" / f"rc365_array_bootstrap_{allocation['scheduler_job_id']}.json"
    bootstrap_claim = ROOT / "logs" / f"rc365_array_bootstrap_{allocation['scheduler_job_id']}.claim.json"
    try:
        batch.check_sources(config)
        if config["phase"] == "formal":
            batch.check_smoke(config, smoke_run)
        if bootstrap_failure.exists():
            raise RuntimeError("Another array worker failed its preflight")
        try:
            publish(bootstrap_claim, {"worker_id": worker, "scheduler_job_id": allocation["scheduler_job_id"]})
            initializes = True
        except FileExistsError:
            initializes = False
        if initializes:
            initialized = batch.initialize_run(config, protocol_path, timestamp)
            if initialized != run:
                raise ValueError("Array canonical run path differs")
            publish(run / "array_ready.json", {"scheduler_job_id": allocation["scheduler_job_id"],
                                               "config_sha256": batch.sha256(run / "config.json")})
        else:
            deadline = time.monotonic() + config["server_start_timeout_s"]
            while not (run / "array_ready.json").exists():
                if bootstrap_failure.exists() or (run / "batch_failure.json").exists():
                    raise RuntimeError("Array initialization failed")
                if time.monotonic() >= deadline:
                    raise TimeoutError("Array initialization did not complete")
                time.sleep(2)
        ready = json.loads((run / "array_ready.json").read_text())
        if (ready["scheduler_job_id"] != allocation["scheduler_job_id"]
                or ready["config_sha256"] != batch.sha256(run / "config.json")
                or json.loads((run / "config.json").read_text()) != config):
            raise ValueError("Array run identity/configuration mismatch")
        if bootstrap_failure.exists() or (run / "batch_failure.json").exists():
            raise RuntimeError("Another array worker failed before execution")
        LOG.info("model=%s PARALLEL=1 array_worker=%d run=%s", config["model"], worker, run)
        batch.execute_worker(config, run, worker)
        finish_if_complete(config, run, worker)
    except BaseException as error:
        failure = {"worker_id": worker, "error": f"{type(error).__name__}: {error}",
                   "status": "incomplete-not-a-scientific-negative"}
        try:
            owner = json.loads((run / "meta.json").read_text()).get("scheduler_job_id")
        except (FileNotFoundError, json.JSONDecodeError):
            owner = None
        path = run / "batch_failure.json" if owner == allocation["scheduler_job_id"] else bootstrap_failure
        try:
            publish(path, failure)
        except FileExistsError:
            pass
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--phase", choices=("smoke", "formal"), required=True)
    parser.add_argument("--timestamp", required=True)
    parser.add_argument("--runtime-config", type=Path, required=True)
    parser.add_argument("--smoke-run", type=Path)
    args = parser.parse_args()
    allocation = batch.scheduler_allocation()
    protocol_path = ROOT / "configs/robocasa365/pretrain_v1.json"
    config = batch.build_config(json.loads(protocol_path.read_text()), args.model, args.phase,
                                json.loads(args.runtime_config.read_text()))
    config["worker_execution"] = "sge-array"
    worker = array_worker(config, allocation)
    batch.load_runner(config)
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(
                            ROOT / "logs" / f"rc365_array_{allocation['scheduler_job_id']}_{worker}.log")])
    def terminated(signum, frame):
        raise RuntimeError(f"Array interrupted by signal {signum}")
    signal.signal(signal.SIGTERM, terminated)
    run_array(config, protocol_path, args.timestamp, allocation, args.smoke_run)


if __name__ == "__main__":
    main()
