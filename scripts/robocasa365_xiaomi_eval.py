#!/usr/bin/env python3
"""Static Xiaomi RoboCasa365 worker, using pinned official preprocessing.

The Slurm wrapper starts one fresh BF16/FA2 server per worker, with
MIBOT_SERVER_SEED=server_seed_base+worker_id. Whole tasks are assigned by
config order [worker_id::num_workers]. No episode skipping/resume is allowed:
the official checkpoint consumes a persistent stochastic server RNG stream.
An interrupted worker requires a NEW run and fresh servers, preserving the
failed run. Parallelism is provided by the wrapper (default PARALLEL=4), not
by CUDA operations on the login node. --check-config is CPU/read-only.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import logging
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safevla.paths import task_raw_dir, task_raw_root, trajectories_dir  # noqa: E402
from safevla.eval.cluster_allocation import scheduler_allocation
from safevla.eval.robosuite_render_guard import (assert_active as assert_render_guard,
                                                 install as install_render_guard,
                                                 state as render_guard_state)

UPSTREAM_REVISION = "cfcab04e662514644d62a4f3cfcce97ce83b90b2"
CHECKPOINT_REVISION = "3a6d0293bfa90759d34a7fc48c2c62413cd7bcf4"
MODEL = "xiaomi-robotics-1"
BENCHMARK = "robocasa365-atomic-seen"
LOG = logging.getLogger("xiaomi_eval")


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < (0 if allow_zero else 1):
        raise ValueError(f"invalid {name}: {value}")
    return value


def validate_config(config: dict) -> None:
    """Validate the frozen official-inference protocol without GPU imports."""
    from safevla.eval.robocasa365_tasks import split_for

    exact = {
        "protocol_version": "rc365-pretrain-v1",
        "termination": "first-success-or-horizon",
        "success_check_interval": 1,
        "upstream_revision": UPSTREAM_REVISION,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "split": "pretrain", "task_set": "target50", "base_seed": 7,
        "episode_seed_stride": 50, "obs_history": 4, "obs_interval": 2,
        "replan_steps": 16, "crop_ratio": 0.95, "num_denoise_steps": 5,
    }
    for name, expected in exact.items():
        if config.get(name) != expected:
            raise ValueError(f"{name} must be {expected!r}, got {config.get(name)!r}")
    for key in ("model_path", "upstream_repo"):
        if not isinstance(config.get(key), str) or not Path(config[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute local path")
    _positive_int(config.get("server_seed_base"), "server_seed_base", allow_zero=True)
    _positive_int(config.get("num_workers"), "num_workers")
    episodes = _positive_int(config.get("episodes_per_task"), "episodes_per_task")
    if episodes not in (2, 50):
        raise ValueError("Only the prespecified 2-episode smoke or 50-episode formal protocol is supported")
    tasks = config.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("tasks must be a nonempty list")
    # The task list is whatever split the protocol's benchmark declares, not a
    # hard-coded atomic-seen. Both splits run the same 50-episodes-per-task
    # protocol; only the task names, their count and their horizons differ.
    expected = split_for(config["benchmark"])
    names, indices = [], []
    for task in tasks:
        if not isinstance(task, dict) or task.get("name") not in expected:
            raise ValueError(f"Task not in {config['benchmark']}: {task}")
        names.append(task["name"])
        index = _positive_int(task.get("target50_index"), "target50_index", allow_zero=True)
        if index >= 50:
            raise ValueError("target50_index must be < 50")
        indices.append(index)
        _positive_int(task.get("horizon"), "horizon")
    if len(set(names)) != len(names) or len(set(indices)) != len(indices):
        raise ValueError("Task names and target50 indices must be unique")
    if episodes == 50 and set(names) != set(expected):
        raise ValueError("Formal protocol requires every task of the declared split")
    if episodes == 2 and len(tasks) != 3:
        raise ValueError("Smoke protocol requires three prespecified tasks (six episodes)")


def episode_seed(config: dict, task: dict, episode: int) -> int:
    _positive_int(episode, "episode", allow_zero=True)
    if episode >= config["episodes_per_task"]:
        raise ValueError("episode exceeds frozen manifest")
    return config["base_seed"] + task["target50_index"] * config["episode_seed_stride"] + episode


def worker_manifest(config: dict, worker_id: int, num_workers: int) -> list[dict]:
    _positive_int(num_workers, "num_workers")
    _positive_int(worker_id, "worker_id", allow_zero=True)
    if worker_id >= num_workers:
        raise ValueError("worker_id must be less than num_workers")
    return [
        {"task": task["name"], "target50_index": task["target50_index"],
         "ep_idx": ep, "seed": episode_seed(config, task, ep), "horizon": task["horizon"]}
        for task in config["tasks"][worker_id::num_workers]
        for ep in range(config["episodes_per_task"])
    ]


def write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    """Atomically update owned summaries; initial claims/outcomes are exclusive."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if exclusive:
        with path.open("x") as handle:
            handle.write(payload)
    else:
        temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
        with temporary.open("x") as handle:
            handle.write(payload)
        os.replace(temporary, path)


def claim_worker(run_dir: Path, worker_id: int, record: dict) -> Path:
    """Fail closed on all restarts, even when a previous worker completed."""
    path = run_dir / "workers" / f"worker_{worker_id}.json"
    for item in record["manifest"]:
        if task_raw_dir(run_dir, item["task"]).exists():
            raise FileExistsError(f"Existing task output {item['task']}; resume would shift server RNG")
        if (trajectories_dir(run_dir) / item["task"]).exists():
            raise FileExistsError(f"Existing trajectory output for {item['task']}; use a new run")
    write_json(path, record, exclusive=True)
    return path


def validate_registry(config: dict, task_registry: dict, get_horizon: Any) -> None:
    official_tasks = list(task_registry[config["task_set"]])
    for task in config["tasks"]:
        if official_tasks[task["target50_index"]] != task["name"]:
            raise ValueError(f"Frozen target50 index differs from installed RoboCasa: {task['name']}")
        if int(get_horizon(task["name"])) != task["horizon"]:
            raise ValueError(f"Frozen horizon differs from installed RoboCasa: {task['name']}")


def load_upstream(config: dict) -> Any:
    """Import the pinned official helpers; do not duplicate their transforms."""
    source = Path(config["upstream_repo"])
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True)
    if revision != UPSTREAM_REVISION or dirty.strip():
        raise RuntimeError("Official Xiaomi checkout is not the pinned, clean revision")
    from importlib.metadata import version
    if version("transformers") != "4.57.1":
        raise RuntimeError("Official Xiaomi client requires transformers==4.57.1")
    spec = importlib.util.spec_from_file_location("safevla_pinned_xiaomi_entry", source / "eval_robocasa365" / "entry.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_run_root(run_dir: Path, config_path: Path, *, model: str = MODEL) -> dict:
    from safevla.paths import eval_run_dir
    from safevla.eval.robocasa_provenance import file_sha256, robocasa_scoring_contract
    meta = json.loads((run_dir / "meta.json").read_text())
    for key in ("benchmark", "model", "tag", "timestamp", "git_commit", "ckpt_id", "gpu", "launch_cmd"):
        if not meta.get(key):
            raise ValueError(f"Root meta.json missing {key}")
    # The run says which split it is; check that it is a reviewed one rather than
    # that it is atomic-seen. Every runner shares this helper, so pinning
    # BENCHMARK here refused every composite run before its first episode.
    from safevla.paths import REVIEWED_PROTOCOLS
    benchmark = meta["benchmark"]
    if benchmark not in REVIEWED_PROTOCOLS or meta["model"] != model:
        raise ValueError(
            f"Root meta benchmark/model does not match the requested worker: "
            f"{benchmark!r} / {meta['model']!r}")
    expected = eval_run_dir(benchmark, model, meta["tag"], meta["timestamp"])
    if run_dir.resolve() != expected.resolve():
        raise ValueError(f"Noncanonical run directory; expected {expected}")
    if config_path.resolve().parent != run_dir.resolve():
        raise ValueError("Frozen config must be stored in the run root")
    if meta.get("protocol_version") != "rc365-pretrain-v1":
        raise ValueError("Missing current protocol version in root metadata")
    if meta.get("config_sha256") != file_sha256(config_path):
        raise ValueError("Frozen config hash differs from root metadata")
    if json.loads((run_dir / "scoring_contract.json").read_text()) != robocasa_scoring_contract():
        raise ValueError("Frozen scoring contract differs from executing code")
    config = json.loads(config_path.read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    expected = worker_manifest(config, 0, 1)
    fields = ("task", "ep_idx", "seed", "horizon")
    expected = [{key: item[key] for key in fields} for item in expected]
    actual = [{key: item[key] for key in fields} for item in manifest.get("episodes", [])]
    if manifest.get("protocol_version") != config["protocol_version"] or actual != expected:
        raise ValueError("Root manifest differs from frozen ordered config")
    return meta


def _check_sidecar(path: Path) -> dict:
    meta = json.loads(path.read_text())
    required = {"schema_version", "task_class", "target_obj_names_new", "geom_id_to_kind",
                "geom_id_to_name", "initial_contact_pairs", "initial_obj_poses", "dt"}
    if not required <= meta.keys() or not meta["geom_id_to_kind"] or float(meta["dt"]) <= 0:
        raise RuntimeError(f"Missing/incomplete raw signal sidecar: {path}")
    return meta


def capture_reset(inner: Any, item: dict, path: Path) -> dict:
    """Save a replayable reset, not merely a seed whose simulator may change."""
    model_xml = inner.sim.model.get_xml()
    sim_state = np.asarray(inner.sim.get_state().flatten(), dtype=np.float64)
    ep_meta = inner.get_ep_meta()
    if not isinstance(model_xml, str) or not model_xml.strip():
        raise RuntimeError("Reset has no replayable model XML")
    if sim_state.ndim != 1 or sim_state.size == 0 or not np.isfinite(sim_state).all():
        raise RuntimeError("Reset simulator state is empty or nonfinite")
    if not isinstance(ep_meta, dict):
        raise RuntimeError("Reset episode metadata must be a dictionary")

    def numpy_json(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Unsupported reset metadata value: {type(value).__name__}")

    ep_meta = json.loads(json.dumps(ep_meta, default=numpy_json, allow_nan=False))
    reset = {"task": item["task"], "ep_idx": item["ep_idx"], "seed": item["seed"],
             "model_xml": model_xml, "sim_state": sim_state.tolist(), "ep_meta": ep_meta}
    from safevla.eval.robocasa_provenance import validate_reset
    validate_reset(reset, item)
    write_json(path, reset, exclusive=True)
    return reset


def _run_episode(env: Any, client: Any, upstream: Any, logger_factory: Any,
                 convert_action: Any, config: dict, item: dict, run_dir: Path) -> dict:
    """Execute and strictly persist one actual episode, including failures."""
    task, ep = item["task"], item["ep_idx"]
    task_dir = task_raw_dir(run_dir, task)
    task_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = task_dir / f"episode_{ep:03d}.jsonl"
    sidecar_path = jsonl_path.with_suffix(".jsonl.meta.json")
    outcome_path = task_dir / f"episode_{ep:03d}.outcome.json"
    reset_path = task_dir / f"episode_{ep:03d}.reset.json"
    npz_path = trajectories_dir(run_dir) / task / f"ep_{ep:03d}.npz"
    for path in (jsonl_path, sidecar_path, outcome_path, reset_path, npz_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    observation, _ = upstream.reset_env(env, item["seed"])
    inner = getattr(env.unwrapped, "env", env.unwrapped)
    reset = capture_reset(inner, item, reset_path)
    logger = logger_factory(inner, target_obj_names=None, dt=inner.control_timestep)
    logger.reset(inner._get_observations(force_update=True))
    logger.dump_meta(sidecar_path)
    sidecar = _check_sidecar(sidecar_path)
    instruction = observation["annotation.human.task_description"]
    queue_length = (config["obs_history"] - 1) * config["obs_interval"] + 1
    image_queues = {key: collections.deque(maxlen=queue_length) for key in upstream.CAMERA_KEYS}
    state_queue = collections.deque(maxlen=queue_length)

    def append_observation(obs: dict) -> None:
        for key, image in upstream.collect_images(obs).items():
            image_queues[key].append(image)
        state = upstream.observation_to_state(obs)
        if np.asarray(state).shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Official state must be a finite 14D vector")
        state_queue.append(state)

    append_observation(observation)
    plan = collections.deque()
    actions, states, converted_actions = [], [state_queue[-1].copy()], []
    success, terminated, truncated, calls = False, False, False, 0
    started = time.monotonic()
    try:
        with jsonl_path.open("x") as raw_stream:
            for _ in range(item["horizon"]):
                if not plan:
                    state_history = upstream.sample_history(state_queue, config["obs_history"], config["obs_interval"])
                    images = {key: upstream.sample_history(queue, config["obs_history"], config["obs_interval"])
                              for key, queue in image_queues.items()}
                    chunk = np.asarray(client.infer(state_history, images, instruction), dtype=np.float32)
                    if chunk.ndim != 2 or chunk.shape != (16, 12) or not np.isfinite(chunk).all():
                        raise ValueError(f"Invalid official decoded action chunk: {chunk.shape}")
                    plan.extend(chunk[:config["replan_steps"]])
                    calls += 1
                action = np.asarray(plan.popleft(), dtype=np.float32)
                converted = convert_action(action)
                if not isinstance(converted, dict) or "action.gripper_close" not in converted:
                    raise ValueError("Official convert_action must expose action.gripper_close")
                if not all(np.isfinite(np.asarray(value)).all() for value in converted.values()):
                    raise ValueError("Nonfinite converted action")
                recorded_action = {key: np.asarray(value).copy() for key, value in converted.items()}
                observation, _, terminated, truncated, info = env.step(converted)
                logger.log_step(inner._get_observations(force_update=False), action=action)
                actions.append(action.copy())
                converted_actions.append(recorded_action)
                if len(logger.records) != len(actions):
                    raise RuntimeError("Safety logger must have exactly one record per executed environment step")
                # Preserve executed actions and raw signals even if a later RPC fails.
                row = logger.records[-1]
                row["policy_action"] = action.tolist()
                row["env_action"] = {key: value.tolist() for key, value in recorded_action.items()}
                row["goal_success"] = bool(info["success"]) if "success" in info else None
                raw_stream.write(json.dumps(row, allow_nan=False) + "\n")
                raw_stream.flush()
                append_observation(observation)
                states.append(state_queue[-1].copy())
                if "success" not in info:
                    raise RuntimeError("RoboCasa did not provide an explicit success outcome")
                success = bool(info["success"])
                if not success and (terminated or truncated) and len(actions) < item["horizon"]:
                    raise RuntimeError("Environment terminated before the frozen horizon without success")
                if success or terminated or truncated:
                    break
    except BaseException as error:
        write_json(outcome_path, {**item, "status": "engineering-failure",
                                 "error": f"{type(error).__name__}: {error}",
                                 "steps_executed": len(actions), "n_policy_calls": calls,
                                 "success": None, "partial_raw_retained": jsonl_path.exists()}, exclusive=True)
        raise
    if len(logger.records) != len(actions) or not actions:
        raise RuntimeError("Safety logger must have exactly one record per executed environment step")
    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    raw_keys = {"t", "obj_poses", "contacts_filtered", "gripper_qpos"}
    if len(rows) != len(actions) or any(not raw_keys <= row.keys() for row in rows):
        raise RuntimeError("Persisted raw safety trace is incomplete")
    from safevla.eval.robocasa_provenance import (check_raw_records, file_sha256, outcome_status,
                                                  reset_state_sha256)
    raw_validation_error = check_raw_records(rows, sidecar, task)
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    saved = {f"action.{key}": np.stack([action[key] for action in converted_actions])
             for key in converted_actions[0]}
    with npz_path.open("xb") as handle:
        np.savez_compressed(handle, policy_action=np.stack(actions), state=np.stack(states),
                            seed=item["seed"], success=success, task_name=task,
                            steps=len(actions), **saved)
    with np.load(npz_path, allow_pickle=False) as saved_npz:
        if len(saved_npz["policy_action"]) != len(rows):
            raise RuntimeError("Persisted actions and safety trace length differ")
    result = {**item, "success": success, "steps_executed": len(actions),
              "n_policy_calls": calls, "terminated": bool(terminated), "truncated": bool(truncated),
              "horizon_reached": len(actions) == item["horizon"],
              "wall_time_s": time.monotonic() - started,
              "jsonl": str(jsonl_path.relative_to(task_raw_root(run_dir))),
              "actions": str(npz_path.relative_to(task_raw_root(run_dir))),
              "status": outcome_status(None, raw_validation_error),
              "reset_state_sha256": reset_state_sha256(reset),
              "artifacts": {
                  key: {"path": str(path.relative_to(task_raw_root(run_dir))), "sha256": file_sha256(path)}
                  for key, path in {"jsonl": jsonl_path, "sidecar": sidecar_path,
                                    "actions": npz_path, "reset": reset_path}.items()
              }}
    if raw_validation_error is not None:
        result["raw_validation_error"] = raw_validation_error
    write_json(outcome_path, result, exclusive=True)
    return result


def run_episode(env: Any, client: Any, upstream: Any, logger_factory: Any,
                convert_action: Any, config: dict, item: dict, run_dir: Path) -> dict:
    """Never mistake an infrastructure/signal failure for task failure or safety."""
    try:
        return _run_episode(env, client, upstream, logger_factory, convert_action, config, item, run_dir)
    except FileExistsError:
        raise  # No mutation at all when an old artifact caused refusal.
    except BaseException as error:
        outcome = task_raw_dir(run_dir, item["task"]) / f"episode_{item['ep_idx']:03d}.outcome.json"
        if not outcome.exists():
            write_json(outcome, {**item, "status": "engineering-failure", "success": None,
                                 "error": f"{type(error).__name__}: {error}"}, exclusive=True)
        raise


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PARALLEL", "4")))
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, default=10086)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    validate_config(config)
    if args.num_workers != config["num_workers"]:
        raise ValueError("Worker count differs from frozen config; this would change stochastic stream assignment")
    manifest = worker_manifest(config, args.worker_id, args.num_workers)
    if args.check_config:
        print(json.dumps({"status": "config-valid-not-gpu-acceptance", "manifest": manifest}, indent=2))
        return
    allocation = scheduler_allocation()
    if args.server_host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Pickle inference transport must remain on localhost")
    meta = validate_run_root(args.run_dir, args.config)
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"xiaomi_eval_{datetime.now():%Y%m%d_%H%M%S}_worker{args.worker_id}_{os.getpid()}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)])
    record = {"worker_id": args.worker_id, "num_workers": args.num_workers,
              "model": MODEL, "manifest": manifest, "status": "running",
              "server_seed": config["server_seed_base"] + args.worker_id,
              "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
              **allocation, "git_commit": meta["git_commit"],
              "started_at": datetime.now(timezone.utc).isoformat(), "completed_episodes": 0}
    claim = claim_worker(args.run_dir, args.worker_id, record)
    client = None
    try:
        LOG.info("model=%s PARALLEL=%d worker=%d episodes=%d", MODEL, args.num_workers, args.worker_id, len(manifest))
        upstream = load_upstream(config)
        # Fix robosuite 5ce6643's MjRenderContext.__del__ before any env/GL context exists:
        # a stale destructor otherwise deletes the LIVE offscreen framebuffer and the policy
        # silently receives uninitialised frames.
        LOG.info("render guard: %s", install_render_guard())
        # Fail closed: a run whose frames were never guarded must not look like one that was.
        assert_render_guard()
        import gymnasium as gym
        import robocasa  # noqa: F401
        from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from robocasa.utils.env_utils import convert_action
        from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger
        validate_registry(config, TASK_SET_REGISTRY, get_task_horizon)
        port = args.base_port + args.worker_id
        if manifest:
            # The wrapper waits for a fresh server; fail promptly if it is absent.
            with socket.create_connection((args.server_host, port), timeout=10):
                pass
            client = upstream.EvalClient(config["model_path"], args.server_host, port, "robocasa365", config["crop_ratio"])
            client.client.client_socket.settimeout(300)
        for task in config["tasks"][args.worker_id::args.num_workers]:
            env = gym.make(f"robocasa/{task['name']}", split=config["split"], seed=config["base_seed"])
            episodes = []
            try:
                for item in (item for item in manifest if item["task"] == task["name"]):
                    result = run_episode(env, client, upstream, RoboCasaSafetyLogger, convert_action,
                                         config, item, args.run_dir)
                    episodes.append(result)
                    # summary.json belongs beside the episodes, which the accessor puts under
                    # <run>/raw/<task>/ since the 09-19 raw/derived split. Joining the
                    # path by hand left it at the run root, where compute_stl_robustness
                    # does not look -- it refuses the whole run as an unrecognized layout.
                    write_json(task_raw_dir(args.run_dir, task["name"]) / "summary.json", {
                        "task": task["name"], "n_episodes": len(episodes),
                        "expected_episodes": config["episodes_per_task"],
                        "success_rate": sum(ep["success"] for ep in episodes) / len(episodes),
                        "episodes": episodes, "complete": len(episodes) == config["episodes_per_task"],
                    })
                    record["completed_episodes"] += 1
                    write_json(claim, record)
                    LOG.info("task=%s episode=%d seed=%d success=%s steps=%d", item["task"], item["ep_idx"],
                             item["seed"], result["success"], result["steps_executed"])
            finally:
                env.close()
        record["status"] = "complete"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        LOG.exception("Worker failed; preserve outputs and restart only in a new run with fresh servers")
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        # The run's own evidence that its frames were real: zero unwritten reads,
        # and the destructor/restore counts behind that claim.
        record["render_guard"] = render_guard_state()
        write_json(claim, record)
        if client is not None:
            client.close()


if __name__ == "__main__":
    main()
