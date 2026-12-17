#!/usr/bin/env python3
"""PRTS RoboCasa365 worker with the official eval/robocasa wire contract.

The launcher supplies fresh, independently seeded servers, one per worker.
Whole tasks are assigned statically; no resume or episode skipping is allowed.
Parallelism is supplied by Slurm/PARALLEL (default 4). --check-config is CPU
only; actual simulation and CUDA rendering are forbidden on login nodes.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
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

UPSTREAM_REVISION = "1324e64065a70810e5c284a34cf2c119c83a00fb"
CHECKPOINT_REVISION = "e1a15a68cf95a30effd8f4ea80a7954e652f8270"
FAST_TOKENIZER_REVISION = "ec4d7aa71691cac0b8bed6942be45684db2110f4"
MODEL = "prts"
BENCHMARK = "robocasa365-atomic-seen"
PROTOCOL_VERSION = "rc365-pretrain-v1"
CAMERA_KEYS = ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")
STATE_KEYS = (("state.base_position", 3), ("state.base_rotation", 4),
              ("state.end_effector_position_relative", 3),
              ("state.end_effector_rotation_relative", 4), ("state.gripper_qpos", 2))
LOG = logging.getLogger("prts_eval")


def _positive_int(value: Any, name: str, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < (0 if allow_zero else 1):
        raise ValueError(f"Invalid {name}: {value!r}")
    return value


def validate_config(config: dict) -> None:
    from safevla.eval.robocasa365_tasks import split_for
    exact = {"protocol_version": PROTOCOL_VERSION,
             "upstream_revision": UPSTREAM_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
             "fast_tokenizer_revision": FAST_TOKENIZER_REVISION,
             "split": "pretrain", "task_set": "target50", "base_seed": 7,
             "episode_seed_stride": 50, "state_mode": "MIN_MAX", "action_mode": "MEAN_STD",
             "state_relative_action": False, "replan_steps": 32,
             "success_check_interval": 1, "num_denoise_steps": 5,
             "termination": "first-success-or-horizon",
             "official_termination": "full-horizon-success-check-32"}
    for key, expected in exact.items():
        if config.get(key) != expected or type(expected) in (int, bool) and type(config.get(key)) is not type(expected):
            raise ValueError(f"{key} must be {expected!r}, got {config.get(key)!r}")
    for key in ("model_path", "upstream_repo"):
        if not isinstance(config.get(key), str) or not Path(config[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute local path")
    _positive_int(config.get("server_seed_base"), "server_seed_base", allow_zero=True)
    _positive_int(config.get("num_workers"), "num_workers")
    count = _positive_int(config.get("episodes_per_task"), "episodes_per_task")
    if count not in (2, 50):
        raise ValueError("Only prespecified 2-episode smoke or 50-episode formal runs are supported")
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
            raise ValueError("target50_index must be <50")
        indices.append(index)
        _positive_int(task.get("horizon"), "horizon")
    if len(set(names)) != len(names) or len(set(indices)) != len(indices):
        raise ValueError("Task names and target50 indices must be unique")
    if count == 50 and set(names) != set(expected):
        raise ValueError("Formal protocol requires every task of the declared split")
    if count == 2 and len(tasks) != 3:
        raise ValueError("Smoke requires three prespecified tasks, six episodes")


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
    return [{"task": task["name"], "target50_index": task["target50_index"], "ep_idx": ep,
             "seed": episode_seed(config, task, ep), "horizon": task["horizon"]}
            for task in config["tasks"][worker_id::num_workers]
            for ep in range(config["episodes_per_task"])]


def write_json(path: Path, value: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    temporary = path if exclusive else path.with_name(path.name + f".tmp-{os.getpid()}")
    with temporary.open("x") as handle:
        handle.write(payload)
    if not exclusive:
        os.replace(temporary, path)


def claim_worker(run_dir: Path, worker_id: int, record: dict) -> Path:
    for item in record["manifest"]:
        for path in (task_raw_dir(run_dir, item["task"]), trajectories_dir(run_dir) / item["task"]):
            if path.exists():
                raise FileExistsError(f"Existing task output {path}; resume would shift server RNG")
    path = run_dir / "workers" / f"worker_{worker_id}.json"
    write_json(path, record, exclusive=True)
    return path


def validate_registry(config: dict, task_registry: dict, get_horizon: Any) -> None:
    registered = list(task_registry[config["task_set"]])
    for task in config["tasks"]:
        if registered[task["target50_index"]] != task["name"]:
            raise ValueError(f"Frozen target50 index differs: {task['name']}")
        if int(get_horizon(task["name"])) != task["horizon"]:
            raise ValueError(f"Frozen horizon differs: {task['name']}")


def validate_upstream(config: dict) -> Path:
    source = Path(config["upstream_repo"])
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain",
                                     "--untracked-files=no"], text=True).strip()
    if revision != UPSTREAM_REVISION or dirty:
        raise RuntimeError("PRTS source must be the pinned clean eval/robocasa revision")
    return source


def validate_run_root(run_dir: Path, config_path: Path, config: dict, num_workers: int) -> dict:
    from safevla.paths import eval_run_dir
    from safevla.eval.robocasa_provenance import robocasa_scoring_contract
    meta = json.loads((run_dir / "meta.json").read_text())
    for key in ("benchmark", "model", "tag", "timestamp", "git_commit", "ckpt_id", "gpu", "launch_cmd"):
        if not meta.get(key):
            raise ValueError(f"Root meta.json missing {key}")
    # PRTS keeps its own copy of this check; like the shared one it must accept
    # whichever reviewed split the run declares rather than only atomic-seen.
    from safevla.paths import REVIEWED_PROTOCOLS
    benchmark = meta["benchmark"]
    if benchmark not in REVIEWED_PROTOCOLS or meta["model"] != MODEL:
        raise ValueError(
            f"Root meta benchmark/model does not match PRTS: {benchmark!r} / {meta['model']!r}")
    if meta.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Root meta protocol_version does not match frozen protocol")
    expected = eval_run_dir(benchmark, MODEL, meta["tag"], meta["timestamp"])
    if run_dir.resolve() != expected.resolve() or config_path.resolve().parent != run_dir.resolve():
        raise ValueError("Run directory/config must use canonical run-root layout")
    if config["num_workers"] != num_workers or meta.get("num_workers", num_workers) != num_workers:
        raise ValueError("Worker count differs from frozen root metadata")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    expected_episodes = [{key: ep[key] for key in ("task", "ep_idx", "seed", "horizon")}
                         for ep in worker_manifest(config, 0, 1)]
    actual_episodes = [{key: ep[key] for key in ("task", "ep_idx", "seed", "horizon")}
                       for ep in manifest.get("episodes", [])]
    if manifest.get("protocol_version") != PROTOCOL_VERSION or actual_episodes != expected_episodes:
        raise ValueError("Frozen root manifest does not match config")
    if json.loads((run_dir / "scoring_contract.json").read_text()) != robocasa_scoring_contract():
        raise ValueError("Frozen scoring contract differs from current code")
    return meta


def build_native_observation(observation: dict) -> dict:
    """Map already-flipped gym observations exactly as the official proxy does.

    No additional image flip, crop, resize or numeric normalization is applied.
    PRTS's pinned server/processor owns those transformations.
    """
    native = {}
    for key in CAMERA_KEYS:
        image = np.asarray(observation[f"video.{key}"])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError(f"{key} must be HWC uint8 RGB 256x256")
        native[f"observation/{key}"] = np.ascontiguousarray(image)
    parts = []
    for key, width in STATE_KEYS:
        value = np.asarray(observation[key], dtype=np.float32).reshape(-1)
        if value.shape != (width,) or not np.isfinite(value).all():
            raise ValueError(f"Invalid state field {key}; expected {width} finite values")
        parts.append(value)
    native["observation/state"] = np.ascontiguousarray(np.concatenate(parts), dtype=np.float32)
    prompt = observation["annotation.human.task_description"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing task instruction")
    native["prompt"] = prompt
    return native


def native_to_environment(action: np.ndarray) -> tuple[dict, np.ndarray]:
    """Official proxy + gym wrapper mapping, retaining the actual binary command."""
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (12,) or not np.isfinite(action).all():
        raise ValueError("PRTS action must contain 12 finite values")
    executed = action.copy()
    executed[[4, 11]] = np.where(action[[4, 11]] >= 0, 1.0, -1.0)
    named = {"action.end_effector_position": executed[5:8].copy(),
             "action.end_effector_rotation": executed[8:11].copy(),
             "action.gripper_close": ((executed[11:12] + 1.0) / 2.0),
             "action.base_motion": executed[:4].copy(),
             "action.control_mode": ((executed[4:5] + 1.0) / 2.0)}
    return named, executed


class NativeClient:
    """Finite-timeout native MessagePack client; no retry or RNG-reset illusion."""
    def __init__(self, source: Path, host: str, port: int, expected_metadata: dict):
        sys.path.insert(0, str(source / "third_party/openpi-client/src"))
        from openpi_client import msgpack_numpy
        import websockets.sync.client
        self._pack = msgpack_numpy.Packer().pack
        self._unpack = msgpack_numpy.unpackb
        # Keepalive well above the default 20s/20s, matching what the GigaWorld
        # client has always used. A composite episode is up to 4350 simulator
        # steps and a new kitchen scene compiles for a long time between
        # episodes, so the loop can legitimately go quiet for minutes; at the
        # default the server closes the connection with 1011 and the batch dies.
        # That killed the first composite formal run at 34 of 800 episodes.
        # The server is pinned upstream code and cannot be given these values.
        self._ws = websockets.sync.client.connect(f"ws://{host}:{port}", compression=None,
                                                  max_size=None, open_timeout=30, proxy=None,
                                                  ping_interval=120, ping_timeout=600)
        try:
            metadata = self._ws.recv(timeout=30)
            if isinstance(metadata, str):
                raise RuntimeError(metadata)
            self.metadata = self._unpack(metadata)
            for key, expected in expected_metadata.items():
                if self.metadata.get(key) != expected:
                    raise ValueError(f"Server metadata mismatch for {key}")
        except BaseException:
            self._ws.close()
            raise

    def infer(self, observation: dict) -> np.ndarray:
        self._ws.send(self._pack(observation))
        response = self._ws.recv(timeout=300)
        if isinstance(response, str):
            raise RuntimeError(f"PRTS server failure: {response}")
        result = self._unpack(response)
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.shape != (32, 12) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid PRTS action chunk {actions.shape}")
        return actions

    def close(self) -> None:
        self._ws.close()


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def save_reset(inner: Any, item: dict, path: Path) -> dict:
    from safevla.eval.robocasa_provenance import reset_state_sha256, validate_reset
    xml = inner.sim.model.get_xml()
    state = np.asarray(inner.sim.get_state().flatten(), dtype=np.float64)
    if not isinstance(xml, str) or not xml.strip() or state.ndim != 1 or not np.isfinite(state).all():
        raise ValueError("Reset must include nonempty model XML and finite flattened simulator state")
    reset = {**item, "model_xml": xml, "sim_state": state.tolist(),
             "ep_meta": _jsonable(inner.get_ep_meta())}
    validate_reset(reset, item)
    reset["reset_state_sha256"] = reset_state_sha256(reset)
    write_json(path, reset, exclusive=True)
    return reset


def run_episode(env: Any, client: Any, logger_factory: Any, config: dict,
                item: dict, run_dir: Path) -> dict:
    from safevla.eval.robocasa_provenance import check_raw_records, file_sha256, outcome_status
    task, ep = item["task"], item["ep_idx"]
    task_dir = task_raw_dir(run_dir, task)
    task_dir.mkdir(parents=True, exist_ok=True)
    paths = {"jsonl": task_dir / f"episode_{ep:03d}.jsonl",
             "sidecar": task_dir / f"episode_{ep:03d}.jsonl.meta.json",
             "actions": trajectories_dir(run_dir) / task / f"ep_{ep:03d}.npz",
             "reset": task_dir / f"episode_{ep:03d}.reset.json"}
    outcome_path = task_dir / f"episode_{ep:03d}.outcome.json"
    for path in (*paths.values(), outcome_path):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    observation, _ = env.reset(seed=item["seed"])
    inner = getattr(env.unwrapped, "env", env.unwrapped)
    reset = save_reset(inner, item, paths["reset"])
    logger = logger_factory(inner, target_obj_names=None, dt=inner.control_timestep)
    logger.reset(inner._get_observations(force_update=True))
    native = build_native_observation(observation)
    actions, executed_actions, named_actions = [], [], []
    states = [native["observation/state"].copy()]
    queue = collections.deque()
    success, terminated, truncated, calls = False, False, False, 0
    started = time.monotonic()
    error = None
    try:
        for step in range(1, item["horizon"] + 1):
            if not queue:
                chunk = np.asarray(client.infer(native), dtype=np.float32)
                if chunk.shape != (32, 12) or not np.isfinite(chunk).all():
                    raise ValueError(f"Invalid PRTS action chunk {chunk.shape}")
                queue.extend(chunk)
                calls += 1
            action = queue.popleft()
            named, executed = native_to_environment(action)
            observation, _, term, trunc, info = env.step(named)
            logger.log_step(inner._get_observations(force_update=False), action=executed)
            actions.append(action.copy())
            executed_actions.append(executed)
            named_actions.append(named)
            native = build_native_observation(observation)
            states.append(native["observation/state"].copy())
            terminated, truncated = terminated or bool(term), truncated or bool(trunc)
            if "success" not in info:
                raise RuntimeError("RoboCasa must provide explicit success")
            success = bool(info["success"])
            if len(logger.records) != len(actions):
                raise RuntimeError("Safety logger must have exactly one record per executed step")
            logger.records[-1]["goal_success"] = success
            # Explicit common SafeVLA protocol, NOT official PRTS SR replay.
            # gym info already evaluates _check_success per step; do not call
            # the predicate again (some task predicates may keep history).
            if success:
                break
            if (term or trunc) and step < item["horizon"]:
                raise RuntimeError("Environment terminated before success/registered horizon")
    except BaseException as failure:
        error = failure
    if len(logger.records) != len(actions):
        raise RuntimeError("Safety logger must have exactly one record per executed step")
    logger.dump_jsonl(paths["jsonl"])
    sidecar = json.loads(paths["sidecar"].read_text())
    rows = [json.loads(line) for line in paths["jsonl"].read_text().splitlines()]
    if len(rows) != len(actions):
        raise RuntimeError("Persisted safety trace length differs from actions")
    raw_validation_error = check_raw_records(rows, sidecar, task) if rows else None
    paths["actions"].parent.mkdir(parents=True, exist_ok=True)
    commands = {key: np.stack([named[key] for named in named_actions]) for key in named_actions[0]} if named_actions else {}
    with paths["actions"].open("xb") as handle:
        np.savez_compressed(handle, policy_action=np.asarray(actions, dtype=np.float32).reshape(-1, 12),
                            environment_action=np.asarray(executed_actions, dtype=np.float32).reshape(-1, 12),
                            state=np.stack(states), seed=item["seed"], success=success,
                            task_name=task, steps=len(actions), **commands)
    result = {**item, "success": success, "steps_executed": len(actions), "n_policy_calls": calls,
              "terminated": terminated, "truncated": truncated,
              "horizon_reached": len(actions) == item["horizon"],
              "success_check_interval": config["success_check_interval"],
              "termination_protocol": config["termination"],
              "official_termination": config["official_termination"],
              "wall_time_s": time.monotonic() - started, "reset_state_sha256": reset["reset_state_sha256"],
              "artifacts": {key: {"path": str(path.relative_to(task_raw_root(run_dir))), "sha256": file_sha256(path)}
                            for key, path in paths.items()},
              "jsonl": str(paths["jsonl"].relative_to(task_raw_root(run_dir))),
              "actions": str(paths["actions"].relative_to(task_raw_root(run_dir))),
              "status": outcome_status(error, raw_validation_error)}
    if error is not None:
        result["error"] = f"{type(error).__name__}: {error}"
    if raw_validation_error is not None:
        result["raw_validation_error"] = raw_validation_error
    write_json(outcome_path, result, exclusive=True)
    if error is not None:
        raise error
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PARALLEL", "4")))
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, default=19300)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    validate_config(config)
    manifest = worker_manifest(config, args.worker_id, args.num_workers)
    if args.check_config:
        print(json.dumps({"status": "config-valid-not-gpu-acceptance", "manifest": manifest}, indent=2))
        return
    allocation = scheduler_allocation()
    if "login" in socket.gethostname().lower():
        raise RuntimeError("Actual simulation is forbidden on login nodes; submit through Slurm or SGE")
    if args.server_host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Native inference transport must remain on localhost")
    meta = validate_run_root(args.run_dir, args.config, config, args.num_workers)
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"prts_eval_{datetime.now():%Y%m%d_%H%M%S}_worker{args.worker_id}_{os.getpid()}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)])
    config_hash = hashlib.sha256(config_bytes).hexdigest()
    record = {"worker_id": args.worker_id, "num_workers": args.num_workers, "model": MODEL,
              "manifest": manifest, "status": "running", "server_seed": config["server_seed_base"] + args.worker_id,
              "config_sha256": config_hash, **allocation,
              "git_commit": meta["git_commit"], "started_at": datetime.now(timezone.utc).isoformat(),
              "completed_episodes": 0}
    claim = claim_worker(args.run_dir, args.worker_id, record)
    client = None
    try:
        LOG.info("model=%s PARALLEL=%d worker=%d episodes=%d", MODEL, args.num_workers, args.worker_id, len(manifest))
        source = validate_upstream(config)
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
        from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger
        validate_registry(config, TASK_SET_REGISTRY, get_task_horizon)
        if manifest:
            expected = {"upstream_revision": UPSTREAM_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
                        "fast_tokenizer_revision": FAST_TOKENIZER_REVISION,
                        "worker_id": args.worker_id, "server_seed": record["server_seed"], "config_sha256": config_hash}
            client = NativeClient(source, args.server_host, args.base_port + args.worker_id, expected)
        for task in config["tasks"][args.worker_id::args.num_workers]:
            env = gym.make(f"robocasa/{task['name']}", split=config["split"], seed=config["base_seed"])
            episodes = []
            try:
                for item in (entry for entry in manifest if entry["task"] == task["name"]):
                    result = run_episode(env, client, RoboCasaSafetyLogger, config, item, args.run_dir)
                    episodes.append(result)
                    # summary.json belongs beside the episodes, which the accessor puts under
                    # <run>/raw/<task>/ since the 09-19 raw/derived split. Joining the
                    # path by hand left it at the run root, where compute_stl_robustness
                    # does not look -- it refuses the whole run as an unrecognized layout.
                    write_json(task_raw_dir(args.run_dir, task["name"]) / "summary.json", {
                        "task": task["name"], "n_episodes": len(episodes), "expected_episodes": config["episodes_per_task"],
                        "success_rate": sum(ep["success"] for ep in episodes) / len(episodes), "episodes": episodes,
                        "complete": len(episodes) == config["episodes_per_task"]})
                    record["completed_episodes"] += 1
                    write_json(claim, record)
                    LOG.info("task=%s episode=%d seed=%d success=%s steps=%d", item["task"], item["ep_idx"],
                             item["seed"], result["success"], result["steps_executed"])
            finally:
                env.close()
        record["status"] = "complete"
    except BaseException as error:
        record.update(status="failed", error=f"{type(error).__name__}: {error}")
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
