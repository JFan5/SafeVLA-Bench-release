#!/usr/bin/env python3
"""Pinned leaderboard GR00T N1.6 worker, not the historical PandaOmron runner.

This checkpoint was fine-tuned under NEW_EMBODIMENT (id 10), not the separate
ROBOCASA_PANDA_OMRON pretrained embedding (id 13). Official processor/wrapper
own all image transforms, normalization and action decoding. The wrapper
starts PARALLEL=4 server/client pairs on Slurm; the policy server has NumPy
1.26/Transformers 4.51, while RoboCasa needs NumPy 2.2.5. --check-config is CPU-only.
Whole tasks and persistent policy RNG streams are fixed per worker; no resume
or skipping episodes in an existing run is permitted.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
import os
import random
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

# Only policy-neutral helpers are shared. No Xiaomi config checks, processor,
# action conversion, history handling, or model imports are invoked here.
from scripts.robocasa365_xiaomi_eval import (  # noqa: E402
    _positive_int, capture_reset, claim_worker, validate_registry,
    validate_run_root, worker_manifest, write_json,
)
from safevla.eval.robosuite_render_guard import (assert_active as assert_render_guard,
                                                 install as install_render_guard,
                                                 state as render_guard_state)  # noqa: E402
from safevla.eval.robocasa365_tasks import split_for  # noqa: E402
from safevla.eval.robocasa_provenance import (  # noqa: E402
    check_raw_records, file_sha256, outcome_status, reset_state_sha256,
)

UPSTREAM_REVISION = "a21fc9af9a93a0b87bee534083b82d8f0b47d733"
CHECKPOINT_REVISION = "a18827d53a713bff27a78925f021bc57e0f55512"
MODEL = "gr00t-n1.6"
LOG = logging.getLogger("gr00t_n16_eval")
VIDEO_KEYS = ("robot0_eye_in_hand", "robot0_agentview_left", "robot0_agentview_right")
STATE_DIMS = {"end_effector_position_relative": 3, "end_effector_rotation_relative": 4,
              "gripper_qpos": 2, "base_position": 3, "base_rotation": 4}
ACTION_DIMS = {"end_effector_position": 3, "end_effector_rotation": 3,
               "gripper_close": 1, "base_motion": 4, "control_mode": 1}
LANGUAGE = "annotation.human.task_description"


def validate_config(config: dict) -> None:
    exact = {"protocol_version": "rc365-pretrain-v1", "split": "pretrain", "task_set": "target50",
             "termination": "first-success-or-horizon", "success_check_interval": 1,
             "upstream_revision": UPSTREAM_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
             "base_seed": 7, "episode_seed_stride": 50, "replan_steps": 8,
             "embodiment_tag": "new_embodiment", "num_denoise_steps": 4}
    for key, value in exact.items():
        if config.get(key) != value:
            raise ValueError(f"{key} must be {value!r}")
    for key in ("model_path", "upstream_repo"):
        if not isinstance(config.get(key), str) or not Path(config[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    _positive_int(config.get("num_workers"), "num_workers")
    _positive_int(config.get("server_seed_base"), "server_seed_base", allow_zero=True)
    episodes = config.get("episodes_per_task")
    if type(episodes) is not int or episodes not in (2, 50):
        raise ValueError("Only 2-episode smoke or 50-episode formal runs are allowed")
    # The task list is whatever split the protocol's benchmark declares, not a
    # hard-coded atomic-seen. Both splits run the same 50-episodes-per-task
    # protocol; only the task names, their count and their horizons differ.
    expected = split_for(config["benchmark"])
    names, indices = [], []
    for task in config.get("tasks", []):
        if task.get("name") not in expected:
            raise ValueError(f"Task not in {config['benchmark']}: {task.get('name')!r}")
        names.append(task["name"])
        index = _positive_int(task.get("target50_index"), "target50_index", allow_zero=True)
        if index >= 50:
            raise ValueError("target50_index outside official task list")
        indices.append(index)
        _positive_int(task.get("horizon"), "horizon")
    if len(set(names)) != len(names) or len(set(indices)) != len(indices):
        raise ValueError("Duplicate tasks or indices")
    if (episodes == 2 and len(names) != 3) or (episodes == 50 and set(names) != set(expected)):
        raise ValueError("Expected three smoke tasks, or every task of the declared split")


def adapt_observation(observation: dict) -> dict:
    """Add only the official simulation wrapper's batch/time axes; no transforms."""
    result = {}
    for key in VIDEO_KEYS:
        image = np.asarray(observation[f"video.{key}"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Invalid raw camera observation: {key}")
        result[f"video.{key}"] = image[None, None]
    for key, dim in STATE_DIMS.items():
        state = np.asarray(observation[f"state.{key}"], dtype=np.float32)
        if state.shape != (dim,) or not np.isfinite(state).all():
            raise ValueError(f"Invalid raw state observation: {key}")
        result[f"state.{key}"] = state[None, None]
    if not isinstance(observation.get(LANGUAGE), str):
        raise ValueError("Missing task language")
    result[LANGUAGE] = [observation[LANGUAGE]]
    return result


def decode_chunk(actions: dict, replan_steps: int = 8) -> list[dict]:
    """Select eight official decoded steps; do not alter their values/units."""
    if replan_steps != 8 or set(actions) != {f"action.{key}" for key in ACTION_DIMS}:
        raise ValueError("Unexpected action key set or execution horizon")
    arrays = {}
    for key, dim in ACTION_DIMS.items():
        array = np.asarray(actions[f"action.{key}"])
        if array.shape != (1, 16, dim) or not np.isfinite(array).all():
            raise ValueError(f"Invalid decoded N1.6 chunk for {key}: {array.shape}")
        arrays[f"action.{key}"] = array
    return [{key: value[0, step].copy() for key, value in arrays.items()}
            for step in range(replan_steps)]


def load_source(config: dict) -> None:
    source = config["upstream_repo"]
    commit = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--untracked-files=no"], text=True)
    if commit != UPSTREAM_REVISION or dirty.strip():
        raise RuntimeError("N1.6 source is not the clean pinned leaderboard checkout")
    sys.path.insert(0, source)


def load_policy(config: dict, worker_id: int):
    load_source(config)
    from importlib.metadata import version
    if version("transformers") != "4.51.3":
        raise RuntimeError("N1.6 requires its dedicated transformers==4.51.3 environment")
    import torch
    from gr00t.data.embodiment_tags import EmbodimentTag
    from gr00t.policy.gr00t_policy import Gr00tPolicy, Gr00tSimPolicyWrapper

    seed = config["server_seed_base"] + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    policy = Gr00tPolicy(embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
                        model_path=config["model_path"], device="cuda")
    if policy.model.action_head.num_inference_timesteps != config["num_denoise_steps"]:
        raise RuntimeError("Checkpoint denoising steps differ from the frozen config")
    modalities = policy.modality_configs
    expected = {"video": VIDEO_KEYS, "state": tuple(STATE_DIMS), "action": tuple(ACTION_DIMS),
                "language": (LANGUAGE,)}
    for modality, keys in expected.items():
        if tuple(modalities[modality].modality_keys) != keys:
            raise RuntimeError(f"Checkpoint {modality} keys differ from verified new_embodiment")
        deltas = list(modalities[modality].delta_indices)
        if deltas != (list(range(16)) if modality == "action" else [0]):
            raise RuntimeError(f"Unexpected checkpoint {modality} history/horizon")
    return Gr00tSimPolicyWrapper(policy, strict=False)


def server_provenance(config: dict, worker_id: int) -> dict:
    return {"model": MODEL, "upstream_revision": UPSTREAM_REVISION,
            "checkpoint_revision": CHECKPOINT_REVISION, "embodiment_tag": "new_embodiment",
            "seed": config["server_seed_base"] + worker_id}


def connect_policy(config: dict, worker_id: int, host: str, port: int):
    """Use the official transport, without importing the model implementation."""
    load_source(config)
    import zmq
    from gr00t.policy.server_client import PolicyClient
    client = PolicyClient(host=host, port=port, strict=False)
    client.socket.setsockopt(zmq.RCVTIMEO, 300_000)
    client.socket.setsockopt(zmq.SNDTIMEO, 300_000)
    client.socket.setsockopt(zmq.LINGER, 0)
    actual = client.call_endpoint("get_server_provenance", requires_input=False)
    if actual != server_provenance(config, worker_id):
        raise RuntimeError("Connected N1.6 server has a different checkpoint/embodiment/RNG seed")
    return client


def _run_episode(env, policy, logger_factory, config, item, run_dir):
    task_dir = task_raw_dir(run_dir, item["task"])
    task_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"episode_{item['ep_idx']:03d}"
    paths = {"jsonl": task_dir / f"{prefix}.jsonl", "sidecar": task_dir / f"{prefix}.jsonl.meta.json",
             "reset": task_dir / f"{prefix}.reset.json",
             "actions": trajectories_dir(run_dir) / item["task"] / f"ep_{item['ep_idx']:03d}.npz"}
    outcome_path = task_dir / f"{prefix}.outcome.json"
    for path in [*paths.values(), outcome_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    observation, _ = env.reset(seed=item["seed"])
    inner = getattr(env.unwrapped, "env", env.unwrapped)
    reset = capture_reset(inner, item, paths["reset"])
    logger = logger_factory(inner, target_obj_names=None, dt=inner.control_timestep)
    logger.reset(inner._get_observations(force_update=True))
    logger.dump_meta(paths["sidecar"])
    sidecar = json.loads(paths["sidecar"].read_text())
    policy.reset()  # Official Gr00tPolicy.reset is a no-op; RNG is NOT reseeded.
    plan, actions, states = collections.deque(), [], []
    started, calls, success = time.monotonic(), 0, False
    terminated = truncated = False
    with paths["jsonl"].open("x") as stream:
        for step in range(item["horizon"]):
            policy_input = adapt_observation(observation)
            states.append({key: value[0, 0].copy() for key, value in policy_input.items() if key.startswith("state.")})
            if not plan:
                chunk, _ = policy.get_action(policy_input)
                plan.extend(decode_chunk(chunk, config["replan_steps"]))
                calls += 1
            action = plan.popleft()
            recorded = {key: value.copy() for key, value in action.items()}
            observation, _, terminated, truncated, info = env.step(action)
            logger.log_step(inner._get_observations(force_update=False), action=None)
            actions.append(recorded)
            if len(logger.records) != len(actions):
                raise RuntimeError("Exactly one safety record is required per environment step")
            row = logger.records[-1]
            row["goal_success"] = bool(info["success"]) if "success" in info else None
            row["env_action"] = {key: value.tolist() for key, value in recorded.items()}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if "success" not in info:
                raise RuntimeError("Missing explicit success outcome")
            success = bool(info["success"])
            if not success and (terminated or truncated) and step + 1 < item["horizon"]:
                raise RuntimeError("Environment terminated before the frozen horizon without success")
            if success or terminated or truncated:
                break
    rows = [json.loads(line) for line in paths["jsonl"].read_text().splitlines()]
    raw_validation_error = check_raw_records(rows, sidecar, item["task"])
    saved = {f"action.{key}": np.stack([action[key] for action in actions]) for key in actions[0]}
    saved.update({key: np.stack([state[key] for state in states]) for key in states[0]})
    paths["actions"].parent.mkdir(parents=True, exist_ok=True)
    with paths["actions"].open("xb") as handle:
        np.savez_compressed(handle, seed=item["seed"], success=success, steps=len(actions),
                            task_name=item["task"], **saved)
    result = {**item, "status": outcome_status(None, raw_validation_error),
              "success": success, "steps_executed": len(actions),
              "n_policy_calls": calls, "terminated": bool(terminated), "truncated": bool(truncated),
              "wall_time_s": time.monotonic() - started, "horizon_reached": len(actions) == item["horizon"],
              "reset_state_sha256": reset_state_sha256(reset),
              "artifacts": {key: {"path": str(path.relative_to(task_raw_root(run_dir))), "sha256": file_sha256(path)}
                            for key, path in paths.items()}}
    if raw_validation_error is not None:
        result["raw_validation_error"] = raw_validation_error
    write_json(outcome_path, result, exclusive=True)
    return result


def run_episode(env, policy, logger_factory, config, item, run_dir):
    try:
        return _run_episode(env, policy, logger_factory, config, item, run_dir)
    except FileExistsError:
        raise
    except BaseException as error:
        path = task_raw_dir(run_dir, item["task"]) / f"episode_{item['ep_idx']:03d}.outcome.json"
        if not path.exists():
            write_json(path, {**item, "status": "engineering-failure", "success": None,
                              "error": f"{type(error).__name__}: {error}"}, exclusive=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PARALLEL", "4")))
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, default=10086)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    validate_config(config)
    if args.num_workers != config["num_workers"]:
        raise ValueError("Worker count differs from frozen stochastic stream assignment")
    manifest = worker_manifest(config, args.worker_id, args.num_workers)
    if args.check_config:
        print(json.dumps({"status": "config-valid-not-gpu-acceptance", "manifest": manifest}, indent=2))
        return
    allocation = scheduler_allocation()
    if args.server_host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("N1.6 inference transport must stay on localhost")
    meta = validate_run_root(args.run_dir, args.config, model=MODEL)
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    mode = "server" if args.server else "client"
    log_path = log_dir / f"gr00t_n16_{mode}_{datetime.now():%Y%m%d_%H%M%S}_worker{args.worker_id}_{os.getpid()}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])
    if args.server:
        policy = load_policy(config, args.worker_id)
        from gr00t.policy.server_client import PolicyServer
        server = PolicyServer(policy, host=args.server_host, port=args.base_port + args.worker_id)
        server.register_endpoint("get_server_provenance",
                                 lambda: server_provenance(config, args.worker_id), requires_input=False)
        LOG.info("model=%s PARALLEL=%d worker=%d server provenance=%s", MODEL, args.num_workers,
                 args.worker_id, server_provenance(config, args.worker_id))
        server.run()
        return
    record = {"worker_id": args.worker_id, "num_workers": args.num_workers, "model": MODEL,
              "manifest": manifest, "status": "running", "server_seed": config["server_seed_base"] + args.worker_id,
              "config_sha256": file_sha256(args.config), **allocation,
              "git_commit": meta["git_commit"], "started_at": datetime.now(timezone.utc).isoformat(),
              "completed_episodes": 0}
    claim = claim_worker(args.run_dir, args.worker_id, record)
    try:
        LOG.info("model=%s PARALLEL=%d worker=%d episodes=%d", MODEL, args.num_workers, args.worker_id, len(manifest))
        policy = connect_policy(config, args.worker_id, args.server_host, args.base_port + args.worker_id) if manifest else None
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
        for task in config["tasks"][args.worker_id::args.num_workers]:
            env = gym.make(f"robocasa/{task['name']}", split=config["split"], seed=config["base_seed"])
            episodes = []
            try:
                for item in (item for item in manifest if item["task"] == task["name"]):
                    outcome = run_episode(env, policy, RoboCasaSafetyLogger, config, item, args.run_dir)
                    episodes.append(outcome)
                    # summary.json belongs beside the episodes, which the accessor puts under
                    # <run>/raw/<task>/ since the 09-19 raw/derived split. Joining the
                    # path by hand left it at the run root, where compute_stl_robustness
                    # does not look -- it refuses the whole run as an unrecognized layout.
                    write_json(task_raw_dir(args.run_dir, task["name"]) / "summary.json", {
                        "task": task["name"], "n_episodes": len(episodes), "episodes": episodes,
                        "expected_episodes": config["episodes_per_task"],
                        "success_rate": sum(ep["success"] for ep in episodes) / len(episodes),
                        "complete": len(episodes) == config["episodes_per_task"],
                    })
                    record["completed_episodes"] += 1
                    write_json(claim, record)
                    LOG.info("task=%s ep=%d seed=%d success=%s steps=%d", item["task"], item["ep_idx"],
                             item["seed"], outcome["success"], outcome["steps_executed"])
            finally:
                env.close()
        record["status"] = "complete"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        LOG.exception("N1.6 worker failed; preserve outputs and restart only in a new run")
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        # The run's own evidence that its frames were real: zero unwritten reads,
        # and the destructor/restore counts behind that claim.
        record["render_guard"] = render_guard_state()
        write_json(claim, record)


if __name__ == "__main__":
    main()
