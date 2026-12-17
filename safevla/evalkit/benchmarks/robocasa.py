"""RoboCasa365 worker under the frozen pretrain_v1 protocol, one per policy server.

The episode loop is the second-generation one (scripts/robocasa365_gr00t_n16_batch_eval.py):
reset by protocol seed, replayable reset capture, RoboCasaSafetyLogger streamed to jsonl,
first-success-or-horizon, and the same raw/<task>/ and trajectories/<task>/ artifacts, so
compute_stl_robustness and the S4 aggregation read the output unchanged. Tasks are split across
workers as tasks[worker::n] and each worker's server is seeded server_seed_base + worker, as before.

    python -m safevla.evalkit.benchmarks.robocasa --run-dir R --worker-id 0 --num-workers 1 \
        --adapter fake --port 8000 --model-config '{...}'
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from safevla.eval.robocasa_provenance import check_raw_records, file_sha256, outcome_status, reset_state_sha256
from safevla.eval.robosuite_render_guard import assert_active, install, state as render_guard_state
from safevla.evalkit.policy import Policy, load_adapter
from safevla.evalkit.transports import WebsocketClient
from safevla.paths import task_raw_dir, task_raw_root, trajectories_dir
from scripts.robocasa365_xiaomi_eval import capture_reset, claim_worker, validate_registry, worker_manifest, write_json

LOG = logging.getLogger("evalkit.robocasa")
LANGUAGE = "annotation.human.task_description"


def unified_obs(observation: dict, task: str, t: int) -> dict:
    return {"images": {k[len("video."):]: v for k, v in observation.items() if k.startswith("video.")},
            "state": {k[len("state."):]: v for k, v in observation.items() if k.startswith("state.")},
            "instruction": observation[LANGUAGE], "task": task, "t": t}


def _run_episode(env, policy: Policy, logger_factory, item: dict, run_dir: Path) -> dict:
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
    policy.reset()
    actions, states = [], []
    started, success = time.monotonic(), False
    terminated = truncated = False
    with paths["jsonl"].open("x") as stream:
        for step in range(item["horizon"]):
            obs = unified_obs(observation, item["task"], step)
            states.append({f"state.{k}": np.asarray(v).copy() for k, v in obs["state"].items()})
            action = policy.act(lambda: obs)
            if not isinstance(action, dict) or "action.gripper_close" not in action:
                raise ValueError("RoboCasa adapters must return env action dicts with action.gripper_close")
            recorded = {key: np.asarray(value).copy() for key, value in action.items()}
            if not all(np.isfinite(value).all() for value in recorded.values()):
                raise ValueError("Nonfinite env action")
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
    saved = {key: np.stack([action[key] for action in actions]) for key in actions[0]}
    saved.update({key: np.stack([state[key] for state in states]) for key in states[0]})
    paths["actions"].parent.mkdir(parents=True, exist_ok=True)
    with paths["actions"].open("xb") as handle:
        np.savez_compressed(handle, seed=item["seed"], success=success, steps=len(actions),
                            task_name=item["task"], **saved)
    result = {**item, "status": outcome_status(None, raw_validation_error),
              "success": success, "steps_executed": len(actions),
              "n_policy_calls": policy.calls, "terminated": bool(terminated), "truncated": bool(truncated),
              "wall_time_s": time.monotonic() - started, "horizon_reached": len(actions) == item["horizon"],
              "reset_state_sha256": reset_state_sha256(reset),
              "artifacts": {key: {"path": str(path.relative_to(task_raw_root(run_dir))), "sha256": file_sha256(path)}
                            for key, path in paths.items()}}
    if raw_validation_error is not None:
        result["raw_validation_error"] = raw_validation_error
    write_json(outcome_path, result, exclusive=True)
    return result


def run_episode(env, policy, logger_factory, item, run_dir):
    """Never let an infrastructure failure pass for a task failure."""
    policy.calls = 0
    try:
        return _run_episode(env, policy, logger_factory, item, run_dir)
    except FileExistsError:
        raise
    except BaseException as error:
        path = task_raw_dir(run_dir, item["task"]) / f"episode_{item['ep_idx']:03d}.outcome.json"
        if not path.exists():
            write_json(path, {**item, "status": "engineering-failure", "success": None,
                              "error": f"{type(error).__name__}: {error}"}, exclusive=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--worker-id", type=int, required=True)
    ap.add_argument("--num-workers", type=int, required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--model-config", required=True)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s")
    config = json.loads((args.run_dir / "config.json").read_text())
    model_cfg = json.loads(args.model_config)
    manifest = worker_manifest(config, args.worker_id, args.num_workers)
    record = {"worker_id": args.worker_id, "num_workers": args.num_workers, "model": config["model"],
              "manifest": manifest, "status": "running", "server_seed": config["server_seed_base"] + args.worker_id,
              "config_sha256": file_sha256(args.run_dir / "config.json"),
              "started_at": datetime.now(timezone.utc).isoformat(), "completed_episodes": 0}
    claim = claim_worker(args.run_dir, args.worker_id, record)
    transport = None
    try:
        LOG.info("model=%s worker=%d/%d episodes=%d", config["model"], args.worker_id, args.num_workers, len(manifest))
        # robosuite 5ce6643's MjRenderContext.__del__ can free the live framebuffer; guard before any GL context.
        LOG.info("render guard: %s", install())
        assert_active()
        import gymnasium as gym
        import robocasa  # noqa: F401
        from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger
        validate_registry(config, TASK_SET_REGISTRY, get_task_horizon)
        transport = WebsocketClient(args.port)
        policy = Policy(load_adapter(args.adapter).Client(model_cfg, config["benchmark"]), transport,
                        model_cfg["execute_steps"])
        for task in config["tasks"][args.worker_id::args.num_workers]:
            env = gym.make(f"robocasa/{task['name']}", split=config["split"], seed=config["base_seed"])
            episodes = []
            try:
                for item in (item for item in manifest if item["task"] == task["name"]):
                    episodes.append(run_episode(env, policy, RoboCasaSafetyLogger, item, args.run_dir))
                    write_json(task_raw_dir(args.run_dir, task["name"]) / "summary.json", {
                        "task": task["name"], "n_episodes": len(episodes),
                        "expected_episodes": config["episodes_per_task"],
                        "success_rate": sum(ep["success"] for ep in episodes) / len(episodes),
                        "episodes": episodes, "complete": len(episodes) == config["episodes_per_task"]})
                    record["completed_episodes"] += 1
                    write_json(claim, record)
                    LOG.info("task=%s episode=%d seed=%d success=%s steps=%d", item["task"], item["ep_idx"],
                             item["seed"], episodes[-1]["success"], episodes[-1]["steps_executed"])
            finally:
                env.close()
        record["status"] = "complete"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        LOG.exception("worker failed; outputs kept, rerun into a new run directory")
        raise
    finally:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record["render_guard"] = render_guard_state()
        write_json(claim, record)
        if transport is not None:
            transport.close()


if __name__ == "__main__":
    main()
