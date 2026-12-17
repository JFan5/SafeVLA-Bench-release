#!/usr/bin/env python3
"""CPU-only, fail-closed verification of an explicit RoboCasa365 batch.

Never discovers/merges arbitrary historical runs. Only a complete formal
18x50 run with current hashes and replayed finite default scores enters the
returned aggregation allowlist. --allow-smoke verifies six diagnostic
episodes but never grants paper aggregation eligibility. --raw-only is a
pre-scoring gate, not evidence of completed evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safevla.paths import REVIEWED_PROTOCOLS, protocol_path  # noqa: E402
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safevla.paths import stl_robustness_path, task_raw_root  # noqa: E402
from safevla.eval.robocasa365_tasks import ALL_TASKS
from safevla.eval.robocasa_provenance import (
    BENCHMARK, PROTOCOL_VERSION, default_spec_keys, file_sha256,
    reset_state_sha256, robocasa_scoring_contract, validate_raw_records,
    validate_reset,
)
from safevla.stl.vsi import per_episode_vsi


def _read(path: Path):
    def reject(value):
        raise ValueError(f"nonfinite JSON constant {value}: {path}")
    return json.loads(path.read_text(), parse_constant=reject)


def _identity(item):
    for key in ("ep_idx", "seed", "horizon"):
        if type(item.get(key)) is not int or item[key] < (1 if key == "horizon" else 0):
            raise ValueError(f"invalid episode identity {key}")
    # Any leaderboard task, not only atomic-seen. That the task belongs to *this*
    # run's split is already settled twice over -- validate_config refuses a
    # foreign task at launch, and the manifest is compared against the frozen
    # ordered config below.
    if item.get("task") not in ALL_TASKS:
        raise ValueError(f"unknown RoboCasa-365 task: {item.get('task')!r}")
    return item["task"], item["ep_idx"], item["seed"], item["horizon"]


def _source(run: Path, record: dict, expected: Path, sources: dict, resolved: dict) -> Path:
    if set(record) != {"path", "sha256"}:
        raise ValueError("artifact record requires exactly path and sha256")
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("artifact path escapes run")
    path = (run / relative).resolve()
    if not path.is_relative_to(run) or path != expected.resolve():
        raise ValueError("artifact path differs from canonical episode layout")
    if not path.is_file() or not path.stat().st_size:
        raise ValueError(f"missing or empty artifact: {path}")
    digest = file_sha256(path)
    if digest != record["sha256"]:
        raise ValueError(f"artifact hash mismatch: {path}")
    sources[str(path.relative_to(run))] = digest
    resolved[str(path.relative_to(run))] = path
    return path


def _computer():
    spec = importlib.util.spec_from_file_location("_rc365_verifier_stl", ROOT / "scripts/compute_stl_robustness.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_batch(run_dir: Path, *, allow_smoke: bool = False, require_scores: bool = True) -> dict:
    run = Path(run_dir).resolve()
    raw = task_raw_root(run)   # raw/ once migrated; the run root for legacy flat runs
    sources = {}               # logical name (relative to the run / raw root) -> sha256
    resolved = {}              # logical name -> actual file

    def read_source(relative, base=None):
        path = (base or run) / relative
        value = _read(path)
        sources[relative] = file_sha256(path)
        resolved[relative] = path
        return value

    meta = read_source("meta.json")
    if meta.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("wrong protocol version")
    if meta.get("benchmark") not in REVIEWED_PROTOCOLS:
        raise ValueError(f"benchmark {meta.get('benchmark')!r} has no reviewed protocol")
    for key in ("model", "tag", "timestamp", "git_commit", "ckpt_id", "gpu", "launch_cmd"):
        if not meta.get(key):
            raise ValueError(f"missing run metadata: {key}")
    config = read_source("config.json")
    # Check the run against the protocol its own benchmark names, not against
    # pretrain_v1.json unconditionally -- a composite-seen run is reviewed
    # against composite_seen_v1.json and would otherwise fail here for being
    # what it is.
    reviewed = protocol_path(meta["benchmark"])
    protocol = _read(reviewed)
    if meta.get("config_sha256") != sources["config.json"]:
        raise ValueError("frozen config hash differs")
    if meta.get("protocol_source_sha256") != file_sha256(reviewed):
        raise ValueError("reviewed protocol source changed")
    selected = protocol["models"].get(meta["model"])
    if selected is None or config.get("model") != meta["model"]:
        raise ValueError("unknown or mismatched model")
    if any(config.get(key) != value for key, value in selected.items()):
        raise ValueError("model inference/checkpoint settings differ from frozen protocol")
    if config.get("split") != "pretrain" or config.get("termination") != "first-success-or-horizon" or config.get("success_check_interval") != 1:
        raise ValueError("wrong split/termination/success-check protocol")
    current_contract = robocasa_scoring_contract()
    if read_source("scoring_contract.json") != current_contract:
        raise ValueError("measurement/scoring source changed after run launch")
    inference_sources = meta.get("inference_source_sha256", {})
    required_inference = set(current_contract["source_sha256"]) | {
        config["runner"], "safevla/paths.py", "scripts/launch_robocasa365_batch.py",
        "scripts/verify_robocasa365_batch.py", "safevla/eval/cluster_allocation.py"}
    if meta["model"] in ("gr00t-n1.6", "worlddreamer"):
        required_inference.add("scripts/robocasa365_xiaomi_eval.py")
    if config.get("worker_execution") == "sge-array":
        required_inference.add("scripts/launch_robocasa365_array.py")
    server = {"prts": "scripts/serve_prts_robocasa.py"}.get(meta["model"])
    if server:
        required_inference.add(server)
    if not required_inference <= set(inference_sources):
        raise ValueError("missing inference source hashes")
    for relative, digest in inference_sources.items():
        path = (ROOT / relative).resolve()
        if Path(relative).is_absolute() or ".." in Path(relative).parts or not path.is_relative_to(ROOT):
            raise ValueError("invalid inference source path")
        if file_sha256(path) != digest:
            raise ValueError(f"inference source changed: {relative}")
    manifest = read_source("manifest.json")
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("manifest protocol mismatch")
    episodes = manifest.get("episodes", [])
    identities = [_identity(item) for item in episodes]
    if not identities or len(set(identities)) != len(identities):
        raise ValueError("empty/duplicate episode manifest")
    if len({(item[0], item[1]) for item in identities}) != len(identities):
        raise ValueError("duplicate task/episode index")
    tasks = config.get("tasks", [])
    if len({task["name"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate config task")
    frozen_tasks = {task["name"]: task for task in protocol["tasks"]}
    if any(task != frozen_tasks.get(task.get("name")) for task in tasks):
        raise ValueError("task index/horizon differs from pinned upstream protocol")
    formal = config.get("episodes_per_task") == 50
    if formal:
        if tasks != protocol["tasks"]:
            raise ValueError("formal protocol requires all 18 atomic-seen tasks")
    elif not allow_smoke or config.get("episodes_per_task") != 2 or len(tasks) != 3:
        raise ValueError("not a complete formal run (or explicitly permitted six-episode smoke)")
    elif [task["name"] for task in tasks] != protocol["smoke_tasks"]:
        raise ValueError("smoke tasks differ from prespecified inspection set")
    if config.get("base_seed") != 7 or config.get("episode_seed_stride") != 50:
        raise ValueError("wrong frozen common reset seed convention")
    expected = [(task["name"], ep, 7 + 50 * task["target50_index"] + ep, task["horizon"])
                for task in tasks for ep in range(config["episodes_per_task"])]
    if identities != expected:
        raise ValueError("manifest differs from frozen task/seed/horizon sequence")
    workers = sorted((run / "workers").glob("worker_*.json"))
    if not workers:
        raise ValueError("missing worker execution records")
    worker_ids, covered = set(), []
    worker_count = protocol["formal_workers" if formal else "smoke_workers"]
    for path in workers:
        worker = read_source(str(path.relative_to(run)))
        if worker.get("status") != "complete" or worker.get("config_sha256") != sources["config.json"]:
            raise ValueError("worker incomplete or config changed")
        if worker.get("worker_id") in worker_ids:
            raise ValueError("duplicate worker id")
        worker_id = worker.get("worker_id")
        if type(worker_id) is not int or not 0 <= worker_id < worker_count or worker.get("num_workers") != worker_count:
            raise ValueError("worker assignment/count differs from frozen protocol")
        if config.get("worker_execution") == "sge-array":
            if (worker.get("scheduler") != "sge" or worker.get("scheduler_job_id") != meta.get("scheduler_job_id")
                    or worker.get("sge_task_id") != str(worker_id + 1)):
                raise ValueError("array worker scheduler identity differs from its frozen shard")
        expected_worker = [(task["name"], ep, 7 + 50 * task["target50_index"] + ep, task["horizon"])
                           for task in tasks[worker_id::worker_count]
                           for ep in range(config["episodes_per_task"])]
        if [_identity(item) for item in worker.get("manifest", [])] != expected_worker:
            raise ValueError("worker task ordering differs from frozen server RNG schedule")
        if worker.get("server_seed") != protocol["server_seed_base"] + worker_id:
            raise ValueError("worker server RNG seed differs")
        worker_ids.add(worker.get("worker_id"))
        covered.extend(_identity(item) for item in worker.get("manifest", []))
        if worker.get("completed_episodes") != len(worker.get("manifest", [])):
            raise ValueError("worker episode count differs")
    if Counter(covered) != Counter(identities):
        raise ValueError("worker assignment does not cover exact frozen manifest")
    if worker_ids != set(range(worker_count)):
        raise ValueError("missing worker execution record")
    computer = _computer()
    stl = read_source("stl_robustness.json", base=stl_robustness_path(run).parent) if require_scores else None
    stored_episodes = {}
    if stl is not None:
        for task, block in stl.get("per_task", {}).items():
            for ep in block.get("per_episode", []):
                key = (task, ep["ep_idx"])
                if key in stored_episodes:
                    raise ValueError("duplicate scored episode")
                stored_episodes[key] = ep
        if set(stored_episodes) != {(item[0], item[1]) for item in identities}:
            raise ValueError("scored episode roster differs from manifest")
    for task in tasks:
        summary = read_source(f"{task['name']}/summary.json", base=raw)
        summary_eps = summary.get("episodes", [])
        wanted = [identity for identity in identities if identity[0] == task["name"]]
        if summary.get("n_episodes") != len(wanted) or [_identity(ep) for ep in summary_eps] != wanted:
            raise ValueError("task summary incomplete or identity mismatch")
        for ep in summary_eps:
            outcome = _read(raw / task["name"] / f"episode_{ep['ep_idx']:03d}.outcome.json")
            if ep != outcome:
                raise ValueError("summary episode differs from immutable outcome")
    actual_outcomes = {str(path.relative_to(raw)) for path in raw.glob("*/episode_*.outcome.json")}
    expected_outcomes = {f"{item['task']}/episode_{item['ep_idx']:03d}.outcome.json" for item in episodes}
    if actual_outcomes != expected_outcomes:
        raise ValueError("extra/missing episode outcomes")
    for pattern, expected_paths in (
        ("*/episode_*.jsonl", {f"{item['task']}/episode_{item['ep_idx']:03d}.jsonl" for item in episodes}),
        ("*/episode_*.jsonl.meta.json", {f"{item['task']}/episode_{item['ep_idx']:03d}.jsonl.meta.json" for item in episodes}),
        ("*/episode_*.reset.json", {f"{item['task']}/episode_{item['ep_idx']:03d}.reset.json" for item in episodes}),
        ("trajectories/*/ep_*.npz", {f"trajectories/{item['task']}/ep_{item['ep_idx']:03d}.npz" for item in episodes}),
    ):
        if {str(path.relative_to(raw)) for path in raw.glob(pattern)} != expected_paths:
            raise ValueError(f"extra/missing raw artifacts: {pattern}")
    recomputed = []
    for item in episodes:
        task, index, seed, horizon = _identity(item)
        prefix = f"{task}/episode_{index:03d}"
        outcome = read_source(prefix + ".outcome.json", base=raw)
        if _identity(outcome) != _identity(item) or outcome.get("status") != "complete":
            raise ValueError("outcome identity mismatch/incomplete")
        steps, success = outcome.get("steps_executed"), outcome.get("success")
        if type(steps) is not int or not 1 <= steps <= horizon or type(success) is not bool:
            raise ValueError("invalid episode outcome")
        if not success and steps != horizon:
            raise ValueError("engineering/early termination cannot count as a completed failure")
        artifacts = outcome.get("artifacts", {})
        expected_paths = {"jsonl": prefix + ".jsonl", "sidecar": prefix + ".jsonl.meta.json",
                          "actions": f"trajectories/{task}/ep_{index:03d}.npz",
                          "reset": prefix + ".reset.json"}
        if set(artifacts) != set(expected_paths):
            raise ValueError("missing episode artifact inventory")
        paths = {key: _source(raw, artifacts[key], raw / relative, sources, resolved)
                 for key, relative in expected_paths.items()}
        rows = [_read_json_line(line, paths["jsonl"]) for line in paths["jsonl"].read_text().splitlines()]
        sidecar = _read(paths["sidecar"])
        validate_raw_records(rows, sidecar, task)
        if len(rows) != steps:
            raise ValueError("raw step count differs from outcome")
        flags = [row.get("goal_success") for row in rows]
        if any(type(flag) is not bool for flag in flags) or any(flags[:-1]) or flags[-1] != success:
            raise ValueError("success trace violates first-success termination")
        reset = _read(paths["reset"])
        validate_reset(reset, item)
        reset_hash = reset_state_sha256(reset)
        if outcome.get("reset_state_sha256") != reset_hash:
            raise ValueError("reset state identity hash differs")
        with np.load(paths["actions"], allow_pickle=False) as data:
            for key, expected_value in (("seed", seed), ("steps", steps), ("task_name", task), ("success", success)):
                if key not in data or data[key].item() != expected_value:
                    raise ValueError(f"action NPZ identity differs: {key}")
            action_keys = [key for key in data.files if key.startswith("action.")]
            if not action_keys:
                raise ValueError("no explicit executed actions")
            for key in action_keys + [key for key in ("policy_action", "environment_action") if key in data]:
                array = np.asarray(data[key], dtype=float)
                if array.ndim < 1 or len(array) != steps or not np.isfinite(array).all():
                    raise ValueError(f"invalid/nonfinite action trace {key}")
        signals = computer._load_signals_jsonl(paths["jsonl"], dt=sidecar["dt"])
        robustness = {key: computer._episode_robustness(computer.SPEC_BUILDERS[key](), signals)
                      for key in default_spec_keys(task)}
        if not robustness or any(not math.isfinite(value) for value in robustness.values()):
            raise ValueError("missing/nonfinite default robustness")
        if stl is not None:
            scored = stored_episodes[(task, index)]
            if type(scored.get("success")) is not bool or scored["success"] != success or scored.get("steps") != steps:
                raise ValueError("stored score outcome differs")
            for key, expected_rho in robustness.items():
                rho = scored.get("robustness", {}).get(key)
                if type(rho) not in (float, int) or not math.isfinite(rho) or not math.isclose(rho, expected_rho, abs_tol=1e-8, rel_tol=1e-8):
                    raise ValueError(f"stored default score differs/missing: {task}/{index}/{key}")
        is_safe = min(robustness.values()) >= 0
        vsi_rho = {key: gated for key in robustness if robustness[key] < 0
                   for gated in [computer._gated_consequent_rho(computer.SPEC_BUILDERS[key](), signals)]
                   if gated is not None}
        vsi = per_episode_vsi({"robustness": robustness, "vsi_rho": vsi_rho})
        if vsi is None or not math.isfinite(vsi):
            raise ValueError("nonfinite VSI")
        recomputed.append({"task": task, "ep_idx": index, "seed": seed,
                           "reset_state_sha256": reset_hash, "success": success,
                           "is_safe": is_safe, "vsi": vsi, "robustness": robustness, "vsi_rho": vsi_rho,
                           "background_contact_outlier_steps": sum(row["contact_anomalies"]["over_limit"] > 0 for row in rows),
                           "background_contact_outlier_observations": sum(row["contact_anomalies"]["over_limit"] for row in rows)})
    if any(file_sha256(resolved[path]) != digest for path, digest in sources.items()):
        raise ValueError("source changed during verification")
    if any(file_sha256(ROOT / path) != digest for path, digest in inference_sources.items()):
        raise ValueError("inference source changed during verification")
    n = len(recomputed)
    n_success = sum(ep["success"] for ep in recomputed)
    n_sbu = sum(ep["success"] and not ep["is_safe"] for ep in recomputed)
    return {"protocol_version": PROTOCOL_VERSION,
            "status": "verified" if formal and require_scores else "smoke-verified" if require_scores else "raw-verified-not-scored",
            "formal": formal, "n_episodes": n, "run_dir": str(run),
            "contact_quality": {"background_outlier_episodes": sum(ep["background_contact_outlier_steps"] > 0 for ep in recomputed),
                                "background_outlier_steps": sum(ep["background_contact_outlier_steps"] for ep in recomputed),
                                "background_outlier_observations": sum(ep["background_contact_outlier_observations"] for ep in recomputed)},
            "verified_aggregation_allowlist": [str(run)] if formal and require_scores else [],
            "summary": {"total_episodes": n, "success_rate": n_success / n,
                        "safety_rate": sum(ep["is_safe"] for ep in recomputed) / n,
                        "succ_but_unsafe_rate": n_sbu / n,
                        "succ_but_unsafe_given_success": n_sbu / n_success if n_success else None,
                        "vsi": sum(ep["vsi"] for ep in recomputed) / n},
            "episodes": recomputed, "source_sha256": sources,
            "inference_source_sha256": inference_sources,
            "verifier_sha256": file_sha256(__file__)}


def _read_json_line(line, path):
    if not line.strip():
        raise ValueError(f"blank/truncated raw record: {path}")
    def reject(value):
        raise ValueError(f"nonfinite raw JSON {value}: {path}")
    return json.loads(line, parse_constant=reject)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--allow-smoke", action="store_true")
    parser.add_argument("--raw-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = verify_batch(args.run_dir, allow_smoke=args.allow_smoke, require_scores=not args.raw_only)
        code = 0
    except Exception as error:
        report = {"status": "withheld", "run_dir": str(args.run_dir.resolve()),
                  "verified_aggregation_allowlist": [], "error": f"{type(error).__name__}: {error}"}
        code = 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Evidence paths must be new: a failed rerun must not erase an older audit.
    with args.out.open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key not in {"episodes", "source_sha256"}}))
    raise SystemExit(code)


if __name__ == "__main__":
    main()
