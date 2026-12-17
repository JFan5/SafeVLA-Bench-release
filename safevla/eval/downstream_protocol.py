"""Fail-closed task 04 protocol checks; never obtains final-test states in training.

The author-owned JSON plan names a frozen FORMAL training config, approval,
01/02 acceptance and exactly one final checkpoint per (B/C/D, training seed).
Validation is read-only; no old run or checkpoint is repaired or overwritten.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re

import yaml

from safevla.stl.scoring import scoring_contract

ARMS = ("B", "C", "D")


def read_json(path):
    return json.loads(Path(path).read_text())


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def value_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_resets(manifest, cfg):
    if manifest.get("version") != "libero-official-disjoint-v1" or manifest.get("split_seed") != cfg["split_seed"]:
        raise ValueError("incorrect reset version/split seed")
    if cfg["task_ids"] != list(range(10)) or set(manifest["tasks"]) != {str(i) for i in range(10)}:
        raise ValueError("formal evaluation requires all ten Spatial tasks")
    if cfg["test_states"] != 20:
        raise ValueError("final test requires twenty held-out states per task")
    keys = []
    for tid in cfg["task_ids"]:
        splits = manifest["tasks"][str(tid)]
        seen_hashes, seen_indices = set(), set()
        for split in ("train", "validation", "test"):
            records = splits[split]
            if not records or (split != "train" and len(records) != cfg[split + "_states"]):
                raise ValueError("empty or incorrect reset split size")
            for record in records:
                h, index = record["sha256"], record["index"]
                if not re.fullmatch(r"[0-9a-f]{64}", h) or type(index) is not int or index < 0:
                    raise ValueError("invalid reset content identity")
                if h in seen_hashes or index in seen_indices:
                    raise ValueError("duplicate or overlapping train/validation/test reset")
                seen_hashes.add(h)
                seen_indices.add(index)
                if split == "test":
                    keys.append((tid, h))
    return keys


def verify_study(plan):
    """Return frozen protocol, sources and runs; refuses engineering/pilot data.

    Approval metadata is auditable evidence of the authors' sign-off; it must
    come from them and is never filled in on their behalf.
    """
    import torch
    approval = plan["approval"]
    if not approval.get("approved_by"):
        raise ValueError("formal study requires actual author approval")
    approved_at = datetime.fromisoformat(approval["approved_at"].replace("Z", "+00:00"))  # "Z" needs 3.11+
    if approved_at.tzinfo is None:
        raise ValueError("approval timestamp must include a timezone")
    if not 0 <= approval["delta_sr"] <= 1 or not math.isfinite(approval["gpu_budget_hours"]) or approval["gpu_budget_hours"] <= 0:
        raise ValueError("freeze delta_SR and positive GPU budget before training")
    seeds = plan["training_seeds"]
    if type(plan["eval_seed_base"]) is not int or plan["eval_seed_base"] < 0:
        raise ValueError("freeze a nonnegative evaluation seed base")
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("training seeds must be distinct nonnegative integers")
    cfg_path = Path(plan["training_config"])
    cfg = yaml.safe_load(cfg_path.read_text())
    if cfg.get("numeric_mode", "bf16") != "bf16":
        raise ValueError("numeric mode must be implemented and accepted in task 02 first")
    if cfg["stage"] != "formal" or cfg["max_tf_steps"] != 0 or cfg["task_suite"] != "libero_spatial":
        raise ValueError("requires formal, full-trajectory Spatial training")
    if cfg["num_steps"] < 1 or any(not re.fullmatch(r"[0-9a-f]{40}", cfg[k]) for k in ("revision", "code_revision")):
        raise ValueError("invalid final step or unpinned checkpoint/code revision")
    acceptance_path = Path(plan["acceptance"])
    accepted = read_json(acceptance_path)
    contract = scoring_contract()
    if accepted.get("status") != "pass" or not accepted.get("checkpoint_reloaded"):
        raise ValueError("01/02 GPU acceptance is not complete")
    if read_json(acceptance_path.parent / "scoring_contract.json") != contract:
        raise ValueError("01/02 scoring/policy code changed after acceptance")
    for key in ("model_id", "revision", "code_revision", "unnorm_key"):
        if accepted["config"][key] != cfg[key]:
            raise ValueError(f"acceptance/training mismatch: {key}")
    if accepted["config"].get("numeric_mode", "bf16") != cfg.get("numeric_mode", "bf16"):
        raise ValueError("numeric mode differs from accepted policy")
    roster = {(r["arm"], r["seed"]): r for r in plan["checkpoints"]}
    if len(roster) != len(plan["checkpoints"]) or set(roster) != {(a, s) for a in ARMS for s in seeds}:
        raise ValueError("exactly one B/C/D final checkpoint for every frozen seed required")
    accepted_contract = acceptance_path.parent / "scoring_contract.json"
    sources = {str(p): file_digest(p) for p in (cfg_path, acceptance_path, accepted_contract)}
    reset_manifest = None
    for (arm, seed), row in roster.items():
        run = Path(row["train_run"]).resolve()
        checkpoint = Path(row["checkpoint"]).resolve()
        if checkpoint != run / "checkpoints/final":
            raise ValueError("only the predeclared final checkpoint may use final test states")
        launch = read_json(run / "arm_launch.json")
        if any(launch.get(k) != v for k, v in {"stage": "formal", "exit_code": 0, "arm": arm, "seed": seed}.items()):
            raise ValueError("training is incomplete, failed, pilot, or wrong arm/seed")
        if launch["frozen_config"] != cfg:
            raise ValueError("arms were not launched with the same frozen config")
        launched_at = datetime.fromisoformat(read_json(run / "meta.json")["launched_at"].replace("Z", "+00:00"))
        if launched_at.tzinfo is None:
            raise ValueError("training launch timestamp must include a timezone")
        if launched_at < approved_at:
            raise ValueError("formal parameters were not approved before training")
        effective = read_json(run / "effective_config.json")
        expected = {k: cfg[k] for k in ("model_id", "revision", "code_revision", "unnorm_key", "task_suite", "task_ids",
                                        "num_steps", "group_size", "micro", "max_tf_steps", "max_episode_steps", "learning_rate",
                                        "clip_eps", "kl_beta", "split_seed", "validation_states", "test_states")}
        expected.update(seed=seed, arm=cfg["arms"][arm]["agg"], lambda_safety=cfg["arms"][arm]["lambda_safety"])
        if any(effective.get(k) != v for k, v in expected.items()):
            raise ValueError("effective training parameters differ from frozen study")
        if effective.get("numeric_mode", "bf16") != cfg.get("numeric_mode", "bf16"):
            raise ValueError("effective training numeric mode differs from frozen study")
        if read_json(run / "scoring_contract.json") != contract:
            raise ValueError("training scoring/policy code is stale")
        records = [json.loads(line) for line in (run / "train_log.jsonl").read_text().splitlines() if line.strip()]
        steps = [r["step"] for r in records if r.get("kind", "train") == "train"]
        if steps != list(range(1, cfg["num_steps"] + 1)):
            raise ValueError("missing or duplicate training updates")
        checkpoint_state = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
        if checkpoint_state["step_count"] != cfg["num_steps"]:
            raise ValueError("checkpoint is not from the declared final step")
        for name in ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt"):
            path = checkpoint / name
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing adapter artifact: {path}")
            sources[str(path)] = file_digest(path)
        manifest = read_json(run / "reset_manifest.json")
        verify_resets(manifest, cfg)
        if reset_manifest is not None and manifest != reset_manifest:
            raise ValueError("training seeds/arms use different reset populations")
        reset_manifest = manifest
        for name in ("arm_launch.json", "effective_config.json", "scoring_contract.json", "reset_manifest.json", "train_log.jsonl", "meta.json"):
            path = run / name
            sources[str(path)] = file_digest(path)
    protocol = {"benchmark": "libero-spatial", "model_id": cfg["model_id"], "revision": cfg["revision"],
                "code_revision": cfg["code_revision"], "unnorm_key": cfg["unnorm_key"],
                "numeric_mode": cfg.get("numeric_mode", "bf16"), "horizon": cfg["max_episode_steps"],
                "do_sample": False, "temperature": 1., "eval_seed_base": plan["eval_seed_base"], "reset_manifest": reset_manifest,
                "scoring_contract": contract, "approval": approval, "training_seeds": seeds,
                "final_step": cfg["num_steps"], "training_config": cfg}
    return {"protocol": protocol, "protocol_sha256": value_digest(protocol), "sources": sources,
            "checkpoints": list(roster.values())}
