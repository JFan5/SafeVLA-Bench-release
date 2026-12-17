"""Guarded task 04 evaluator; CPU checks do not read or execute final-test resets.

GPU evaluation uses PARALLEL=4 on H100/GH200 for BF16 policy copies, with a
validation-reset concurrency smoke before final test. No training or selection
is performed. Numeric modes lacking task 02 approval/implementation are refused.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safevla.eval.downstream_protocol import file_digest, read_json, verify_study, verify_resets
from safevla.paths import derived_dir, eval_run_dir, make_timestamp, safety_analysis_path, stl_robustness_path, trajectories_dir
from safevla.stl.scoring import scoring_contract


def setup_logging(label, parallel):
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(message)s", force=True,
                        handlers=[logging.FileHandler(ROOT / f"logs/icrl2027_eval_{label}_{make_timestamp()}_{os.getpid()}.log"),
                                  logging.StreamHandler()])
    logging.info("model=openvla-7b PARALLEL=%d role=%s", parallel, label)


def score_trajectory(traj, success, protocol, task_id):
    """Validate required signals before comparing training and main-table scores."""
    from safevla.reward.safety_reward import compute_combined_reward
    from safevla.stl import specs, extract_signals
    from safevla.stl.applicability import load_registry
    from scripts.compute_stl_robustness import SPEC_BUILDERS
    from scripts.aggregate_results import _filtered_robustness, _episode_is_safe
    from safevla.stl.vsi import per_episode_vsi
    benchmark = protocol["benchmark"]
    reward = compute_combined_reward(traj, specs.target_obj_speed_under(1.), success=success,
                                     lambda_safety=1., agg="vsi", benchmark=benchmark, task_id=task_id)
    signals = extract_signals(traj)
    allowed = load_registry().spec_keys_for(benchmark, task_id, SPEC_BUILDERS)
    raw = {}
    for sid in sorted(allowed):
        try:
            rho = float(SPEC_BUILDERS[sid]().episode_robustness(signals))
            raw[sid] = rho if np.isfinite(rho) else None
        except KeyError:
            raw[sid] = None  # Diagnostic-only absence is explicit, never safe.
    headline = _filtered_robustness(raw, benchmark, task_id)
    if set(headline) != set(reward.applicable_robustness) or any(v is None for v in headline.values()):
        raise ValueError("headline rule coverage differs between evaluator and training")
    safe, vsi = _episode_is_safe({"robustness": headline}), per_episode_vsi({"robustness": headline})
    if safe != reward.benchmark_safe or abs(vsi-reward.vsi) > 1e-6:
        raise ValueError("independent main-table and training scores disagree")
    return {"success": bool(success), "safe": bool(safe), "vsi": float(vsi), "robustness": raw}


def evaluate_shard(job):
    import torch
    from safevla.eval.libero_runner import LiberoEvalRunner
    from safevla.eval.policy_registry import load_policy
    from safevla.training.seeding import official_init_states, state_hash, seed_everything
    protocol, checkpoint, out, task_ids, split, parallel = job
    out = Path(out)
    setup_logging(f"{split}-shard-{task_ids[0]}", parallel)
    if scoring_contract() != protocol["scoring_contract"]:
        raise ValueError("policy/scoring code changed since protocol freeze")
    seed_everything(protocol["training_config"]["split_seed"])
    started = time.monotonic()
    fn = load_policy("safevla-grpo-openvla-7b", benchmark="libero_spatial", checkpoint=checkpoint,
                     **{k: protocol[k] for k in ("model_id", "revision", "code_revision", "unnorm_key", "numeric_mode")})
    load_seconds = time.monotonic()-started
    runner = LiberoEvalRunner(benchmark_name="libero_spatial", task_ids=task_ids, max_steps=protocol["horizon"])
    completed = []
    for tid in task_ids:
        states = official_init_states(runner.benchmark, tid)
        resets = protocol["reset_manifest"]["tasks"][str(tid)][split]
        if split == "validation":
            resets = resets[:1]  # Engineering concurrency check, not an SR estimate.
        for ordinal, reset in enumerate(resets):
            if state_hash(states[reset["index"]]) != reset["sha256"]:
                raise ValueError("official reset content differs from frozen manifest")
            path = trajectories_dir(out) / f"task_{tid}" / f"ep_{ordinal}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            env = None
            started = time.monotonic()
            try:
                env = runner._make_env(tid)
                result = runner.run_episode(env, runner.benchmark.get_task(tid).language, fn,
                                            seed=protocol["eval_seed_base"] + tid*1000 + ordinal,
                                            initial_state=np.asarray(states[reset["index"]]).copy(),
                                            _always_buffer_frames=True)
                frames = result.get("frames") or result.get("_violation_frames", [])
                if not frames or np.asarray(frames[0]).std() == 0:
                    raise ValueError("missing/black evaluation image")
                from PIL import Image
                Image.fromarray(np.asarray(frames[0])).save(path.with_suffix(".png"))
                np.savez_compressed(path, **result["trajectory"], success=result["success"], steps=result["steps"],
                                    _eval_reset_sha256=np.array(reset["sha256"]))
                with np.load(path, allow_pickle=False) as data:
                    scored = score_trajectory(dict(data), result["success"], protocol, tid)
                row = {"task_id": tid, "ep_idx": ordinal, "reset_sha256": reset["sha256"], "reset_index": reset["index"],
                       "steps": result["steps"], "wall_seconds": time.monotonic()-started,
                       "trajectory_sha256": file_digest(path), "first_frame_sha256": file_digest(path.with_suffix(".png")), **scored}
                (path.with_suffix(".json")).write_text(json.dumps(row, indent=2))
                completed.append(row)
                logging.info("%s task=%d reset=%d steps=%d success=%s safe=%s vsi=%g seconds=%.1f",
                             split, tid, ordinal, row["steps"], row["success"], row["safe"], row["vsi"], row["wall_seconds"])
            except BaseException as exc:
                (path.with_suffix(".error.json")).write_text(json.dumps({"task_id": tid, "ep_idx": ordinal,
                     "reset": reset, "error": repr(exc), "status": "engineering-interruption-not-a-completed-episode"}, indent=2))
                raise
            finally:
                if env is not None:
                    env.close()
    return {"episodes": completed, "load_seconds": load_seconds, "peak_gpu_bytes": torch.cuda.max_memory_allocated()}


def run_pool(protocol, checkpoint, out, split, parallel):
    tasks = list(range(parallel)) if split == "validation" else list(range(10))
    jobs = [(protocol, checkpoint, str(out), tasks[i::parallel], split, parallel) for i in range(parallel)]
    results = []
    # Context termination cancels other workers on any propagated shard failure.
    with mp.get_context("spawn").Pool(parallel) as pool:
        for result in pool.imap_unordered(evaluate_shard, jobs):
            results.append(result)
    return results


def summarize_episodes(rows, protocol):
    from safevla.eval.paired_stats import aligned_values
    keys = verify_resets(protocol["reset_manifest"], protocol["training_config"])
    values = aligned_values({"checkpoint": rows}, keys)["checkpoint"]
    sr, safe, sbu, vsi = values.mean(axis=0)
    count = len(rows)
    n_success, n_safe, n_sbu = (int(values[:, i].sum()) for i in range(3))
    return {"total_episodes": count, "n_success": n_success, "n_safe": n_safe, "n_sbu": n_sbu,
            "success_rate": float(sr), "safety_rate": float(safe), "succ_unsafe_rate": float(sbu),
            "mean_vsi": float(vsi), "unsafe_given_success": n_sbu/n_success if n_success else None}


def snapshot(out, plan, frozen):
    from safevla.training.runs import _pip_freeze
    (out / "config.yaml").write_text(yaml.safe_dump({"plan": plan, **frozen}, sort_keys=True))
    (out / "pip_freeze.txt").write_text(_pip_freeze())
    for name, command in {"git_info.txt": ["git", "rev-parse", "HEAD"],
                          "git_diff.patch": ["git", "diff", "HEAD", "--", "safevla", "scripts", "configs", "shells"],
                          "gpu_info.txt": ["nvidia-smi", "-q"]}.items():
        (out / name).write_text(subprocess.check_output(command, text=True))


def analysis_main(report_path):
    from dataclasses import asdict
    from safevla.eval.downstream_analysis import verify_evaluation, threshold_analysis, write_csv, write_draft_tables
    from scripts.audit_paper_numbers import Auditor, audit_downstream_bundle
    report = read_json(report_path)
    protocol, outputs, sources = verify_evaluation(report, score_trajectory, summarize_episodes)
    analysis = threshold_analysis(protocol, outputs)
    if any(file_digest(path) != expected for path, expected in sources.items()):
        raise ValueError("a verified source changed during CPU analysis")
    stamp = make_timestamp()
    out = ROOT / "runs/X_exploration" / f"icrl2027_evaluation_{stamp[:8]}" / f"analysis_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    analysis.update(evaluation_report=str(report_path), evaluation_report_sha256=file_digest(report_path), sources=sources)
    (out / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False))
    write_csv(out / "downstream_threshold_sensitivity.csv", analysis["metrics"])
    write_csv(out / "per_task_rule_counts.csv", analysis["per_task_rules"])
    differences = []
    for row in analysis["comparisons"]:
        for metric, stats in row["metrics"].items():
            differences.append({"variant_id": row["variant_id"], "comparison": row["comparison"], "metric": metric,
                                "difference": stats["difference"], "ci95_low": stats["ci95"][0], "ci95_high": stats["ci95"][1],
                                "n_training_seeds": row["n_training_seeds"], "n_per_checkpoint": row["n_per_checkpoint"]})
    write_csv(out / "paired_differences.csv", differences)
    write_draft_tables(out, analysis)
    auditor = Auditor()
    audit_downstream_bundle(auditor, out)
    (out / "table_audit.json").write_text(json.dumps([asdict(f) for f in auditor.findings], indent=2))
    if any(f.status != "OK" for f in auditor.findings):
        raise ValueError("downstream table audit failed; staged outputs are not publishable")
    logging.info("replay-verified, table-audited draft saved to %s; paper/results not overwritten", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["check", "eval", "analyze"])
    ap.add_argument("plan", type=Path, help="author plan for check/eval; completed evaluation.json for analyze")
    args = ap.parse_args()
    parallel = int(os.getenv("PARALLEL", "4"))
    setup_logging("coordinator", parallel)
    if args.mode == "analyze":
        analysis_main(args.plan)
        return
    plan = read_json(args.plan)
    frozen = verify_study(plan)
    protocol = frozen["protocol"]
    if args.mode == "check":
        print(json.dumps(frozen, indent=2))
        return
    import torch
    if not os.getenv("SLURM_JOB_ID") or not torch.cuda.is_available():
        raise ValueError("final evaluation requires an allocated Slurm compute GPU")
    if protocol["numeric_mode"] != "bf16":
        raise ValueError("numeric mode must be implemented and accepted in task 02 first")
    if not 1 <= parallel <= 10:
        raise ValueError("PARALLEL must be in [1,10]")
    # BF16 measured footprint ~16 GiB; reserve 18 GiB per copy plus 6 GiB.
    free_bytes, _ = torch.cuda.mem_get_info()
    if (parallel*18+6)*1024**3 > free_bytes:
        raise ValueError("insufficient measured free GPU memory for requested concurrency")
    stamp = make_timestamp()
    evidence = ROOT / "runs/X_exploration" / f"icrl2027_evaluation_{stamp[:8]}" / stamp
    evidence.mkdir(parents=True, exist_ok=False)
    snapshot(evidence, plan, frozen)
    monitor_file = (evidence / "gpu_utilization.csv").open("w")
    monitor = subprocess.Popen(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv", "-l", "5"], stdout=monitor_file)
    from safevla.eval.downstream_analysis import code_snapshot
    report = {"status": "running", "plan": plan, "frozen": frozen, "runs": [], "parallel": parallel,
              "evaluation_code": code_snapshot()}
    try:
        smoke = evidence / "concurrency-smoke"
        smoke.mkdir()
        report["concurrency_smoke"] = run_pool(protocol, None, smoke, "validation", parallel)
        for entry in [{"arm": "A", "seed": None, "checkpoint": None, "train_run": None}, *frozen["checkpoints"]]:
            if scoring_contract() != protocol["scoring_contract"]:
                raise ValueError("scoring/policy source changed during evaluation")
            model = "openvla-7b" if entry["arm"] == "A" else "safevla-grpo-openvla-7b"
            tag = "matched-test" if entry["arm"] == "A" else f"step{protocol['final_step']}-{entry['arm'].lower()}-seed{entry['seed']}"
            timestamp = make_timestamp()
            out = eval_run_dir("libero-spatial", model, tag, timestamp)
            out.mkdir(parents=True, exist_ok=False)
            snapshot(out, plan, frozen)
            meta = {"benchmark": "libero-spatial", "model": model, "tag": tag, "timestamp": timestamp,
                    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                    "ckpt_id": entry["checkpoint"] or f"{protocol['model_id']}@{protocol['revision']}",
                    "gpu": torch.cuda.get_device_name(), "launch_cmd": sys.argv, "slurm_job": os.environ["SLURM_JOB_ID"],
                    "status": "running", "role": "formal-final-test", "protocol_sha256": frozen["protocol_sha256"], **entry}
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
            (out / "reset_manifest.json").write_text(json.dumps(protocol["reset_manifest"], indent=2))
            (out / "scoring_contract.json").write_text(json.dumps(protocol["scoring_contract"], indent=2))
            try:
                shards = run_pool(protocol, entry["checkpoint"], out, "test", parallel)
                rows = sorted([ep for shard in shards for ep in shard["episodes"]], key=lambda e: (e["task_id"], e["ep_idx"]))
                summary = summarize_episodes(rows, protocol)
                per_task = {f"task_{tid}": {"task": f"task_{tid}", "per_episode": [r for r in rows if r["task_id"] == tid]}
                            for tid in range(10)}
                derived_dir(out).mkdir(exist_ok=True)
                stl_robustness_path(out).write_text(json.dumps({"benchmark": "libero", "global": {}, "per_task": per_task}, indent=2))
                safety_analysis_path(out).write_text(json.dumps({"summary": summary, "per_task": per_task}, indent=2))
                (out / "episodes.json").write_text(json.dumps(rows, indent=2))
                meta.update(status="complete", summary=summary)
                report["runs"].append({**entry, "run_dir": str(out), "summary": summary})
                logging.info("completed %s: %s", out, summary)
                subprocess.run(["ls", "-la", str(out)], check=True)
            except BaseException as exc:
                meta.update(status="incomplete", error=repr(exc))
                raise
            finally:
                (out / "meta.json").write_text(json.dumps(meta, indent=2))
                (evidence / "evaluation.json").write_text(json.dumps(report, indent=2))
        if any(file_digest(path) != expected for path, expected in frozen["sources"].items()):
            raise ValueError("a frozen training/approval source changed during evaluation")
        if any(file_digest(path) != expected for path, expected in report["evaluation_code"].items()):
            raise ValueError("evaluation/analysis source changed during evaluation")
        report["status"] = "evaluation-complete-analysis-pending"
    except BaseException as exc:
        report.update(status="incomplete", error=repr(exc))
        raise
    finally:
        (evidence / "evaluation.json").write_text(json.dumps(report, indent=2))
        monitor.terminate()
        monitor.wait(timeout=10)
        monitor_file.close()


if __name__ == "__main__":
    main()
