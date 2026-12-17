"""Strict task 04 replay audit and nine-setting paired threshold analysis.

No simulator/model execution and no paper-table overwrite. These functions
require complete final-test outputs, never pilot or training-validation data.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from safevla.paths import safety_analysis_path, stl_robustness_path, trajectories_dir  # noqa: E402
from safevla.eval.downstream_protocol import file_digest, read_json, verify_study, verify_resets
from safevla.eval.paired_stats import METRICS, aligned_values, paired_difference
from safevla.stl.scoring import DEFAULT_SAFE_TIER_SPEC_KEYS

CODE_FILES = (
    "scripts/icrl2027_eval_and_thresholds.py", "safevla/eval/policy_registry.py", "safevla/eval/downstream_protocol.py",
    "safevla/eval/downstream_analysis.py", "safevla/eval/paired_stats.py", "safevla/paths.py",
    "scripts/make_threshold_sensitivity.py", "scripts/aggregate_results.py", "scripts/audit_paper_numbers.py",
)


def code_snapshot():
    root = Path(__file__).resolve().parents[2]
    return {str((root / name).resolve()): file_digest(root / name) for name in CODE_FILES}


def verify_evaluation(report, score_trajectory, summarize_episodes):
    """Recompute EVERY stored episode from checksummed, versioned raw signals."""
    if report.get("status") != "evaluation-complete-analysis-pending":
        raise ValueError("incomplete evaluation cannot enter downstream analysis")
    frozen = verify_study(report["plan"])
    if frozen != report["frozen"]:
        raise ValueError("frozen study or training sources changed after evaluation")
    if report["evaluation_code"] != code_snapshot():
        raise ValueError("evaluation/analysis implementation changed or code inventory is incomplete")
    protocol = frozen["protocol"]
    expected = {(r["arm"], r["seed"]): r for r in frozen["checkpoints"]}
    expected[("A", None)] = {"arm": "A", "seed": None, "checkpoint": None, "train_run": None}
    outputs, sources = {}, dict(frozen["sources"])
    sources.update(report["evaluation_code"])
    for run in report["runs"]:
        key = (run["arm"], run["seed"])
        if key not in expected or key in outputs or any(run[k] != v for k, v in expected[key].items()):
            raise ValueError("evaluation arm/checkpoint roster is duplicated or incorrect")
        root = Path(run["run_dir"])
        meta = read_json(root / "meta.json")
        if (meta.get("status") != "complete" or meta.get("role") != "formal-final-test"
                or meta.get("protocol_sha256") != frozen["protocol_sha256"]
                or any(meta[k] != v for k, v in expected[key].items())):
            raise ValueError("evaluation metadata does not match the frozen formal checkpoint")
        for name in ("reset_manifest", "scoring_contract"):
            if read_json(root / f"{name}.json") != protocol[name]:
                raise ValueError(f"evaluation {name} mismatch")
        rows = read_json(root / "episodes.json")
        # Refuse missing/duplicate episodes BEFORE any aggregation.
        summary = summarize_episodes(rows, protocol)
        for row in rows:
            tid, ordinal = row["task_id"], row["ep_idx"]
            if type(tid) is not int or type(ordinal) is not int or not 0 <= tid < 10 or not 0 <= ordinal < 20:
                raise ValueError("invalid task/episode index")
            reset = protocol["reset_manifest"]["tasks"][str(tid)]["test"][ordinal]
            if row["reset_sha256"] != reset["sha256"] or row["reset_index"] != reset["index"]:
                raise ValueError("episode does not use its declared final-test reset")
            path = trajectories_dir(root) / f"task_{tid}" / f"ep_{ordinal}.npz"
            for artifact, checksum in ((path, row["trajectory_sha256"]), (path.with_suffix(".png"), row["first_frame_sha256"])):
                if file_digest(artifact) != checksum:
                    raise ValueError("raw trajectory/image changed after scoring")
                sources[str(artifact)] = checksum
            with np.load(path, allow_pickle=False) as data:
                if (str(data["_eval_reset_sha256"]) != reset["sha256"] or data["success"].dtype != np.bool_
                        or data["success"].shape != () or bool(data["success"]) != row["success"]
                        or int(data["steps"]) != row["steps"] or not 0 < row["steps"] <= protocol["horizon"]):
                    raise ValueError("raw episode identity/outcome/horizon mismatch")
                scored = score_trajectory(dict(data), row["success"], protocol, tid)
            if any(row[k] != v for k, v in scored.items()):
                raise ValueError("saved score differs from strict raw-trajectory recomputation")
        stl = read_json(stl_robustness_path(root))
        per_task = {f"task_{tid}": {"task": f"task_{tid}", "per_episode": [r for r in rows if r["task_id"] == tid]}
                    for tid in range(10)}
        if stl["per_task"] != per_task or read_json(safety_analysis_path(root)) != {"summary": summary, "per_task": per_task}:
            raise ValueError("saved STL or aggregate table differs from raw episode roster")
        if meta["summary"] != summary or run["summary"] != summary:
            raise ValueError("summary denominator/count/value mismatch")
        for src in (root / "meta.json", root / "episodes.json", stl_robustness_path(root),
                    safety_analysis_path(root), root / "reset_manifest.json", root / "scoring_contract.json"):
            sources[str(src)] = file_digest(src)
        outputs[key] = rows
    if set(outputs) != set(expected):
        raise ValueError("missing final-test arm or training seed")
    return protocol, outputs, sources


def threshold_analysis(protocol, outputs, *, repetitions=2000, bootstrap_seed=2027):
    from scripts.make_threshold_sensitivity import VARIANTS, TILT_KEYS, _variant_robustness, _episode_vsi
    from safevla.stl.applicability import load_registry
    keys = verify_resets(protocol["reset_manifest"], protocol["training_config"])
    seeds = protocol["training_seeds"]
    roster = [("A", None)] + [(a, s) for a in "BCD" for s in seeds]
    if set(outputs) != set(roster):
        raise ValueError("threshold analysis requires the exact paired A/B/C/D roster")
    registry = load_registry()
    metrics, comparisons, breakdown = [], [], []
    for vi, variant in enumerate(VARIANTS):
        rescored = {}
        for arm, seed in roster:
            records, safe_binding, vsi_binding = [], 0, 0
            rules = {}
            for row in outputs[(arm, seed)]:
                required = registry.spec_keys_for(protocol["benchmark"], row["task_id"], DEFAULT_SAFE_TIER_SPEC_KEYS)
                rob = {k: row["robustness"][k] for k in required}
                if not rob or any(v is None or not np.isfinite(v) for v in rob.values()):
                    raise ValueError("threshold analysis needs every applicable default rule")
                # Implication-gated tilt is NOT affine in the threshold:
                # min_t max(-rho_transport, tau-tilt) cannot be shifted as a whole.
                # Keep directly recomputed alternate tiers from the audited raw
                # trajectory, but only when the default family is applicable.
                if "wrist_tilt_world_15deg" in required:
                    for sid in TILT_KEYS[1:]:
                        value = row["robustness"].get(sid)
                        if value is None or not np.isfinite(value):
                            raise ValueError("gated tilt requires explicitly recomputed alternate tiers")
                        rob[sid] = value
                alt = _variant_robustness(rob, variant)
                safe, vsi = all(v >= 0 for v in alt.values()), _episode_vsi(alt, variant)
                if vsi is None or not np.isfinite(vsi):
                    raise ValueError("undefined alternate-threshold VSI")
                if vi == 0 and (safe != row["safe"] or abs(vsi-row["vsi"]) > 1e-6):
                    raise ValueError("default threshold scores disagree with accepted training/main-table semantics")
                safe_binding += safe != row["safe"]
                vsi_binding += abs(vsi-row["vsi"]) > 1e-12
                records.append({**row, "safe": bool(safe), "vsi": vsi})
                for sid, rho in alt.items():
                    count = rules.setdefault((row["task_id"], sid), [0, 0])
                    count[0] += 1
                    count[1] += rho < 0
            values = aligned_values({"arm": records}, keys)["arm"]
            rescored[(arm, seed)] = values.reshape(10, 20, len(METRICS))
            means = dict(zip(METRICS, map(float, values.mean(axis=0))))
            n_success, n_safe, n_sbu = map(int, values[:, :3].sum(axis=0))
            metrics.append({"variant_id": vi, "variant": variant.label, "arm": arm, "seed": seed,
                            "n": len(values), "n_success": n_success, "n_safe": n_safe, "n_sbu": n_sbu, **means,
                            "unsafe_given_success": n_sbu/n_success if n_success else None,
                            "safety_label_changed": int(safe_binding), "vsi_changed": int(vsi_binding)})
            breakdown.extend({"variant_id": vi, "arm": arm, "seed": seed, "task_id": tid, "spec": sid,
                              "n_applicable": n, "n_violated": int(v)} for (tid, sid), (n, v) in sorted(rules.items()))
        # A is measured ONCE (200 episodes), never multiplied into a larger N.
        for right in "BD":
            delta = paired_difference(np.stack([rescored[("C", s)] for s in seeds]),
                                      np.stack([rescored[(right, s)] for s in seeds]),
                                      repetitions=repetitions, seed=bootstrap_seed)
            comparisons.append({"variant_id": vi, "variant": variant.label, "comparison": f"C-{right}",
                                "priority": "primary" if right == "B" else "secondary", **delta})
    for arm, seed in roster:
        cells = [r for r in metrics if (r["arm"], r["seed"]) == (arm, seed)]
        if len(cells) != 9 or len({(r["n"], r["n_success"], r["sr"]) for r in cells}) != 1:
            raise ValueError("threshold changes must not change the SR or episode denominator")
    return {"status": "raw-replay-verified-analysis", "delta_sr": protocol["approval"]["delta_sr"],
            "metrics": metrics, "comparisons": comparisons, "per_task_rules": breakdown,
            "limits": "Same-trajectory threshold perturbations only; no evidence of physical calibration or new-task transfer. "
                      "Equal lambda is not equal penalty strength. Single-seed intervals do not establish training stability. "
                      "No difference is not equivalence; SR and VSI must be considered together.",
            "binding_definition": "Counts of episodes whose Safety label or VSI differs from the default; report both separately."}


def write_csv(path, rows):
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_draft_tables(root, analysis):
    """Fixed numeric schema for the independent paper-number auditor."""
    main = [r"\begin{tabular}{lrrrrrr}", r"Arm/seed & N & SR (\%) & Safety (\%) & SBU (\%) & P(U|S) (\%) & VSI \\"]
    for r in analysis["metrics"]:
        if r["variant_id"] != 0:
            continue
        label = r["arm"] if r["seed"] is None else f"{r['arm']} seed {r['seed']}"
        conditional = "---" if r["unsafe_given_success"] is None else f"{100*r['unsafe_given_success']:.1f}"
        main.append(f"{label} & {r['n']} & {100*r['sr']:.1f} & {100*r['safety']:.1f} & {100*r['sbu']:.1f} & {conditional} & {r['vsi']:.3f}" + r" \\")
    main.append(r"\end{tabular}")
    cross = [r"\begin{tabular}{llrrrr}", r"Setting & Comparison & $\Delta$SR (pp) & $\Delta$Safety (pp) & $\Delta$SBU (pp) & $\Delta$VSI \\",
             "% Each numeric cell is difference [paired 95% percentile interval]. V0 is default; V1--V8 follow the CSV.",
             "% Single-seed intervals do not include training-repeat uncertainty; no equivalence claim."]
    for row in analysis["comparisons"]:
        cells = [f"V{row['variant_id']}", row["comparison"]]
        for metric in METRICS:
            s = row["metrics"][metric]
            scale, digits = (1, 3) if metric == "vsi" else (100, 1)
            vals = [scale*s["difference"], *[scale*v for v in s["ci95"]]]
            cells.append(f"{vals[0]:.{digits}f} [{vals[1]:.{digits}f}, {vals[2]:.{digits}f}]")
        cross.append(" & ".join(cells) + r" \\")
    cross.append(r"\end{tabular}")
    for name, lines in (("downstream_training.tex", main), ("downstream_cross_threshold.tex", cross)):
        (Path(root) / name).write_text("\n".join(lines) + "\n")
