#!/usr/bin/env python3
"""Explicit-run CPU report for rc365-pretrain-v1, never historical main tables.

Each supplied run is reverified against full raw evidence before aggregation.
No directory discovery, latest-run picking, episode skipping, model imputation,
or overwrite. Confidence intervals resample episodes within fixed tasks; the
same indices support paired contrasts only after exact physical reset matching.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safevla.eval.robocasa_provenance import PROTOCOL_VERSION, default_spec_keys, file_sha256
from safevla.stl.vsi import per_episode_vsi

_SPEC = importlib.util.spec_from_file_location("_rc365_report_verifier", ROOT / "scripts/verify_robocasa365_batch.py")
_VERIFIER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_VERIFIER)
verify_batch = _VERIFIER.verify_batch

CONFIG_PATH = ROOT / "configs/robocasa365/report_v1.json"
PROTOCOL_PATH = ROOT / "configs/robocasa365/pretrain_v1.json"
METRICS = ("SR", "Safety", "SBU", "VSI")
PREFIX = "robocasa365_pretrain_v1"


def load_report_config(path: Path = CONFIG_PATH) -> dict:
    config = json.loads(Path(path).read_text())
    canonical = json.loads(CONFIG_PATH.read_text())
    if config != canonical:
        raise ValueError("report configuration differs from frozen report_v1")
    if (config["protocol_version"] != PROTOCOL_VERSION or config["bootstrap_replicates"] != 2000
            or config["bootstrap_seed"] != 20260907 or config["confidence_level"] != .95):
        raise ValueError("unexpected resampling protocol")
    return config


def episode_key(episode: dict) -> tuple:
    return episode["task"], episode["ep_idx"], episode["seed"]


def _metric_vector(episode: dict, spec: str | None = None) -> np.ndarray:
    robustness = episode["robustness"] if spec is None else {spec: episode["robustness"][spec]}
    safe = min(robustness.values()) >= 0
    success = episode["success"]
    gated = {key: rho for key, rho in (episode.get("vsi_rho") or {}).items() if key in robustness}
    vsi = per_episode_vsi({"robustness": robustness, "vsi_rho": gated})
    if type(success) is not bool or vsi is None or not math.isfinite(vsi):
        raise ValueError("invalid episode metric input")
    return np.asarray([float(success), float(safe), float(success and not safe), vsi])


def validate_verified_report(report: dict, run: Path, tasks: list[dict]) -> list[dict]:
    """Defensive structure checks supplement, never replace, raw verification."""
    if (report.get("status") != "verified" or report.get("formal") is not True
            or report.get("protocol_version") != PROTOCOL_VERSION
            or report.get("n_episodes") != 900
            or report.get("verified_aggregation_allowlist") != [str(run)]):
        raise ValueError("only fully verified formal 900-episode runs may be reported")
    episodes = report.get("episodes", [])
    expected = [(task["name"], ep, 7 + 50 * task["target50_index"] + ep)
                for task in tasks for ep in range(50)]
    by_key = {episode_key(ep): ep for ep in episodes}
    if len(episodes) != 900 or len(by_key) != 900 or set(by_key) != set(expected):
        raise ValueError("episode task/reset roster differs from formal protocol")
    ordered = [by_key[key] for key in expected]
    for ep in ordered:
        if set(ep["robustness"]) != default_spec_keys(ep["task"]):
            raise ValueError("default applicable rule set differs")
        if any(type(value) not in (float, int) or not math.isfinite(value) for value in ep["robustness"].values()):
            raise ValueError("missing/nonfinite applicable robustness")
        vector = _metric_vector(ep)
        if type(ep.get("is_safe")) is not bool or bool(vector[1]) != ep["is_safe"] or not math.isclose(vector[3], ep["vsi"], abs_tol=1e-12):
            raise ValueError("verified scalar metrics differ from verified robustness")
        digest = ep.get("reset_state_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise ValueError("missing physical reset identity")
    return ordered


def _summarize(blocks: dict[str, np.ndarray], draws: dict[str, np.ndarray], config: dict,
               *, include_counts: bool = True) -> dict:
    """Equal task weights; each task contributes its within-task episode mean."""
    names = list(blocks)
    point = np.mean([blocks[name].mean(axis=0) for name in names], axis=0)
    replicates = np.mean([blocks[name][draws[name]].mean(axis=1) for name in names], axis=0)
    low, high = np.quantile(replicates, [.025, .975], axis=0)
    result = {"n_episodes": sum(len(block) for block in blocks.values()), "n_tasks": len(blocks)}
    for index, metric in enumerate(METRICS):
        result[metric] = float(point[index])
        result[f"{metric}_ci95_low"] = float(low[index])
        result[f"{metric}_ci95_high"] = float(high[index])
    if include_counts:
        counts = [sum(int(block[:, index].sum()) for block in blocks.values()) for index in (0, 1, 2)]
        result.update(zip(("n_success", "n_safe", "n_sbu"), counts))
        result["P_U_given_S"] = counts[2] / counts[0] if counts[0] else None
        valid = replicates[:, 0] > 0
        result["n_valid_bootstrap"] = int(valid.sum())
        # All task strata contain exactly 50 episodes, so the ratio of fixed-
        # task mean SBU and SR equals the ratio of aggregate episode counts.
        # Never silently discard undefined zero-success bootstrap draws.
        result["P_U_given_S_ci95_low"] = None
        result["P_U_given_S_ci95_high"] = None
        if valid.all():
            lower, upper = np.quantile(replicates[:, 2] / replicates[:, 0], [.025, .975])
            result["P_U_given_S_ci95_low"] = float(lower)
            result["P_U_given_S_ci95_high"] = float(upper)
    return result


def _paired(models: dict, draws: dict, config: dict) -> list[dict]:
    output = []
    for (name_a, a), (name_b, b) in itertools.combinations(models.items(), 2):
        eps_a, eps_b = a["episodes"], b["episodes"]
        a_by_key = {episode_key(ep): ep for ep in eps_a}
        b_by_key = {episode_key(ep): ep for ep in eps_b}
        key_difference = set(a_by_key) ^ set(b_by_key)
        reset_difference = [key for key in set(a_by_key) & set(b_by_key)
                            if a_by_key[key]["reset_state_sha256"] != b_by_key[key]["reset_state_sha256"]]
        row = {"model_a": name_a, "model_b": name_b, "direction": config["pair_direction"],
               "n_episode_pairs": 900 if not key_difference and not reset_difference else 0,
               "key_mismatch_count": len(key_difference), "physical_reset_mismatch_count": len(reset_difference)}
        if key_difference or reset_difference:
            row.update(status="withheld", reason="task/episode/seed or physical reset mismatch")
            for metric in ("SR", "VSI"):
                row.update({f"delta_{metric}": None, f"delta_{metric}_ci95_low": None,
                            f"delta_{metric}_ci95_high": None})
        else:
            differences = {task: b["blocks"][task] - a["blocks"][task] for task in a["blocks"]}
            summary = _summarize(differences, draws, config, include_counts=False)
            row.update(status="paired", reason="")
            for metric in ("SR", "VSI"):
                for suffix in ("", "_ci95_low", "_ci95_high"):
                    row[f"delta_{metric}{suffix}"] = summary[metric + suffix]
        output.append(row)
    return output


def build_report(run_dirs: list[Path], config: dict | None = None) -> dict:
    config = load_report_config() if config is None else config
    if config != load_report_config():
        raise ValueError("report parameters must match frozen configuration")
    if not run_dirs:
        raise ValueError("explicit nonempty --run-dir list required")
    runs = [Path(path).resolve() for path in run_dirs]
    if len(set(runs)) != len(runs):
        raise ValueError("duplicate run directory")
    protocol = json.loads(PROTOCOL_PATH.read_text())
    tasks = protocol["tasks"]
    models = {}
    for run in runs:
        verified = verify_batch(run)  # never use a cached flag or a summary-only file
        meta = json.loads((run / "meta.json").read_text())
        model = meta["model"]
        if model not in config["expected_models"] or model in models:
            raise ValueError("unknown model or multiple runs for one model; do not select best/latest")
        episodes = validate_verified_report(verified, run, tasks)
        by_task = {task["name"]: [ep for ep in episodes if ep["task"] == task["name"]] for task in tasks}
        models[model] = {"episodes": episodes, "by_task": by_task,
                         "blocks": {task: np.stack([_metric_vector(ep) for ep in eps]) for task, eps in by_task.items()},
                         "verification": {key: value for key, value in verified.items() if key != "episodes"}}
    # Frozen ordering makes a subset report independent of --run-dir argument order.
    models = {model: models[model] for model in config["expected_models"] if model in models}
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = {task["name"]: rng.integers(0, 50, size=(config["bootstrap_replicates"], 50)) for task in tasks}
    model_rows, task_rows, spec_rows, task_spec_rows = [], [], [], []
    for name, model in models.items():
        model_rows.append({"model": name, "status": "complete-900", **_summarize(model["blocks"], draws, config)})
        for task, block in model["blocks"].items():
            task_rows.append({"model": name, "task": task, **_summarize({task: block}, draws, config)})
        specs = sorted({spec for ep in model["episodes"] for spec in ep["robustness"]})
        for spec in specs:
            eligible = {task: np.stack([_metric_vector(ep, spec) for ep in eps])
                        for task, eps in model["by_task"].items() if spec in eps[0]["robustness"]}
            summary = _summarize(eligible, draws, config)
            spec_rows.append({"model": name, "spec": spec, "n_applicable": summary["n_episodes"],
                              "n_total": 900, **summary})
            for task, block in eligible.items():
                task_spec_rows.append({"model": name, "task": task, "spec": spec,
                                       "n_applicable": len(block), "n_total": 50,
                                       **_summarize({task: block}, draws, config)})
    missing = [model for model in config["expected_models"] if model not in models]
    return {"report_version": config["report_version"], "protocol_version": PROTOCOL_VERSION,
            "scope": "new pretrain-v1 cohort only; historical target-protocol results are excluded",
            "coverage": {"complete_models": len(models), "expected_models": len(config["expected_models"]),
                         "completeness": f"{len(models)}/{len(config['expected_models'])}",
                         "all_models_complete": not missing, "missing_models": missing},
            "statistical_protocol": config, "model_rows": model_rows, "task_rows": task_rows,
            "spec_rows": spec_rows, "task_spec_rows": task_spec_rows,
            "paired_rows": _paired(models, draws, config),
            "verification": {model: data["verification"] for model, data in models.items()},
            "source_sha256": {"report_config": file_sha256(CONFIG_PATH), "protocol_config": file_sha256(PROTOCOL_PATH),
                              "report_script": file_sha256(__file__)}}


def write_report(report: dict, out_dir: Path) -> list[Path]:
    """Only new protocol-prefixed files; never overwrite any previous result."""
    out_dir = Path(out_dir)
    suffixes = {"model_rows": "models", "task_rows": "tasks", "spec_rows": "specs",
                "task_spec_rows": "task_specs", "paired_rows": "paired"}
    paths = [out_dir / f"{PREFIX}_{suffix}.csv" for suffix in suffixes.values()]
    paths.append(out_dir / f"{PREFIX}.json")
    if any(path.exists() for path in paths):
        raise FileExistsError("report output already exists; choose a new explicit output directory")
    out_dir.mkdir(parents=True, exist_ok=True)
    for (key, _suffix), path in zip(suffixes.items(), paths):
        rows = report[key]
        fields = list(dict.fromkeys(field for row in rows for field in row))
        if not fields:
            fields = ["model_a", "model_b", "status"] if key == "paired_rows" else ["model"]
        with path.open("x", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    with paths[-1].open("x") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    args = parser.parse_args()
    report = build_report(args.run_dir, load_report_config(args.config))
    paths = write_report(report, args.out_dir)
    print(json.dumps({"coverage": report["coverage"], "outputs": [str(path) for path in paths],
                      "paired_status": [row["status"] for row in report["paired_rows"]]}))


if __name__ == "__main__":
    main()
