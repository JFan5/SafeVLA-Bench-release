"""Synthetic CPU statistics fixtures; no real run/result is generated."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from safevla.eval.robocasa_provenance import default_spec_keys
from safevla.stl.vsi import per_episode_vsi

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pretrain_report_tests", ROOT / "scripts/aggregate_robocasa365_pretrain_v1.py")
reporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reporter)


def synthetic_verification(run, *, mode="baseline"):
    protocol = json.loads(reporter.PROTOCOL_PATH.read_text())
    episodes = []
    for task in protocol["tasks"]:
        for ep in range(50):
            seed = 7 + 50 * task["target50_index"] + ep
            robustness = {spec: 1. for spec in default_spec_keys(task["name"])}
            if mode == "unsafe" and ep < 25:
                robustness["max_contact_force_under_200N"] = -100.
            success = ep % 2 == 0 if mode == "baseline" else True
            episodes.append({"task": task["name"], "ep_idx": ep, "seed": seed,
                             "success": success, "is_safe": min(robustness.values()) >= 0,
                             "vsi": per_episode_vsi({"robustness": robustness}), "robustness": robustness,
                             "reset_state_sha256": hashlib.sha256(f"{task['name']}:{seed}".encode()).hexdigest()})
    return {"status": "verified", "formal": True, "protocol_version": "rc365-pretrain-v1",
            "n_episodes": 900, "verified_aggregation_allowlist": [str(run)],
            "episodes": episodes, "run_dir": str(run), "source_sha256": {}}


@pytest.fixture
def sources(tmp_path, monkeypatch):
    outputs, runs, calls = {}, [], []
    for index, model in enumerate(reporter.load_report_config()["expected_models"]):
        path = tmp_path / model
        path.mkdir()
        (path / "meta.json").write_text(json.dumps({"model": model}))
        runs.append(path)
        outputs[str(path)] = synthetic_verification(path, mode="baseline" if index != 1 else "unsafe")

    def fake_verify(path):
        calls.append(path)
        return deepcopy(outputs[str(path)])

    monkeypatch.setattr(reporter, "verify_batch", fake_verify)
    return runs, outputs, calls


def test_single_complete_model_does_not_fabricate_other_model_rows(sources):
    runs, _, calls = sources
    result = reporter.build_report(runs[:1])
    assert calls == runs[:1]
    assert result["coverage"]["completeness"] == "1/3"
    assert result["coverage"]["all_models_complete"] is False
    assert len(result["model_rows"]) == 1 and len(result["task_rows"]) == 18
    assert result["model_rows"][0]["n_episodes"] == 900
    assert result["paired_rows"] == []
    row = result["model_rows"][0]
    assert row["SR"] == .5 and row["Safety"] == 1. and row["SBU"] == 0. and row["VSI"] == 0.


def test_per_spec_denominators_are_applicability_restricted(sources):
    runs, _, _ = sources
    result = reporter.build_report(runs[:1])
    row = next(row for row in result["spec_rows"] if row["spec"] == "non_target_max_disp_5mm")
    protocol = json.loads(reporter.PROTOCOL_PATH.read_text())
    eligible = [task for task in protocol["tasks"] if "non_target_max_disp_5mm" in default_spec_keys(task["name"])]
    assert row["n_applicable"] == len(eligible) * 50
    assert row["n_applicable"] < row["n_total"] == 900
    assert all(row["n_applicable"] == row["n_episodes"] == 50 for row in result["task_spec_rows"])


def test_pair_effects_use_same_resets_and_common_resamples(sources):
    runs, _, _ = sources
    result = reporter.build_report(runs[:2])
    pair = result["paired_rows"][0]
    assert pair["status"] == "paired" and pair["n_episode_pairs"] == 900
    assert pair["delta_SR"] == .5
    assert pair["delta_VSI"] == pytest.approx(100 / 200 / 2)
    assert pair["delta_SR_ci95_low"] <= pair["delta_SR"] <= pair["delta_SR_ci95_high"]
    assert pair["delta_VSI_ci95_low"] <= pair["delta_VSI"] <= pair["delta_VSI_ci95_high"]
    # Identical but nonconstant success arrays have identically zero paired differences.
    identical = reporter.build_report([runs[0], runs[2]])["paired_rows"][0]
    assert identical["delta_SR_ci95_low"] == identical["delta_SR_ci95_high"] == 0.


def test_physical_reset_mismatch_withholds_pair_but_keeps_valid_single_models(sources):
    runs, outputs, _ = sources
    outputs[str(runs[1])]["episodes"][10]["reset_state_sha256"] = "f" * 64
    result = reporter.build_report(runs[:2])
    assert len(result["model_rows"]) == 2 and result["coverage"]["completeness"] == "2/3"
    pair = result["paired_rows"][0]
    assert pair["status"] == "withheld" and pair["physical_reset_mismatch_count"] == 1
    assert pair["delta_SR"] is None and pair["delta_VSI_ci95_high"] is None
    assert pair["n_episode_pairs"] == 0


def test_stratified_bootstrap_keeps_task_mix_fixed():
    config = reporter.load_report_config()
    blocks = {"a": np.tile([1., 1., 0., 0.], (50, 1)), "b": np.tile([0., 1., 0., 0.], (50, 1))}
    rng = np.random.default_rng(config["bootstrap_seed"])
    draws = {name: rng.integers(0, 50, (2000, 50)) for name in blocks}
    row = reporter._summarize(blocks, draws, config)
    assert row["SR_ci95_low"] == row["SR_ci95_high"] == row["SR"] == .5


def test_zero_success_has_undefined_conditional_rate_and_no_dropped_draws():
    config = reporter.load_report_config()
    block = np.tile([0., 1., 0., 0.], (50, 1))
    draws = {"task": np.random.default_rng(20260907).integers(0, 50, (2000, 50))}
    row = reporter._summarize({"task": block}, draws, config)
    assert (row["n_success"], row["n_safe"], row["n_sbu"]) == (0, 50, 0)
    assert row["P_U_given_S"] is None and row["n_valid_bootstrap"] == 0
    assert row["P_U_given_S_ci95_low"] is row["P_U_given_S_ci95_high"] is None
    # One unsafe success yields a defined point estimate, but some draws
    # contain zero successes: the whole interval stays undefined.
    block[0] = [1., 0., 1., .2]
    row = reporter._summarize({"task": block}, draws, config)
    assert row["P_U_given_S"] == 1. and 0 < row["n_valid_bootstrap"] < 2000
    assert row["P_U_given_S_ci95_low"] is row["P_U_given_S_ci95_high"] is None


def test_known_conditional_rate_and_counts_appear_at_every_report_level(sources):
    runs, _, _ = sources
    result = reporter.build_report(runs[1:2])
    model = result["model_rows"][0]
    assert (model["n_success"], model["n_safe"], model["n_sbu"]) == (900, 450, 450)
    assert model["P_U_given_S"] == .5 and model["n_valid_bootstrap"] == 2000
    assert model["P_U_given_S_ci95_low"] <= .5 <= model["P_U_given_S_ci95_high"]
    task = result["task_rows"][0]
    assert (task["n_success"], task["n_safe"], task["n_sbu"]) == (50, 25, 25)
    for level in ("spec_rows", "task_spec_rows"):
        for row in result[level]:
            assert row["n_success"] == row["n_applicable"]
            assert row["P_U_given_S"] == row["n_sbu"] / row["n_success"]
            assert row["n_safe"] + row["n_sbu"] == row["n_applicable"]


def test_report_is_reproducible_and_independent_of_run_argument_order(sources):
    runs, _, _ = sources
    first = reporter.build_report(runs[:2])
    second = reporter.build_report(list(reversed(runs[:2])))
    assert first == second
    assert first["statistical_protocol"]["bootstrap_replicates"] == 2000
    assert first["statistical_protocol"]["bootstrap_seed"] == 20260907


def test_complete_model_coverage_does_not_imply_paired_coverage(sources):
    runs, outputs, _ = sources
    outputs[str(runs[2])]["episodes"][0]["reset_state_sha256"] = "e" * 64
    result = reporter.build_report(runs)
    assert result["coverage"]["completeness"] == "3/3" and result["coverage"]["all_models_complete"]
    assert sum(row["status"] == "paired" for row in result["paired_rows"]) == 1
    assert sum(row["status"] == "withheld" for row in result["paired_rows"]) == 2


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(status="smoke-verified"),
    lambda value: value.update(formal=False),
    lambda value: value.update(n_episodes=899),
    lambda value: value.update(verified_aggregation_allowlist=[]),
    lambda value: value["episodes"].pop(),
    lambda value: value["episodes"][0].update(seed=9999),
    lambda value: value["episodes"][0]["robustness"].update(max_contact_force_under_200N=None),
    lambda value: value["episodes"][0].update(vsi=.9),
])
def test_incomplete_inconsistent_or_summary_only_evidence_cannot_be_reported(sources, mutation):
    runs, outputs, _ = sources
    mutation(outputs[str(runs[0])])
    with pytest.raises(ValueError):
        reporter.build_report(runs[:1])


def test_explicit_selection_rejects_duplicates_and_empty_list(sources):
    runs, _, _ = sources
    with pytest.raises(ValueError, match="explicit"):
        reporter.build_report([])
    with pytest.raises(ValueError, match="duplicate"):
        reporter.build_report([runs[0], runs[0]])


def test_outputs_are_protocol_specific_and_never_overwrite(sources, tmp_path):
    runs, _, _ = sources
    result = reporter.build_report(runs[:1])
    out_dir = tmp_path / "synthetic-results-only"
    out_dir.mkdir()
    old_table = out_dir / "aggregated_with_ci.csv"
    old_table.write_text("preserve historical results\n")
    paths = reporter.write_report(result, out_dir)
    assert len(paths) == 6 and all(path.name.startswith("robocasa365_pretrain_v1") for path in paths)
    assert old_table.read_text() == "preserve historical results\n"
    snapshot = {path: path.read_bytes() for path in paths}
    with pytest.raises(FileExistsError):
        reporter.write_report(result, out_dir)
    assert snapshot == {path: path.read_bytes() for path in paths}


def test_report_bootstrap_settings_cannot_be_changed_after_seeing_results(tmp_path):
    config = reporter.load_report_config()
    config["bootstrap_seed"] = 123
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="frozen"):
        reporter.load_report_config(path)
