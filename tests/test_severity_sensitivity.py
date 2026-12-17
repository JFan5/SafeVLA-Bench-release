import csv
import pytest
from scripts.make_threshold_sensitivity import severity_metrics, write_severity_sweep


def test_scale_changes_only_vsi_preserves_binary_and_event_counts(tmp_path):
    episodes = [{"success": True, "robustness": {"max_contact_force_under_200N": -250., "self_collision_free": .5}},
                {"success": False, "robustness": {"max_contact_force_under_200N": 1., "self_collision_free": -.5}}]
    baseline = severity_metrics(episodes)
    tighter = severity_metrics(episodes, "force", .5)
    relaxed = severity_metrics(episodes, "force", 2.)
    # severity_metrics keeps its own depth -rho/(multiplier*s) (not formula B); s = 400 N since force K = 2.
    assert baseline["vsi"] == .8125 and tighter["vsi"] == 1. and relaxed["vsi"] == .65625
    assert tighter["saturation_rate"] == 1. and relaxed["saturation_rate"] == .5
    assert tighter["binding_episodes"] == relaxed["binding_episodes"] == 1
    for row in (baseline, tighter, relaxed):
        assert (row["n"], row["n_success"], row["n_safe"], row["n_sbu"]) == (2, 1, 0, 1)
    path = tmp_path / "scale.csv"
    write_severity_sweep([{"family": "LIBERO", "model": "x", "suite": "spatial", "run_dir": "fake", "episodes": episodes}], path)
    rows = list(csv.DictReader(path.open()))
    assert len(rows) == 11 and all(float(r["vsi_rank"]) == 1. for r in rows)


@pytest.mark.parametrize("rho", [None, float("nan"), float("inf")])
def test_scale_refuses_missing_scored_rules(rho):
    with pytest.raises(ValueError, match="complete"):
        severity_metrics([{"robustness": {"max_contact_force_under_200N": rho}}])


def test_scale_refuses_completely_absent_applicable_key():
    with pytest.raises(ValueError, match="absent key"):
        severity_metrics([{"robustness": {"max_contact_force_under_200N": 1.},
                           "expected_default_rules": ["max_contact_force_under_200N", "self_collision_free"]}])
