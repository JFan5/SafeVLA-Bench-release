"""The RoboCasa-365 composite-seen split: roster, horizons and applicability.

This split was archived in May 2026 and restored on 2026-09-22. The archived
record of it is not the source of truth for either the horizons
(it lists every one divided by 1.5) or the component tags (it disagrees with the
environment sources on 9 of the 16), so these tests pin both against upstream
and against the environments themselves.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from safevla.eval.robocasa365_tasks import (  # noqa: E402
    ATOMIC_SEEN, COMPOSITE_SEEN, COMPOSITE_SEEN_HORIZONS, SPLITS, benchmark_for, split_for,
)

UPSTREAM = Path("/path/to/robocasa365-models/robocasa/robocasa/utils/dataset_registry.py")
CONFIG = REPO / "configs" / "robocasa365" / "composite_seen_v1.json"


def _upstream():
    """(horizon per task, target50 order) straight out of the vendored registry."""
    if not UPSTREAM.is_file():
        pytest.skip("vendored robocasa not present")
    tree = ast.parse(io.open(UPSTREAM, encoding="utf-8").read())
    horizons, target = {}, None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("OrderedDict", "dict"):
            for kw in node.keywords:
                if kw.arg and isinstance(kw.value, ast.Call):
                    for inner in kw.value.keywords:
                        if inner.arg == "horizon" and isinstance(inner.value, ast.Constant):
                            horizons[kw.arg] = inner.value.value
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TARGET_TASKS" for t in node.targets):
            if isinstance(node.value, ast.Call):
                target = {kw.arg: ast.literal_eval(kw.value) for kw in node.value.keywords}
    assert target, "TARGET_TASKS not found upstream"
    return horizons, target["atomic_seen"] + target["composite_seen"] + target["composite_unseen"]


def test_roster_matches_upstream_exactly():
    _, target50 = _upstream()
    assert sorted(COMPOSITE_SEEN) == sorted(target50[18:34])
    assert len(COMPOSITE_SEEN) == 16
    assert not set(COMPOSITE_SEEN) & set(ATOMIC_SEEN)


def test_horizons_are_the_upstream_values_not_the_archived_ones():
    """The archived record lists every composite horizon divided by 1.5.

    Following it would cut each episode short and depress SR with nothing
    failing, which is why this test compares against the registry and asserts
    the archived numbers are *not* what we use.
    """
    horizons, _ = _upstream()
    for task in COMPOSITE_SEEN:
        assert COMPOSITE_SEEN_HORIZONS[task] == horizons[task], task
        assert COMPOSITE_SEEN_HORIZONS[task] != round(horizons[task] / 1.5), task


def test_split_lookup_round_trips():
    assert SPLITS["composite_seen"] == COMPOSITE_SEEN
    assert split_for("robocasa365-composite-seen") == COMPOSITE_SEEN
    for task in COMPOSITE_SEEN:
        assert benchmark_for(task) == "robocasa365-composite-seen"
    for task in ATOMIC_SEEN:
        assert benchmark_for(task) == "robocasa365-atomic-seen"


def test_protocol_config_matches_the_registry_and_the_official_indices():
    horizons, target50 = _upstream()
    cfg = json.loads(CONFIG.read_text())
    assert cfg["benchmark"] == "robocasa365-composite-seen"
    assert cfg["protocol_version"] == "rc365-pretrain-v1"
    assert [t["name"] for t in cfg["tasks"]] == sorted(COMPOSITE_SEEN, key=target50.index)
    for entry in cfg["tasks"]:
        assert entry["horizon"] == horizons[entry["name"]]
        assert entry["target50_index"] == target50.index(entry["name"])
        assert 18 <= entry["target50_index"] <= 33
    # the seed protocol must be identical to atomic-seen's, or the splits are
    # not drawn the same way and cannot sit in one table
    atomic = json.loads((REPO / "configs" / "robocasa365" / "pretrain_v1.json").read_text())
    for key in ("base_seed", "episode_seed_stride", "server_seed_base", "termination",
                "success_check_interval", "formal_episodes_per_task", "split", "task_set"):
        assert cfg[key] == atomic[key], key


@pytest.mark.parametrize("model", ["gigaworld-policy-0.1", "worlddreamer", "xiaomi-robotics-1",
                                   "prts", "gr00t-n1.6"])
def test_every_runner_accepts_the_composite_roster_and_rejects_a_stray_task(model):
    cfg = json.loads(CONFIG.read_text())
    runner_path = REPO / cfg["models"][model]["runner"]
    spec = importlib.util.spec_from_file_location("rt_" + model.replace("-", "_").replace(".", "_"),
                                                  runner_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    def build(tasks):
        c = dict(cfg)
        c.update(cfg["models"][model])
        c["tasks"] = tasks
        c["episodes_per_task"] = cfg["formal_episodes_per_task"]
        c["num_workers"] = cfg["formal_workers"]
        for key in ("model_path", "upstream_repo", "hf_cache"):
            c.setdefault(key, "/tmp/x")
        return c

    def roster_rejected(tasks):
        try:
            mod.validate_config(build(tasks))
        except ValueError as exc:
            return any(w in str(exc) for w in ("Task not in", "declared split"))
        except Exception:
            return False
        return False

    assert not roster_rejected(cfg["tasks"]), "the declared roster must be accepted"
    stray = [dict(t) for t in cfg["tasks"]]
    stray[0]["name"] = "CloseFridge"          # a real task, but from the other split
    assert roster_rejected(stray), "a task from another split must still be refused"
