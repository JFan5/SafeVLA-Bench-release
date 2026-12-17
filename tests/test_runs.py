"""Tests for safevla.training.runs — run-directory scaffolding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from safevla.training.runs import (
    create_run,
    iter_train_log,
    log_train_step,
    make_run_id,
)


@pytest.fixture
def tmp_cfg(tmp_path) -> Path:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("test_key: 1\n")
    return cfg


def test_make_run_id_format():
    rid = make_run_id()
    assert len(rid) >= 15               # YYYYmmdd_HHMMSS
    rid2 = make_run_id("my_exp")
    assert rid2.startswith("my_exp_")


def test_create_run_builds_full_dir(tmp_path, tmp_cfg):
    rd = create_run(tmp_cfg, run_id="testrun", root_dir=tmp_path)
    assert rd.exists()
    # Required artifacts
    for name in ("config.yaml", "git_info.txt", "git_diff.patch",
                 "pip_freeze.txt", "gpu_info.txt", "meta.json",
                 "train_log.jsonl"):
        assert (rd / name).exists(), f"missing {name}"
    assert (rd / "checkpoints").is_dir()
    assert (rd / "evals").is_dir()

    # Config frozen
    assert (rd / "config.yaml").read_text() == tmp_cfg.read_text()

    # Meta has the fields we need to reproduce
    meta = json.loads((rd / "meta.json").read_text())
    for key in ("run_id", "run_dir", "config_path", "launched_at", "git"):
        assert key in meta
    from datetime import datetime
    assert datetime.fromisoformat(meta["launched_at"]).tzinfo is not None


def test_create_run_refuses_non_empty_dir(tmp_path, tmp_cfg):
    (tmp_path / "dup" / "checkpoints").mkdir(parents=True)
    (tmp_path / "dup" / "junk.txt").write_text("x")
    with pytest.raises(FileExistsError):
        create_run(tmp_cfg, run_id="dup", root_dir=tmp_path)


def test_log_train_step_roundtrip(tmp_path, tmp_cfg):
    rd = create_run(tmp_cfg, run_id="r1", root_dir=tmp_path)
    log_train_step(rd, step=1, loss=1.5, kl=0.01)
    log_train_step(rd, step=2, loss=1.2, kl=0.02)
    rows = list(iter_train_log(rd))
    assert len(rows) == 2
    assert rows[0]["step"] == 1
    assert rows[1]["loss"] == 1.2
    assert "t" in rows[0]              # timestamp auto-injected


def test_missing_config_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_run(tmp_path / "nonexistent.yaml", root_dir=tmp_path)


def test_log_train_step_without_wandb_run_is_safe(tmp_path, tmp_cfg):
    """Regression: log_train_step should never raise when no wandb.run is
    active (the cloud-mirror path must be strictly optional)."""
    rd = create_run(tmp_cfg, run_id="r_nowand", root_dir=tmp_path)
    # No wandb_project passed → no wandb.run. This call must still work.
    log_train_step(rd, step=1, loss=0.5, kind="train")
    rows = list(iter_train_log(rd))
    assert len(rows) == 1 and rows[0]["loss"] == 0.5
