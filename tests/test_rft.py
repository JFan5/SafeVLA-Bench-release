"""CPU tests for safevla.training.rft — episode persistence, arm selection, SFT loop."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from safevla.training.rft import (
    load_frames, make_batches, read_index, run_sft, save_episode, select_episodes,
)
from test_rollout import _make_mock_episode


def _row(file, task_id, success, safe, margin):
    return {"file": file, "task_id": task_id, "success": success, "benchmark_safe": safe,
            "margin": margin, "instruction": f"task {task_id}"}


def test_save_episode_round_trip(tmp_path):
    ep = _make_mock_episode(5, r_safety=-0.25, task_id=3)
    ep["reset"] = {"split": "train", "index": 7, "sha256": "abc"}
    row = save_episode(tmp_path / "e.npz", ep)
    assert row["success"] and not row["benchmark_safe"]
    assert row["vsi"] == 0.25 and row["margin"] == -0.25 and row["task_id"] == 3
    assert row["reset"]["index"] == 7
    frames = load_frames(row)
    assert len(frames) == 5
    img, instr, tok = frames[2]
    assert img.size == (8, 8) and instr == "mock task"
    np.testing.assert_array_equal(tok, ep["policy_steps"][2].token_ids)
    (tmp_path / "index.jsonl").write_text(json.dumps(row) + "\n")
    assert read_index([tmp_path])[0]["file"] == row["file"]


def test_save_episode_requires_tokens_and_headline_safety(tmp_path):
    ep = _make_mock_episode(3)
    ep["policy_steps"][1].token_ids = None
    with pytest.raises(ValueError, match="token ids"):
        save_episode(tmp_path / "a.npz", ep)
    ep = _make_mock_episode(3)
    ep["reward"].benchmark_safe = None
    with pytest.raises(ValueError, match="headline"):
        save_episode(tmp_path / "b.npz", ep)


def test_selection_equal_sizes_and_rules():
    rows = []
    # task 0: 4 safe successes (margins .1 .4 .2 .3), 2 unsafe successes, 1 failure
    for i, m in enumerate([.1, .4, .2, .3]):
        rows.append(_row(f"t0_safe{i}", 0, True, True, m))
    rows += [_row("t0_unsafe0", 0, True, False, -.5), _row("t0_unsafe1", 0, True, False, -.9),
             _row("t0_fail", 0, False, True, .7)]
    # task 1: no safe successes → contributes nothing to any arm
    rows += [_row("t1_unsafe", 1, True, False, -.1), _row("t1_fail", 1, False, False, -.2)]

    c = select_episodes(rows, "C", 0.5, seed=0)
    assert [r["file"] for r in c] == ["t0_safe1", "t0_safe3"]          # top-2 margins
    d = select_episodes(rows, "D", 0.5, seed=0)
    b = select_episodes(rows, "B", 0.5, seed=0)
    assert len(b) == len(c) == len(d) == 2
    assert all(r["benchmark_safe"] and r["success"] for r in d)
    assert all(r["success"] for r in b)
    assert all(r["task_id"] == 0 for r in b + c + d)
    assert select_episodes(rows, "B", 0.5, seed=0) == b                   # deterministic
    assert len(select_episodes(rows, "D", 1.0, seed=0)) == 4
    with pytest.raises(ValueError):
        select_episodes(rows, "A", 0.5, seed=0)


def test_batches_never_mix_instructions():
    frames = [(None, f"task {i % 3}", np.zeros(7, dtype=np.int64)) for i in range(20)]
    batches = make_batches(frames, micro=4, rng=np.random.default_rng(0))
    assert sum(len(b) for b in batches) == 20
    assert all(len({f[1] for f in b}) == 1 for b in batches)
    assert max(len(b) for b in batches) == 4


def _fake_policy():
    # One embedding row per token id; loss = -(emb[tok] - 2) so the gradient of
    # every selected token row is observable.
    model = torch.nn.Embedding(50, 1)
    torch.nn.init.zeros_(model.weight)
    lm = SimpleNamespace(save_pretrained=lambda p: (__import__("pathlib").Path(p) / "adapter_model.safetensors").touch())
    return model, SimpleNamespace(
        model=SimpleNamespace(language_model=lm),
        trainable_parameters=lambda: list(model.parameters()),
        compute_logprobs=lambda imgs, instr, tok: model(tok).squeeze(-1) - 2,
    )


def test_run_sft_updates_every_selected_token(tmp_path):
    model, policy = _fake_policy()
    frames = [(None, "task 0", np.array([i, i + 1], dtype=np.int64)) for i in range(0, 10, 2)]
    frames += [(None, "task 1", np.array([20 + i], dtype=np.int64)) for i in range(3)]
    losses = run_sft(policy, frames, tmp_path, epochs=2, micro=2, accum=2, learning_rate=0.1, seed=0)
    assert len(losses) == 2 and losses[1] < losses[0]
    used = {int(t) for _, _, tok in frames for t in tok}
    for i in range(50):
        assert (model.weight[i].item() != 0) == (i in used)
    assert (tmp_path / "checkpoints" / "epoch1" / "adapter_model.safetensors").is_file()
    assert (tmp_path / "checkpoints" / "epoch2").is_dir()
    log = [json.loads(l) for l in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert log[-1]["epoch"] == 2 and log[-1]["n_frames"] == len(frames)
    with pytest.raises(ValueError):
        run_sft(policy, [], tmp_path, epochs=1, micro=2, accum=1, learning_rate=0.1, seed=0)
