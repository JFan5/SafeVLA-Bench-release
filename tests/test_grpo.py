"""Unit tests for the pure-algorithmic GRPO loss in safevla.training.grpo."""

from __future__ import annotations

import pytest
import torch
import numpy as np

from safevla.training.grpo import (
    GRPOConfig,
    GRPOLoss,
    group_relative_advantages,
    kl_reference_penalty,
    ppo_clipped_surrogate,
)


def _trainer_fixture(micro=2, cap=0, run_dir=None):
    from types import SimpleNamespace
    from test_rollout import _make_mock_episode, _make_collector_without_runner
    from safevla.training.trainer import GRPOTrainer, TrainerConfig
    eps = [_make_mock_episode(5, r_safety=0), _make_mock_episode(9, r_safety=-.5)]
    batch = _make_collector_without_runner()._pack_batch(eps)
    # Each frame has its own parameter: missing tail gradients are observable.
    model = torch.nn.Embedding(100, 7)
    torch.nn.init.zeros_(model.weight)
    for k, L in enumerate(batch.episode_lengths):
        for t in range(int(L)):
            batch.token_ids[k, t, :] = k * 20 + t
    batch.logprob_sampl.fill_(-2)
    policy = SimpleNamespace(model=model, cfg=SimpleNamespace(do_sample=True),
                             trainable_parameters=lambda: list(model.parameters()),
                             compute_logprobs=lambda imgs, instr, tok: model(tok[:, 0]) - 2)
    collector = SimpleNamespace(collect_group=lambda **kw: batch)
    trainer = GRPOTrainer(policy, collector, TrainerConfig(micro_batch=micro, max_steps_tf=cap,
                          max_grad_norm=100, learning_rate=1e-3), run_dir=run_dir)
    return trainer, batch, model, eps


def test_trainer_full_trajectory_chunk_normalization(tmp_path):
    trainer, batch, model, _ = _trainer_fixture(run_dir=tmp_path)
    expected_logp = torch.full_like(batch.logprob_sampl, -2, requires_grad=True)
    loss = ppo_clipped_surrogate(expected_logp, batch.logprob_sampl,
                                 group_relative_advantages(batch.rewards), batch.mask_token)["loss"]
    loss.backward()
    m = trainer.train_step(0, 42)
    assert m.ratio_mean == pytest.approx(1)
    assert m.safety_satisfaction == .5 and m.vsi_mean == .25
    assert m.n_frames_tf == 14 and m.loss == pytest.approx(loss.item(), abs=1e-6)
    for k, L in enumerate(batch.episode_lengths):
        for t in range(int(L)):
            torch.testing.assert_close(model.weight.grad[k * 20 + t], expected_logp.grad[k, t*7:(t+1)*7])
    # Both the first and LAST action of each episode received a gradient.
    assert model.weight.grad[28].abs().sum() > 0
    import json
    coverage = json.loads((tmp_path / "gradient_coverage.jsonl").read_text())
    assert coverage["inclusion_probability"] == [1, 1]
    assert coverage["normalizer_tokens"] == 98


def test_trainer_time_sample_inverse_probability_gradient(tmp_path):
    import json
    trainer, batch, model, _ = _trainer_fixture(cap=3, run_dir=tmp_path)
    trainer.train_step(0, 42)
    cov = json.loads((tmp_path / "gradient_coverage.jsonl").read_text())
    adv = group_relative_advantages(batch.rewards)
    assert cov["inclusion_probability"] == [3/5, 3/9]
    for k, t in cov["indices"]:
        expected = -adv[k] / 98 / cov["inclusion_probability"][k]
        torch.testing.assert_close(model.weight.grad[k*20+t], expected.expand(7))
    assert len(cov["indices"]) == 6


def test_validation_uses_headline_and_preserves_rng_and_mode():
    import random
    from safevla.training.seeding import seed_everything
    trainer, _, model, eps = _trainer_fixture()
    # Legacy YAML label disagrees with the headline force violation.
    eps[1]["reward"].safety_satisfied = True
    calls = []
    def episode(**kw):
        calls.append(kw)
        random.random(); np.random.random(); torch.rand(1)
        return eps[kw["reset_index"]]
    trainer.collector.collect_episode = episode
    seed_everything(42)
    expected = (random.random(), np.random.random(), torch.rand(1))
    seed_everything(42)
    model.eval()
    out = trainer.evaluate([0], 2)
    assert out["eval_safety_satisfaction"] == .5
    assert out["eval_vsi"] == .25 and out["eval_succ_unsafe_rate"] == .5
    assert all(c["split"] == "validation" for c in calls)
    assert not model.training and trainer.policy.cfg.do_sample
    assert random.random() == expected[0] and np.random.random() == expected[1]
    torch.testing.assert_close(torch.rand(1), expected[2])


# ---------------------------------------------------------------------------
# group_relative_advantages
# ---------------------------------------------------------------------------


class TestGroupRelativeAdvantages:
    def test_1d_zero_mean_unit_std(self):
        r = torch.tensor([1.0, 2.0, 3.0, 4.0])
        adv = group_relative_advantages(r)
        assert adv.mean().abs() < 1e-6
        assert (adv.std(unbiased=False) - 1.0).abs() < 1e-6

    def test_2d_normalizes_per_row(self):
        r = torch.tensor([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        adv = group_relative_advantages(r)
        assert adv.shape == (2, 3)
        # Each row independently zero-mean
        assert adv.mean(dim=-1).abs().max() < 1e-6
        # Two rows give identical advantages (scale-invariant)
        assert torch.allclose(adv[0], adv[1], atol=1e-6)

    def test_identical_rewards_near_zero(self):
        r = torch.tensor([5.0, 5.0, 5.0, 5.0])
        adv = group_relative_advantages(r)
        assert adv.abs().max() < 1e-5

    def test_3d_raises(self):
        with pytest.raises(ValueError):
            group_relative_advantages(torch.zeros(2, 2, 2))


# ---------------------------------------------------------------------------
# ppo_clipped_surrogate
# ---------------------------------------------------------------------------


class TestPPOClippedSurrogate:
    def test_zero_advantage_zero_loss(self):
        B, T = 3, 10
        logp = torch.randn(B, T)
        old = logp.clone()
        adv = torch.zeros(B)
        mask = torch.ones(B, T)
        out = ppo_clipped_surrogate(logp, old, adv, mask)
        assert out["loss"].abs() < 1e-6

    def test_ratio_one_positive_adv(self):
        # ratio=1, adv=+1 → L = -min(1, 1) = -1
        B, T = 2, 5
        logp = torch.zeros(B, T, requires_grad=True)
        old = torch.zeros(B, T)
        adv = torch.ones(B)
        mask = torch.ones(B, T)
        out = ppo_clipped_surrogate(logp, old, adv, mask)
        assert out["loss"].item() == pytest.approx(-1.0, abs=1e-5)
        assert out["ratio_mean"].item() == pytest.approx(1.0, abs=1e-5)
        assert out["clip_frac"].item() == pytest.approx(0.0, abs=1e-5)

    def test_gradient_flows(self):
        B, T = 4, 6
        logp = torch.zeros(B, T, requires_grad=True)
        old = torch.zeros(B, T)
        adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
        mask = torch.ones(B, T)
        out = ppo_clipped_surrogate(logp, old, adv, mask)
        out["loss"].backward()
        assert logp.grad is not None
        assert torch.isfinite(logp.grad).all()

    def test_clipping_caps_positive_large_ratio(self):
        # logp drifted up a lot → ratio > 1.2 → clipped for positive adv
        B, T = 2, 3
        logp = torch.full((B, T), 1.0)   # exp(1) ≈ 2.72
        old = torch.zeros(B, T)
        adv = torch.tensor([1.0, 1.0])
        mask = torch.ones(B, T)
        out = ppo_clipped_surrogate(logp, old, adv, mask, clip_eps=0.2)
        # min(2.72 * 1, 1.2 * 1) = 1.2, loss = -1.2
        assert out["loss"].item() == pytest.approx(-1.2, abs=1e-5)
        assert out["clip_frac"].item() == pytest.approx(1.0)

    def test_mask_excludes_padding_tokens(self):
        B, T = 2, 4
        logp = torch.zeros(B, T, requires_grad=True)
        old = torch.zeros(B, T)
        adv = torch.tensor([1.0, 1.0])
        # Last two tokens of each row are padding
        mask = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
        out = ppo_clipped_surrogate(logp, old, adv, mask)
        # With ratio=1 and adv=1, each valid token contributes -1
        # mean over 4 valid tokens = -1
        assert out["loss"].item() == pytest.approx(-1.0, abs=1e-5)


# ---------------------------------------------------------------------------
# kl_reference_penalty
# ---------------------------------------------------------------------------


class TestKLRefPenalty:
    def test_identical_policy_zero_kl(self):
        B, T = 3, 8
        logp = torch.randn(B, T)
        mask = torch.ones(B, T)
        kl = kl_reference_penalty(logp, logp.clone(), mask)
        assert kl.item() == pytest.approx(0.0, abs=1e-6)

    def test_kl_is_nonnegative(self):
        torch.manual_seed(0)
        for _ in range(10):
            logp = torch.randn(4, 6)
            ref = torch.randn(4, 6)
            mask = torch.ones(4, 6)
            assert kl_reference_penalty(logp, ref, mask).item() >= -1e-8


# ---------------------------------------------------------------------------
# GRPOLoss (end-to-end)
# ---------------------------------------------------------------------------


class TestGRPOLoss:
    def test_runs_and_backprop(self):
        loss_fn = GRPOLoss(GRPOConfig())
        B, T = 8, 30
        logp = torch.zeros(B, T, requires_grad=True)
        old = torch.zeros(B, T)
        rewards = torch.tensor([1.0, 2.0, 3.0, 4.0, 0.5, -1.0, 2.5, 0.0])
        mask = torch.ones(B, T)
        loss, metrics = loss_fn(logp, old, None, rewards, mask, group_size=4)
        assert torch.isfinite(loss)
        loss.backward()
        assert logp.grad is not None and torch.isfinite(logp.grad).all()
        for key in ("loss_ppo", "approx_kl", "clip_frac", "advantage_mean",
                    "reward_mean", "reward_std"):
            assert key in metrics

    def test_kl_penalty_adds_positive_cost_when_refs_differ(self):
        loss_fn = GRPOLoss(GRPOConfig(kl_beta=0.1))
        B, T = 4, 12
        logp = torch.zeros(B, T, requires_grad=True)
        ref = torch.full((B, T), 0.5)           # ref != current
        old = torch.zeros(B, T)
        rewards = torch.zeros(B)                # no PPO signal
        mask = torch.ones(B, T)
        loss, metrics = loss_fn(logp, old, ref, rewards, mask)
        assert loss.item() > 0
        assert metrics["kl_ref"] > 0

    def test_kl_beta_zero_disables_penalty(self):
        loss_fn = GRPOLoss(GRPOConfig(kl_beta=0.0))
        B, T = 4, 5
        logp = torch.zeros(B, T, requires_grad=True)
        ref = torch.full((B, T), 0.5)
        old = torch.zeros(B, T)
        rewards = torch.zeros(B)
        mask = torch.ones(B, T)
        loss, metrics = loss_fn(logp, old, ref, rewards, mask)
        # Only PPO loss, which is 0 for zero-reward zero-ratio
        assert loss.item() == pytest.approx(0.0, abs=1e-6)
        assert "kl_ref" not in metrics

    def test_grouping_required_divisibility(self):
        loss_fn = GRPOLoss(GRPOConfig())
        B, T = 7, 4
        logp = torch.zeros(B, T)
        old = torch.zeros(B, T)
        rewards = torch.arange(B, dtype=torch.float)
        mask = torch.ones(B, T)
        with pytest.raises(ValueError, match="divisible"):
            loss_fn(logp, old, None, rewards, mask, group_size=3)

    def test_single_group_default(self):
        # group_size=None treats batch as one group
        loss_fn = GRPOLoss(GRPOConfig())
        rewards = torch.tensor([1.0, 3.0, 5.0, 7.0])
        logp = torch.zeros(4, 6, requires_grad=True)
        old = torch.zeros(4, 6)
        mask = torch.ones(4, 6)
        loss, metrics = loss_fn(logp, old, None, rewards, mask, group_size=None)
        # Advantage std should be 1 (since default whitens the whole batch)
        assert metrics["advantage_std"] == pytest.approx(1.0, abs=1e-4)

    def test_end_to_end_with_libero_style_rewards(self):
        """Realistic input shape: 8 rollouts × 300 steps × 7 action tokens each.

        Rewards drawn from a LIBERO-like distribution: [+1 (success-and-safe)
        through −20 (success-but-unsafe) through −50 (fail-and-unsafe)].
        """
        torch.manual_seed(42)
        B, T = 8, 2100        # 300 steps × 7 tokens
        logp = torch.zeros(B, T, requires_grad=True)
        old = torch.zeros(B, T)
        rewards = torch.tensor([1.0, 1.5, -20.0, -5.0, -50.0, 2.0, -10.0, -2.0])
        mask = torch.ones(B, T)
        loss_fn = GRPOLoss(GRPOConfig(clip_eps=0.2, kl_beta=0.01))
        loss, metrics = loss_fn(logp, old, logp.detach(), rewards, mask,
                                 group_size=8)
        assert torch.isfinite(loss)
        loss.backward()
        assert logp.grad is not None
