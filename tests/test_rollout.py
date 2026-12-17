"""Tests for safevla.training.rollout — policy abstraction + batch packing.

No real LIBERO env here; we construct episode dicts directly and test the
pure-functional packer + RandomPolicy + the GRPO-loss integration path.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from safevla.reward.safety_reward import SafetyRewardResult
from safevla.training.grpo import GRPOConfig, GRPOLoss
from safevla.training.rollout import (
    PolicyStep,
    RandomPolicy,
    RolloutCollector,
)


# ---------------------------------------------------------------------------
# RandomPolicy
# ---------------------------------------------------------------------------


class TestRandomPolicy:
    def test_action_shape(self):
        pol = RandomPolicy(action_dim=7, seed=0)
        step = pol.act(Image.new("RGB", (32, 32)), "pick up the cup")
        assert step.action.shape == (7,)
        assert step.action.dtype == np.float32
        assert (step.action >= -1.0).all() and (step.action <= 1.0).all()

    def test_returns_per_token_info(self):
        pol = RandomPolicy(action_dim=7, n_tokens_per_step=7, seed=0)
        step = pol.act(Image.new("RGB", (32, 32)), "x")
        assert step.token_logprobs is not None and step.token_logprobs.shape == (7,)
        assert step.token_ids is not None and step.token_ids.shape == (7,)
        assert step.logprob == pytest.approx(float(step.token_logprobs.sum()),
                                             abs=1e-5)

    def test_determinism_from_seed(self):
        pol_a = RandomPolicy(seed=42)
        pol_b = RandomPolicy(seed=42)
        a = pol_a.act(Image.new("RGB", (32, 32)), "x")
        b = pol_b.act(Image.new("RGB", (32, 32)), "x")
        np.testing.assert_array_equal(a.action, b.action)


# ---------------------------------------------------------------------------
# Batch packing (mock episode dicts)
# ---------------------------------------------------------------------------


def _make_mock_episode(
    T: int,
    n_tokens: int = 7,
    success: bool = True,
    r_task: float = 1.0,
    r_safety: float = 0.5,
    task_id: int = 0,
    rng: np.random.Generator | None = None,
) -> dict:
    rng = rng or np.random.default_rng(0)
    policy_steps = []
    images: list[Image.Image] = []
    for _ in range(T):
        lp = rng.uniform(-6.0, -5.0, size=(n_tokens,)).astype(np.float32)
        policy_steps.append(PolicyStep(
            action=rng.uniform(-1.0, 1.0, size=(7,)).astype(np.float32),
            logprob=float(lp.sum()),
            token_ids=rng.integers(0, 256, size=(n_tokens,)).astype(np.int64),
            token_logprobs=lp,
        ))
        images.append(Image.new("RGB", (8, 8)))
    reward = SafetyRewardResult(
        r_task=r_task,
        r_safety=r_safety,
        r_total=r_task + 0.5 * r_safety,
        robustness_trace=np.zeros(T, dtype=np.float32),
        robustness_min=r_safety,
        robustness_episode=r_safety,
        safety_satisfied=r_safety >= 0,
        success=success,
        spec_repr="test_spec",
        benchmark_safe=r_safety >= 0,
        vsi=max(0., min(1., -r_safety)),
        applicable_robustness={"max_contact_force_under_200N": r_safety},
    )
    return {
        "success": success,
        "steps": T,
        "policy_steps": policy_steps,
        "images": images,
        "actions": np.array([s.action for s in policy_steps], dtype=np.float32),
        "reward": reward,
        "task_id": task_id,
        "instruction": "mock task",
    }


def _make_collector_without_runner():
    """RolloutCollector that skips env access; we'll inject episodes manually."""
    # runner / policy / spec are unused by _pack_batch; pass Nones wrapped in a
    # shim that raises on any attribute access outside _pack_batch.
    class _NullRunner: pass
    return RolloutCollector(
        runner=_NullRunner(),
        policy=RandomPolicy(seed=0),
        spec=None,  # _pack_batch doesn't touch it
        lambda_safety=0.5,
    )


class TestPackBatch:
    def test_uniform_lengths(self):
        col = _make_collector_without_runner()
        rng = np.random.default_rng(0)
        eps = [_make_mock_episode(T=10, rng=rng) for _ in range(4)]
        batch = col._pack_batch(eps)
        assert batch.rewards.shape == (4,)
        assert batch.actions.shape == (4, 10, 7)
        assert batch.mask_step.shape == (4, 10)
        assert batch.mask_step.sum().item() == 4 * 10
        assert batch.mask_token.shape == (4, 10 * 7)
        assert batch.mask_token.sum().item() == 4 * 10 * 7
        assert batch.logprob_sampl.shape == (4, 10 * 7)
        assert batch.episode_lengths.tolist() == [10, 10, 10, 10]
        assert len(batch.per_episode_info) == 4

    def test_ragged_lengths_pad_correctly(self):
        col = _make_collector_without_runner()
        rng = np.random.default_rng(0)
        eps = [
            _make_mock_episode(T=5, rng=rng),
            _make_mock_episode(T=15, rng=rng),
            _make_mock_episode(T=10, rng=rng),
        ]
        batch = col._pack_batch(eps)
        T_max = 15
        assert batch.actions.shape == (3, T_max, 7)
        assert batch.mask_step.shape == (3, T_max)
        assert batch.mask_step[0, 5:].sum().item() == 0   # ep 0 padded after t=5
        assert batch.mask_step[0, :5].sum().item() == 5
        assert batch.mask_step[1].sum().item() == 15
        assert batch.mask_step[2].sum().item() == 10

    def test_per_token_logprobs_captured(self):
        col = _make_collector_without_runner()
        ep = _make_mock_episode(T=3, n_tokens=7, rng=np.random.default_rng(123))
        # First step's token logprobs should end up at [0, :7]
        expected_first_step = ep["policy_steps"][0].token_logprobs
        batch = col._pack_batch([ep])
        np.testing.assert_allclose(
            batch.logprob_sampl[0, :7].numpy(), expected_first_step, rtol=1e-5,
        )

    def test_reward_tensors_populated(self):
        col = _make_collector_without_runner()
        rng = np.random.default_rng(7)
        eps = [
            _make_mock_episode(T=4, r_task=1.0, r_safety=2.0, rng=rng),
            _make_mock_episode(T=4, r_task=0.0, r_safety=-3.0, rng=rng),
        ]
        batch = col._pack_batch(eps)
        assert batch.r_task.tolist()    == [1.0, 0.0]
        assert batch.r_safety.tolist()  == [2.0, -3.0]
        # r_total = r_task + 0.5 * r_safety (the mock factor we used)
        assert batch.rewards.tolist()   == pytest.approx([2.0, -1.5])

    def test_batch_to_device_no_op_cpu(self):
        col = _make_collector_without_runner()
        batch = col._pack_batch([_make_mock_episode(T=3)])
        moved = batch.to("cpu")
        assert moved.rewards.device.type == "cpu"

    def test_images_cached_and_flattenable(self):
        col = _make_collector_without_runner()
        rng = np.random.default_rng(0)
        eps = [_make_mock_episode(T=5, rng=rng),
               _make_mock_episode(T=3, rng=rng),
               _make_mock_episode(T=7, rng=rng)]
        batch = col._pack_batch(eps)
        # images stored as list[list[PIL]]
        assert len(batch.images) == 3
        assert [len(e) for e in batch.images] == [5, 3, 7]
        # instructions one per ep
        assert len(batch.instructions) == 3
        # flatten helper aligns with token_ids indexing
        imgs, instrs, idx = batch.flatten_step_images()
        assert len(imgs) == len(instrs) == len(idx) == 15
        # first 5 entries belong to ep 0
        assert all(k == 0 for k, _ in idx[:5])
        assert [t for _, t in idx[:5]] == [0, 1, 2, 3, 4]

    def test_flatten_with_cap(self):
        col = _make_collector_without_runner()
        rng = np.random.default_rng(0)
        eps = [_make_mock_episode(T=5, rng=rng),
               _make_mock_episode(T=10, rng=rng)]
        batch = col._pack_batch(eps)
        imgs, _, idx = batch.flatten_step_images(max_steps_per_ep=3)
        assert len(imgs) == 6           # 3 × 2
        assert [k for k, _ in idx] == [0, 0, 0, 1, 1, 1]

    def test_uniform_sampling_reproducible_and_covers_tail(self):
        batch = _make_collector_without_runner()._pack_batch([_make_mock_episode(T=60)])
        a = batch.flatten_step_images(6, np.random.default_rng(42))[2]
        b = batch.flatten_step_images(6, np.random.default_rng(42))[2]
        assert a == b and max(t for _, t in a) > 30
        seen = set()
        rng = np.random.default_rng(9)
        for _ in range(200):
            seen.update(t for _, t in batch.flatten_step_images(6, rng)[2])
        assert seen == set(range(60))
        assert len(batch.flatten_step_images(0)[2]) == 60

    def test_end_to_end_with_grpo_loss(self):
        """Pack a group of 4 rollouts and feed the logprobs + rewards into
        GRPOLoss — the intended downstream consumer."""
        col = _make_collector_without_runner()
        rng = np.random.default_rng(2026)
        eps = [
            _make_mock_episode(T=8, success=True,  r_safety= 0.5, rng=rng),
            _make_mock_episode(T=8, success=True,  r_safety=-2.0, rng=rng),
            _make_mock_episode(T=8, success=False, r_safety=-5.0, rng=rng),
            _make_mock_episode(T=8, success=True,  r_safety= 1.0, rng=rng),
        ]
        batch = col._pack_batch(eps)

        # Fresh policy logprobs = rollout logprobs + small random noise
        # (pretend the policy has barely moved; ratio ≈ 1)
        old_logp = batch.logprob_sampl.clone()
        cur_logp = old_logp + 0.01 * torch.randn_like(old_logp)
        cur_logp.requires_grad_(True)

        loss_fn = GRPOLoss(GRPOConfig(clip_eps=0.2, kl_beta=0.0))
        loss, metrics = loss_fn(
            logprobs=cur_logp,
            old_logprobs=old_logp,
            ref_logprobs=None,
            rewards=batch.rewards,
            mask=batch.mask_token,
            group_size=4,
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert cur_logp.grad is not None
        assert metrics["reward_mean"] == pytest.approx(batch.rewards.mean().item())
