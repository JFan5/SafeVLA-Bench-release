"""GRPO loss for SafeVLA post-training.

Implements the Group Relative Policy Optimization objective (DeepSeek-R1
paper) adapted for VLA closed-loop rollouts. Algorithm-only: no model
loading, no rollout collection, no optimizer — those live elsewhere.

One forward pass:

    logprobs        (B, T)   current policy log π_θ(a_t | s_t)
    old_logprobs    (B, T)   rollout-time log π_{θ_old} (detached)
    ref_logprobs    (B, T)   frozen reference log π_ref (optional, for KL)
    rewards         (B,)     one scalar per rollout (R_task + λ·ρ_safety)
    mask            (B, T)   1 on valid action tokens, 0 on padding
    group_size      int      G; within each group the rewards are mean/std
                             normalized to produce the advantage

    A_i = (r_i − mean_group(r)) / std_group(r)
    ratio_i,t = exp(logp_i,t − old_logp_i,t)
    L^PPO = − mean_mask( min(ratio · A, clip(ratio, 1−ε, 1+ε) · A) )
    L^KL  =   β · mean_mask( exp(ref − cur) − 1 − (ref − cur) )
    L     = L^PPO + L^KL

The advantage A is broadcast across all T tokens of the same rollout —
the reward is trajectory-level. Per-step reward schemes (e.g. use STL
robustness *trace* not just min) become the one-line change of making
`rewards` shape (B, T) instead of (B,) and skipping the expand below.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Pure-functional building blocks
# ---------------------------------------------------------------------------


def group_relative_advantages(
    rewards: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean-std normalize rewards within a group.

    Args:
        rewards: 1D (n,) → treated as one group.
                 2D (n_groups, G) → normalized within each row.
        eps: numerical floor on std.

    Returns: same shape as input.
    """
    if rewards.ndim == 1:
        mean = rewards.mean()
        std = rewards.std(unbiased=False)
        return (rewards - mean) / (std + eps)
    if rewards.ndim == 2:
        mean = rewards.mean(dim=-1, keepdim=True)
        std = rewards.std(dim=-1, keepdim=True, unbiased=False)
        return (rewards - mean) / (std + eps)
    raise ValueError(f"rewards must be 1D or 2D, got shape {tuple(rewards.shape)}")


def ppo_clipped_surrogate(
    logprobs: torch.Tensor,          # (B, T)
    old_logprobs: torch.Tensor,      # (B, T)
    advantages: torch.Tensor,        # (B,) or (B, T)
    mask: torch.Tensor,              # (B, T)
    clip_eps: float = 0.2,
) -> dict:
    """Per-token clipped-ratio surrogate (PPO-style)."""
    if advantages.ndim == 1:
        advantages = advantages.unsqueeze(-1).expand_as(logprobs)

    ratio = torch.exp(logprobs - old_logprobs.detach())
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    loss_tokens = -torch.min(surr1, surr2)

    denom = mask.sum().clamp(min=1.0)
    loss = (loss_tokens * mask).sum() / denom

    with torch.no_grad():
        diff = logprobs - old_logprobs
        approx_kl = (diff.exp() - 1 - diff)     # http://joschu.net/blog/kl-approx.html
        clipped = (ratio < 1.0 - clip_eps) | (ratio > 1.0 + clip_eps)
        diag = {
            "approx_kl":  (approx_kl * mask).sum() / denom,
            "clip_frac":  (clipped.float() * mask).sum() / denom,
            "ratio_mean": (ratio * mask).sum() / denom,
            "ratio_max":  ratio[mask > 0].max() if (mask > 0).any() else torch.tensor(0.0),
        }
    return {"loss": loss, **diag}


def kl_reference_penalty(
    logprobs: torch.Tensor,          # (B, T)
    ref_logprobs: torch.Tensor,      # (B, T), no grad
    mask: torch.Tensor,              # (B, T)
) -> torch.Tensor:
    """Schulman-style forward KL estimator between current and ref policy.

        kl ≈ exp(Δ) − 1 − Δ,   Δ = ref − cur

    Always non-negative. Returned as a scalar mean over masked tokens.
    """
    delta = ref_logprobs.detach() - logprobs
    kl = torch.exp(delta) - 1.0 - delta
    denom = mask.sum().clamp(min=1.0)
    return (kl * mask).sum() / denom


# ---------------------------------------------------------------------------
# Module wrapping + config
# ---------------------------------------------------------------------------


@dataclass
class GRPOConfig:
    clip_eps: float = 0.2
    kl_beta: float = 0.0      # 0 disables the KL-to-reference penalty
    advantage_eps: float = 1e-8


class GRPOLoss(nn.Module):
    """Self-contained GRPO loss. Call as a function; returns (loss, metrics)."""

    def __init__(self, config: GRPOConfig | None = None):
        super().__init__()
        self.config = config or GRPOConfig()

    def forward(
        self,
        logprobs:     torch.Tensor,
        old_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor | None,
        rewards:      torch.Tensor,
        mask:         torch.Tensor,
        group_size:   int | None = None,
    ) -> tuple[torch.Tensor, dict]:
        # ---- grouped advantage ----
        B = rewards.shape[0]
        if group_size is None or group_size == B:
            advantages = group_relative_advantages(rewards, self.config.advantage_eps)
        else:
            if B % group_size != 0:
                raise ValueError(
                    f"batch B={B} not divisible by group_size={group_size}"
                )
            rg = rewards.view(-1, group_size)
            advantages = group_relative_advantages(
                rg, self.config.advantage_eps
            ).view(B)

        # ---- PPO surrogate ----
        ppo = ppo_clipped_surrogate(
            logprobs, old_logprobs, advantages, mask,
            clip_eps=self.config.clip_eps,
        )
        loss = ppo["loss"]

        # ---- KL-to-reference ----
        kl_ref: torch.Tensor | None = None
        if ref_logprobs is not None and self.config.kl_beta > 0:
            kl_ref = kl_reference_penalty(logprobs, ref_logprobs, mask)
            loss = loss + self.config.kl_beta * kl_ref

        # ---- metrics ----
        metrics = {
            "loss":            float(loss.item()),
            "loss_ppo":        float(ppo["loss"].item()),
            "approx_kl":       float(ppo["approx_kl"].item()),
            "clip_frac":       float(ppo["clip_frac"].item()),
            "ratio_mean":      float(ppo["ratio_mean"].item()),
            "ratio_max":       float(ppo["ratio_max"].item()),
            "advantage_mean":  float(advantages.mean().item()),
            "advantage_std":   float(advantages.std(unbiased=False).item()),
            "reward_mean":     float(rewards.mean().item()),
            "reward_std":      float(rewards.std(unbiased=False).item()),
        }
        if kl_ref is not None:
            metrics["kl_ref"] = float(kl_ref.item())

        return loss, metrics
