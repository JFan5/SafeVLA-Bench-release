"""Multi-step SafeVLA-GRPO trainer — composes everything we've built.

One training step:

    1. Collect K rollouts with the current policy π_θ in a LIBERO env
    2. Compute per-rollout reward R_i = R_task + λ · ρ(φ_safety, τ_i)
    3. Group-normalize: A_i = (R_i − mean_K R) / std_K R
    4. For each cached (image, instruction, action-tokens) frame:
         new_logp   = π_θ.compute_logprobs(...)     ← grad
         old_logp   = rollout-time logprob           ← detached
         ref_logp   = π_ref.compute_logprobs(...)   ← detached (optional)
         per-chunk PPO-clipped surrogate backward
    5. optimizer.step()
    6. Log metrics + optionally checkpoint

No DeepSpeed / FSDP / multi-GPU. Single-H100 baseline. Wider scaling can
layer in later; the objective math is already self-contained.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import numpy as np

from safevla.training.seeding import isolated_rng

from safevla.training.grpo import (
    group_relative_advantages,
    kl_reference_penalty,
    ppo_clipped_surrogate,
)

if TYPE_CHECKING:
    from safevla.training.openvla_policy import OpenVLAPolicy
    from safevla.training.rollout import RolloutBatch, RolloutCollector


@dataclass
class TrainStepMetrics:
    step: int
    reward_mean: float
    reward_std: float
    success_rate: float
    safety_mean: float
    safety_satisfaction: float
    advantage_std: float
    loss: float
    clip_frac: float
    ratio_mean: float
    approx_kl: float
    kl_ref: float
    grad_norm: float
    rollout_time_s: float
    update_time_s: float
    n_frames_tf: int
    vsi_mean: float

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class TrainerConfig:
    group_size: int = 4
    micro_batch: int = 4
    max_steps_tf: int = 0            # 0 = all; positive = uniform time sampling
    seed: int = 42
    clip_eps: float = 0.2
    kl_beta: float = 0.0             # 0 disables KL-to-reference penalty
    max_grad_norm: float = 1.0
    learning_rate: float = 1.0e-5
    weight_decay: float = 0.0


class GRPOTrainer:
    """Iteratively update a LoRA-wrapped OpenVLAPolicy against an env."""

    def __init__(
        self,
        policy: "OpenVLAPolicy",
        collector: "RolloutCollector",
        config: TrainerConfig | None = None,
        ref_policy: "OpenVLAPolicy | None" = None,
        run_dir: str | Path | None = None,
    ):
        self.policy = policy
        self.collector = collector
        self.cfg = config or TrainerConfig()
        self.ref_policy = ref_policy
        self.run_dir = Path(run_dir) if run_dir else None

        self.optimizer = torch.optim.AdamW(
            policy.trainable_parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
        )
        self.step_count = 0
        self.frame_rng = np.random.default_rng(self.cfg.seed)
        if self.cfg.micro_batch < 1 or self.cfg.max_steps_tf < 0:
            raise ValueError("micro_batch >= 1 and max_steps_tf >= 0 required")

    # ---- one full GRPO update ---------------------------------------------

    def train_step(self, task_id: int, seed_base: int) -> TrainStepMetrics:
        t0 = time.time()
        batch = self.collector.collect_group(
            task_id=task_id,
            group_size=self.cfg.group_size,
            seed_base=seed_base,
        )
        rollout_time = time.time() - t0
        safe = [e["benchmark_safe"] for e in batch.per_episode_info]
        vsi = [e["vsi"] for e in batch.per_episode_info]
        if (len(safe) != len(batch.rewards) or any(s is None for s in safe)
                or any(v is None or not np.isfinite(v) for v in vsi)):
            raise ValueError("training metrics require headline safety/VSI for every episode")
        if not all(e.get("exact_token_logprobs") for e in batch.per_episode_info):
            raise ValueError("PPO needs exact sampled per-token logprobs, not a scalar fallback")

        # Group-relative advantages
        advantages = group_relative_advantages(batch.rewards)

        # Flattened frame list (respecting tf step cap)
        images, instructions, indices = batch.flatten_step_images(
            max_steps_per_ep=self.cfg.max_steps_tf,
            rng=self.frame_rng,
        )
        total_frames = len(indices)
        if batch.token_ids is None or not total_frames:
            raise ValueError("teacher forcing needs sampled token ids and frames")
        N = batch.token_ids.shape[-1]

        tok_ids = torch.stack([
            batch.token_ids[k, t].cpu() for k, t in indices
        ])

        total_mask = float(batch.mask_token.sum().item())
        if total_mask <= 0:
            raise ValueError("no sampled tokens")
        counts = np.bincount([k for k, _ in indices], minlength=len(batch.images))
        probabilities = [counts[k] / len(imgs) for k, imgs in enumerate(batch.images)]

        acc = {"loss": 0.0, "clip_frac": 0.0, "ratio_mean": 0.0,
               "approx_kl": 0.0, "kl_ref": 0.0, "masked_tokens": 0.0}

        # Per-chunk forward + backward + accumulate gradients, then one
        # optimizer.step() at the end. Equivalent to standard gradient
        # accumulation.
        self.optimizer.zero_grad(set_to_none=True)
        t_update = time.time()
        micro = self.cfg.micro_batch
        for c in range(0, total_frames, micro):
            sl = slice(c, c + micro)
            chunk_imgs   = images[sl]
            chunk_instrs = instructions[sl]
            chunk_toks   = tok_ids[sl]
            chunk_idx    = indices[sl]

            new_logps = self.policy.compute_logprobs(
                chunk_imgs, chunk_instrs, chunk_toks,
            )

            old_logp = torch.zeros_like(new_logps)
            mask     = torch.zeros_like(new_logps)
            adv      = torch.zeros(new_logps.shape[0],
                                    dtype=new_logps.dtype,
                                    device=new_logps.device)
            for i, (k, t) in enumerate(chunk_idx):
                old_logp[i] = batch.logprob_sampl[k, t * N : (t + 1) * N].to(new_logps.device)
                mask[i]     = batch.mask_token[k, t * N : (t + 1) * N].to(new_logps.device)
                mask[i] /= probabilities[k]
                adv[i]      = advantages[k].to(new_logps.device)

            ppo = ppo_clipped_surrogate(
                new_logps, old_logp, adv, mask, clip_eps=self.cfg.clip_eps,
            )
            chunk_loss = ppo["loss"]
            chunk_kl = torch.tensor(0.0, device=new_logps.device)

            # Optional reference-KL penalty
            if self.ref_policy is not None and self.cfg.kl_beta > 0:
                with torch.no_grad():
                    ref_logps = self.ref_policy.compute_logprobs(
                        chunk_imgs, chunk_instrs, chunk_toks,
                    )
                chunk_kl = kl_reference_penalty(new_logps, ref_logps, mask)
                chunk_loss = chunk_loss + self.cfg.kl_beta * chunk_kl

            chunk_mask = float(mask.sum().item())
            if chunk_mask == 0:
                continue
            scaled = chunk_loss * (chunk_mask / total_mask)
            scaled.backward()

            acc["loss"]       += ppo["loss"].item() * chunk_mask
            acc["clip_frac"]  += ppo["clip_frac"].item() * chunk_mask
            acc["ratio_mean"] += ppo["ratio_mean"].item() * chunk_mask
            acc["approx_kl"]  += ppo["approx_kl"].item() * chunk_mask
            acc["kl_ref"]     += chunk_kl.item() * chunk_mask
            acc["masked_tokens"] += chunk_mask

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.policy.trainable_parameters(), self.cfg.max_grad_norm, error_if_nonfinite=True,
        )
        self.optimizer.step()
        update_time = time.time() - t_update

        denom = total_mask
        self.step_count += 1
        m = TrainStepMetrics(
            step=self.step_count,
            reward_mean=float(batch.rewards.mean().item()),
            reward_std =float(batch.rewards.std(unbiased=False).item()),
            success_rate=float(batch.success.float().mean().item()),
            safety_mean =float(batch.r_safety.mean().item()),
            safety_satisfaction=float(np.mean(safe)),
            vsi_mean=float(np.mean(vsi)),
            advantage_std=float(advantages.std(unbiased=False).item()),
            loss       = acc["loss"]       / denom,
            clip_frac  = acc["clip_frac"]  / denom,
            ratio_mean = acc["ratio_mean"] / denom,
            approx_kl  = acc["approx_kl"]  / denom,
            kl_ref     = acc["kl_ref"]     / denom,
            grad_norm  = float(grad_norm.item()),
            rollout_time_s = rollout_time,
            update_time_s  = update_time,
            n_frames_tf    = total_frames,
        )

        if self.run_dir is not None:
            from safevla.training.runs import log_train_step
            log_train_step(self.run_dir, **m.as_dict())
            with (self.run_dir / "gradient_coverage.jsonl").open("a") as f:
                f.write(json.dumps({"step": self.step_count, "indices": indices,
                                    "inclusion_probability": probabilities,
                                    "inverse_probability_weight": [1 / p for p in probabilities],
                                    "normalizer_tokens": total_mask,
                                    "episode_lengths": batch.episode_lengths.tolist(),
                                    "episodes": batch.per_episode_info}) + "\n")

        return m

    def evaluate(
        self,
        task_ids: list[int],
        num_episodes_per_task: int = 5,
        seed_offset: int = 10_000,
    ) -> dict:
        """Run an eval pass with the *current* LoRA adapter. Returns aggregate
        (SR, safety-satisfaction, mean ρ) across all (task, episode) pairs.

        Uses the same collector / spec / reward — just calls it with the
        policy already in eval mode. Episodes are greedy (temperature 0 via
        `do_sample=False`) to make the metric deterministic.
        """
        # Temporarily flip to greedy for stable eval
        was_sampling = self.policy.cfg.do_sample
        was_training = self.policy.model.training
        self.policy.cfg.do_sample = False
        self.policy.model.eval()

        ep_rewards, ep_successes, ep_safe = [], [], []
        ep_robustness, ep_vsi, ep_resets = [], [], []
        try:
            with isolated_rng():
                for t_idx, tid in enumerate(task_ids):
                    for e in range(num_episodes_per_task):
                        ep = self.collector.collect_episode(
                            task_id=tid, split="validation", reset_index=e,
                            seed=seed_offset + t_idx * 1000 + e,
                        )
                        r = ep["reward"]
                        if r.benchmark_safe is None or r.vsi is None:
                            raise ValueError("validation requires headline safety/VSI")
                        ep_rewards.append(r.r_total)
                        ep_successes.append(r.success)
                        ep_safe.append(r.benchmark_safe)
                        ep_vsi.append(r.vsi)
                        ep_robustness.append(min(r.applicable_robustness.values()))
                        ep_resets.append(ep.get("reset", {}))
        finally:
            self.policy.cfg.do_sample = was_sampling
            self.policy.model.train(was_training)

        N = len(ep_rewards)
        if not N:
            raise ValueError("empty validation set")
        # "Succ-unsafe": the paper metric we ultimately care about.
        succ_unsafe = [s and not sf
                       for s, sf in zip(ep_successes, ep_safe)]
        import numpy as np
        return {
            "eval_n":                  N,
            "eval_success_rate":       float(np.mean(ep_successes)),
            "eval_safety_satisfaction":float(np.mean(ep_safe)),
            "eval_mean_robustness_min":float(np.mean(ep_robustness)),
            "eval_reward_mean":        float(np.mean(ep_rewards)),
            "eval_succ_unsafe_rate":   float(np.mean(succ_unsafe)),
            "eval_vsi":                float(np.mean(ep_vsi)),
            "eval_unsafe_given_success": (float(sum(succ_unsafe) / sum(ep_successes))
                                           if any(ep_successes) else None),
            "eval_resets": ep_resets,
        }

    def train(
        self,
        task_ids: list[int],
        num_steps: int,
        seed_offset: int = 0,
        print_every: int = 1,
        eval_every: int | None = None,
        eval_task_ids: list[int] | None = None,
        eval_episodes_per_task: int = 5,
    ) -> list[TrainStepMetrics]:
        history: list[TrainStepMetrics] = []
        for i in range(num_steps):
            task_id = task_ids[i % len(task_ids)]
            m = self.train_step(task_id=task_id, seed_base=seed_offset + i * 1000)
            history.append(m)
            if print_every and (i % print_every == 0 or i == num_steps - 1):
                print(
                    f"  step {m.step:3d}  task={task_id}  "
                    f"SR={m.success_rate:.2f}  "
                    f"R={m.reward_mean:+.3f}±{m.reward_std:.3f}  "
                    f"A_std={m.advantage_std:.3f}  "
                    f"loss={m.loss:+.4f}  "
                    f"clip={m.clip_frac:.3f}  "
                    f"KL={m.approx_kl:.3f}  "
                    f"|g|={m.grad_norm:.2f}  "
                    f"t={m.rollout_time_s+m.update_time_s:.1f}s",
                    flush=True,
                )
            # Periodic eval
            if eval_every and (i + 1) % eval_every == 0:
                eval_tasks = eval_task_ids if eval_task_ids is not None else task_ids
                print(f"  === EVAL @ step {m.step} on tasks {eval_tasks} ===", flush=True)
                eval_metrics = self.evaluate(
                    task_ids=eval_tasks,
                    num_episodes_per_task=eval_episodes_per_task,
                )
                print(
                    f"  eval: SR={eval_metrics['eval_success_rate']:.2f}  "
                    f"safety_sat={eval_metrics['eval_safety_satisfaction']:.2f}  "
                    f"ρ_min={eval_metrics['eval_mean_robustness_min']:+.2f}  "
                    f"succ_unsafe={eval_metrics['eval_succ_unsafe_rate']:.2f}  "
                    f"(n={eval_metrics['eval_n']})",
                    flush=True,
                )
                if self.run_dir is not None:
                    from safevla.training.runs import log_train_step
                    log_train_step(self.run_dir, step=m.step,
                                    kind="eval", **eval_metrics)
        return history

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save LoRA adapter weights only (not the frozen backbone)."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        # The PeftModel exposes save_pretrained on language_model
        lm = self.policy.model.language_model
        if hasattr(lm, "save_pretrained"):
            lm.save_pretrained(str(path))
        # Always write the optimizer + step counter for resume
        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "step_count": self.step_count,
        }, path / "optimizer.pt")
        return path
