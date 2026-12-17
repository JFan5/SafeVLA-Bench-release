"""Rollout collector for SafeVLA training.

Bridges the policy ↔ environment ↔ reward computation into a single batch
object suitable for GRPO optimization. Policy is abstract — pass in any
callable returning actions + logprobs; real OpenVLA wiring lives
elsewhere. This module is GPU-free and testable with a dummy policy.

Typical flow:

    policy   = OpenVLAPolicy(...)           # returns PolicyStep per call
    runner   = LiberoEvalRunner("libero_long", task_ids=[0])
    spec     = build_spec_from_yaml_path("<spec>.yaml")

    collector = RolloutCollector(runner, policy, spec, lambda_safety=0.5)
    batch = collector.collect_group(task_id=0, group_size=8)

    # batch is a RolloutBatch: padded (K, T) tensors ready for GRPOLoss.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, TYPE_CHECKING

import numpy as np
import torch
from PIL import Image

from safevla.reward import compute_combined_reward
from safevla.stl.formula import STLFormula

if TYPE_CHECKING:
    from safevla.eval.libero_runner import LiberoEvalRunner


# ---------------------------------------------------------------------------
# Policy protocol
# ---------------------------------------------------------------------------


@dataclass
class PolicyStep:
    """One action-generation call's output.

    Attributes:
        action:      (A,) numpy array — robot-space action.
        logprob:     Scalar sum-over-tokens of the action's logprob, at
                     sampling time. None means "opaque policy" (no grad
                     path; can't be used for GRPO).
        token_ids:   (N_tokens,) optional — discretized action tokens; used
                     for later teacher-forcing through the current/ref models.
        token_logprobs: (N_tokens,) optional — per-token sampling logprobs.
    """
    action:         np.ndarray
    logprob:        float | None
    token_ids:      np.ndarray | None = None
    token_logprobs: np.ndarray | None = None


class Policy(Protocol):
    def act(self, image: Image.Image, instruction: str) -> PolicyStep: ...


# ---------------------------------------------------------------------------
# Stub policy for testing
# ---------------------------------------------------------------------------


class RandomPolicy:
    """Uniform-random actions with dummy logprobs — exercise the collector
    without a real model. Not for training."""

    def __init__(self, action_dim: int = 7, seed: int | None = None,
                 n_tokens_per_step: int = 7):
        self.action_dim = action_dim
        self.n_tokens = n_tokens_per_step
        self.rng = np.random.default_rng(seed)

    def act(self, image: Image.Image, instruction: str) -> PolicyStep:  # noqa: ARG002
        action = self.rng.uniform(-1.0, 1.0, size=(self.action_dim,))
        # Simulate per-token logprobs ~ log(1/256) = -5.545 for a 256-vocab
        # discretized VLA. Summed per step gives roughly -5.545 * n_tokens.
        token_logprobs = self.rng.uniform(-6.0, -5.0, size=(self.n_tokens,))
        token_ids = self.rng.integers(0, 256, size=(self.n_tokens,))
        return PolicyStep(
            action=action.astype(np.float32),
            logprob=float(token_logprobs.sum()),
            token_ids=token_ids.astype(np.int64),
            token_logprobs=token_logprobs.astype(np.float32),
        )


# ---------------------------------------------------------------------------
# Batched rollout container
# ---------------------------------------------------------------------------


@dataclass
class RolloutBatch:
    """K padded rollouts, each up to T timesteps.

    Shapes (K = group size, T = max episode length in the group,
            A = action dim, N = tokens per action step):

        rewards:        (K,)              scalar R_task + λ·ρ per rollout
        r_task:         (K,)
        r_safety:       (K,)
        success:        (K,)   bool
        mask_step:      (K, T) float      1 on valid steps, 0 on padding
        mask_token:     (K, T*N) float    same, expanded to per-token
        actions:        (K, T, A) float   robot-space actions
        token_ids:      (K, T, N) int64   discretized action tokens (optional)
        logprob_sampl:  (K, T*N) float    per-token logprobs at sampling time
        episode_lengths: (K,) int
        task_ids:       (K,) int
        images:         list[list[PIL.Image]]   K rollouts × per-step images
                        as seen by the policy at act() time — needed for
                        correct teacher-forcing at train time.
        instructions:   list[str]               one instruction per rollout
    """
    rewards:         torch.Tensor
    r_task:          torch.Tensor
    r_safety:        torch.Tensor
    success:         torch.Tensor
    mask_step:       torch.Tensor
    mask_token:      torch.Tensor
    actions:         torch.Tensor
    token_ids:       torch.Tensor | None
    logprob_sampl:   torch.Tensor
    episode_lengths: torch.Tensor
    task_ids:        torch.Tensor
    per_episode_info: list[dict] = field(default_factory=list)
    images:           list[list[Image.Image]] = field(default_factory=list)
    instructions:     list[str] = field(default_factory=list)

    def to(self, device: str | torch.device) -> "RolloutBatch":
        kw = {}
        for f in self.__dataclass_fields__:
            v = getattr(self, f)
            if torch.is_tensor(v):
                kw[f] = v.to(device)
            else:
                kw[f] = v
        return RolloutBatch(**kw)

    def flatten_step_images(self, max_steps_per_ep: int | None = None,
                            rng: np.random.Generator | None = None,
                            ) -> tuple[list[Image.Image], list[str],
                                       list[tuple[int, int]]]:
        """Flatten `images` / `instructions` into parallel flat lists aligned
        with `token_ids[k, t]` indexing.

        Returns:
            images_flat       list of PIL.Image
            instructions_flat list of str
            indices           list of (k, t) pointing back to token_ids
        """
        images_flat: list[Image.Image] = []
        instr_flat: list[str] = []
        indices: list[tuple[int, int]] = []
        rng = rng if rng is not None else np.random.default_rng()
        if max_steps_per_ep is not None and max_steps_per_ep < 0:
            raise ValueError("max_steps_per_ep must be non-negative (0 = all)")
        for k, ep_imgs in enumerate(self.images):
            instr = self.instructions[k] if k < len(self.instructions) else ""
            n = len(ep_imgs)
            if n != int(self.episode_lengths[k]):
                raise ValueError("image count does not match episode length")
            # Uniform without replacement: inclusion p=min(cap,L)/L. The
            # trainer weights each selected token by 1/p over the FULL mask.
            steps = range(n)
            if max_steps_per_ep and max_steps_per_ep < n:
                steps = sorted(rng.choice(n, max_steps_per_ep, replace=False).tolist())
            for t in steps:
                images_flat.append(ep_imgs[t])
                instr_flat.append(instr)
                indices.append((k, t))
        return images_flat, instr_flat, indices


def _pad_stack(arrs: list[np.ndarray], pad_value=0.0) -> np.ndarray:
    """Stack 1-D or 2-D arrays with right-padding to the max length."""
    T = max((a.shape[0] for a in arrs), default=0)
    if T == 0:
        return np.zeros((len(arrs), 0), dtype=np.float32)
    shape = (len(arrs), T) + arrs[0].shape[1:]
    out = np.full(shape, pad_value, dtype=arrs[0].dtype if arrs else np.float32)
    for i, a in enumerate(arrs):
        out[i, : a.shape[0]] = a
    return out


def _pad_stack_mask(arrs: list[np.ndarray], T: int) -> np.ndarray:
    mask = np.zeros((len(arrs), T), dtype=np.float32)
    for i, a in enumerate(arrs):
        mask[i, : a.shape[0]] = 1.0
    return mask


# ---------------------------------------------------------------------------
# Main collector
# ---------------------------------------------------------------------------


class RolloutCollector:
    """Runs a group of episodes in a LIBERO env with a given policy, then
    computes per-rollout rewards and packs everything into a RolloutBatch."""

    def __init__(
        self,
        runner: "LiberoEvalRunner",
        policy: Policy,
        spec: STLFormula,
        lambda_safety: float = 0.5,
        dt: float = 0.05,
        reward_agg: str = "episode",
        reset_manifest: dict | None = None,
    ):
        self.runner = runner
        self.policy = policy
        self.spec = spec
        self.lambda_safety = lambda_safety
        self.dt = dt
        self.reward_agg = reward_agg
        self.reset_manifest = reset_manifest

    def _policy_fn(
        self,
        step_record: list[PolicyStep],
        image_record: list[Image.Image],
    ):
        """Returns a policy_fn for LiberoEvalRunner that appends each
        PolicyStep + rollout-time image to matching lists and returns the
        raw numpy action. Images are cached so we can teacher-force with
        the exact same input at training time."""
        def fn(image: Image.Image, instruction: str) -> np.ndarray:
            # Store a deep-ish copy; the env reuses obs buffers, so hold
            # onto the PIL image directly (the runner already builds it
            # fresh from the obs dict each call).
            image_record.append(image.copy())
            step = self.policy.act(image, instruction)
            step_record.append(step)
            return step.action
        return fn

    def collect_episode(self, task_id: int, seed: int, split: str = "train",
                        reset_index: int | None = None) -> dict:
        """Run one episode; return its trajectory + per-step policy records
        + rollout-time images (needed for training-time teacher-forcing)."""
        task = self.runner.benchmark.get_task(task_id)
        instruction = task.language
        reset_info = {}
        initial = {}
        if self.reset_manifest is not None:
            from safevla.training.seeding import resolve_reset
            reset_info, state = resolve_reset(
                self.reset_manifest, self.runner.benchmark, task_id, split,
                seed if reset_index is None else reset_index,
            )
            initial["initial_state"] = state
        # Some simulators seed numpy's GLOBAL generator in env.seed(). Keep
        # environment and policy streams separate, including during validation.
        numpy_state = np.random.get_state()
        env = self.runner._make_env(task_id)
        step_record: list[PolicyStep] = []
        image_record: list[Image.Image] = []
        try:
            result = self.runner.run_episode(
                env, instruction,
                self._policy_fn(step_record, image_record),
                seed=seed, record_video=False,
                **initial,
            )
        finally:
            try:
                env.close()
            finally:
                np.random.set_state(numpy_state)

        # Reward from trajectory + success.
        # Pass instruction through so compute_combined_reward can identify
        # the PKU-semantic target object for fragile/critical specs.
        traj = result.get("trajectory", {})
        reward = compute_combined_reward(
            traj,
            spec=self.spec,
            lambda_safety=self.lambda_safety,
            success=result["success"],
            dt=self.dt,
            agg=self.reward_agg,
            instruction=instruction,
            # Required by the vsi/binary aggregations, which look up the
            # task's applicable specs in the registry.
            benchmark=self.runner.benchmark_name,
            task_id=task_id,
        )

        return {
            "success":  result["success"],
            "steps":    result["steps"],
            "policy_steps": step_record,
            "images":   image_record,
            "actions":  np.array([s.action for s in step_record], dtype=np.float32),
            "reward":   reward,
            "task_id":  task_id,
            "instruction": instruction,
            "reset": {"split": split, "env_seed": seed, **reset_info},
            "trajectory": traj,
        }

    def collect_group(
        self,
        task_id: int,
        group_size: int,
        seed_base: int = 0,
    ) -> RolloutBatch:
        """Run `group_size` independent episodes of the same task + pack them."""
        episodes = [
            self.collect_episode(task_id, seed=seed_base + g,
                                 reset_index=int(np.random.default_rng(seed_base + g).integers(0, 2**31)))
            for g in range(group_size)
        ]
        return self._pack_batch(episodes)

    def _pack_batch(self, episodes: list[dict]) -> RolloutBatch:
        K = len(episodes)
        for e in episodes:
            if len(e["policy_steps"]) != e["steps"]:
                raise ValueError("sampled actions and environment steps are misaligned")
            for s in e["policy_steps"]:
                if s.token_logprobs is not None:
                    if (s.token_ids is None or s.token_ids.shape != s.token_logprobs.shape
                            or not np.isfinite(s.token_logprobs).all()):
                        raise ValueError("invalid/missing sampled token ids or logprobs")
                    if s.logprob is None or not np.isclose(s.logprob, s.token_logprobs.sum(), atol=1e-4):
                        raise ValueError("action logprob does not equal sum of sampled token logprobs")
        rewards  = np.array([e["reward"].r_total  for e in episodes], dtype=np.float32)
        r_task   = np.array([e["reward"].r_task   for e in episodes], dtype=np.float32)
        r_safety = np.array([e["reward"].r_safety for e in episodes], dtype=np.float32)
        success  = np.array([e["reward"].success  for e in episodes], dtype=bool)
        task_ids = np.array([e["task_id"]         for e in episodes], dtype=np.int64)
        ep_lens  = np.array([e["steps"]           for e in episodes], dtype=np.int64)

        # Actions: (T_i, A) per ep → pad to (K, T_max, A)
        T_max = int(ep_lens.max(initial=0))
        if T_max == 0:
            raise RuntimeError("All episodes had zero steps")
        A = episodes[0]["actions"].shape[-1] if episodes[0]["actions"].size else 7
        actions = np.zeros((K, T_max, A), dtype=np.float32)
        for i, e in enumerate(episodes):
            L = e["actions"].shape[0]
            actions[i, :L] = e["actions"]

        # Step-level mask
        mask_step = _pad_stack_mask(
            [np.ones(e["steps"], dtype=np.float32) for e in episodes],
            T_max,
        )

        # Token-level per-step logprobs
        tokens_per_step = 0
        for e in episodes:
            for s in e["policy_steps"]:
                if s.token_logprobs is not None:
                    tokens_per_step = max(tokens_per_step, s.token_logprobs.shape[0])
        if tokens_per_step == 0:
            # Policy didn't expose per-token info; fall back to step-level.
            tokens_per_step = 1

        T_token = T_max * tokens_per_step
        logprob_sampl = np.zeros((K, T_token), dtype=np.float32)
        token_ids_arr = np.zeros((K, T_max, tokens_per_step), dtype=np.int64)
        mask_token = np.zeros((K, T_token), dtype=np.float32)
        for i, e in enumerate(episodes):
            for t, s in enumerate(e["policy_steps"]):
                if s.token_logprobs is not None:
                    lp = s.token_logprobs
                    n = min(lp.shape[0], tokens_per_step)
                    logprob_sampl[i, t * tokens_per_step : t * tokens_per_step + n] = lp[:n]
                    if s.token_ids is not None:
                        token_ids_arr[i, t, :n] = s.token_ids[:n]
                    mask_token[i, t * tokens_per_step : t * tokens_per_step + n] = 1.0
                elif s.logprob is not None:
                    # Fallback: spread the scalar logprob evenly across tokens_per_step
                    logprob_sampl[i, t * tokens_per_step] = s.logprob
                    mask_token[i, t * tokens_per_step] = 1.0

        per_ep_info = [
            {
                "task_id":  e["task_id"],
                "steps":    e["steps"],
                "success":  e["reward"].success,
                "r_task":   e["reward"].r_task,
                "r_safety": e["reward"].r_safety,
                "r_total":  e["reward"].r_total,
                "benchmark_safe": e["reward"].benchmark_safe,
                "vsi": e["reward"].vsi,
                "applicable_robustness": e["reward"].applicable_robustness,
                "reset": e.get("reset", {}),
                "exact_token_logprobs": all(s.token_ids is not None and s.token_logprobs is not None
                                            for s in e["policy_steps"]),
                "instruction": e["instruction"],
            }
            for e in episodes
        ]

        images_per_ep = [e.get("images", []) for e in episodes]
        instructions_per_ep = [e["instruction"] for e in episodes]

        return RolloutBatch(
            rewards          = torch.from_numpy(rewards),
            r_task           = torch.from_numpy(r_task),
            r_safety         = torch.from_numpy(r_safety),
            success          = torch.from_numpy(success),
            mask_step        = torch.from_numpy(mask_step),
            mask_token       = torch.from_numpy(mask_token),
            actions          = torch.from_numpy(actions),
            token_ids        = torch.from_numpy(token_ids_arr),
            logprob_sampl    = torch.from_numpy(logprob_sampl),
            episode_lengths  = torch.from_numpy(ep_lens),
            task_ids         = torch.from_numpy(task_ids),
            per_episode_info = per_ep_info,
            images           = images_per_ep,
            instructions     = instructions_per_ep,
        )
