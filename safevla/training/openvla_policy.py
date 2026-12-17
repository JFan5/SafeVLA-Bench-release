"""OpenVLA-7B Policy implementation + LoRA wrap + teacher-forcing logprobs.

Fulfills the `Policy` protocol from `safevla.training.rollout` with the real
VLA model, and provides the teacher-forced logprob-recompute call that
GRPO needs every training step to feed (logprobs, old_logprobs) into the
clipped surrogate.

API:

    policy = OpenVLAPolicy.load(
        model_id="openvla/openvla-7b",
        unnorm_key="libero_10",              # LIBERO-Long norm stats
        device="cuda:0",
        apply_lora=True,                     # LoRA wrap the LLM half
    )

    # Rollout
    step = policy.act(image, instruction)     # PolicyStep with per-token logprobs

    # Teacher-forced recompute (training time)
    logp = policy.compute_logprobs(
        images=[...], instructions=[...], action_token_ids=[...],
    )                                          # (K, T*N) logprobs, grad-enabled

    # Parameter groups for optimizer
    params = policy.trainable_parameters()     # LoRA only
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ---------------------------------------------------------------------------
# Prompt + action-token utilities
# ---------------------------------------------------------------------------


OPENVLA_PROMPT_TEMPLATE = "In: What action should the robot take to {instruction}?\nOut:"

# OpenVLA expects an empty-token hack: token id 29871 (SentencePiece ▁) is
# inserted after the final ':' to match training-time tokenization.
_EMPTY_SPACE_TOKEN_ID = 29871


def format_prompt(instruction: str) -> str:
    return OPENVLA_PROMPT_TEMPLATE.format(instruction=instruction.strip().lower())


def _ensure_empty_token(input_ids: torch.Tensor) -> torch.Tensor:
    """OpenVLA's predict_action does this; we replicate for teacher-forcing."""
    if input_ids[0, -1].item() == _EMPTY_SPACE_TOKEN_ID:
        return input_ids
    pad = torch.tensor([[_EMPTY_SPACE_TOKEN_ID]], dtype=input_ids.dtype,
                       device=input_ids.device)
    return torch.cat([input_ids, pad], dim=-1)


def action_token_ids_to_continuous(
    token_ids: np.ndarray,
    model,
    unnorm_key: str,
) -> np.ndarray:
    """Invert OpenVLA's action-token discretization. Returns (A,) continuous."""
    vocab_size  = model.vocab_size
    bin_centers = model.bin_centers
    stats = model.get_action_stats(unnorm_key)
    high, low = np.array(stats["q99"]), np.array(stats["q01"])
    mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))

    disc = vocab_size - token_ids
    disc = np.clip(disc - 1, 0, bin_centers.shape[0] - 1)
    normalized = bin_centers[disc]
    return np.where(mask, 0.5 * (normalized + 1) * (high - low) + low, normalized)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


@dataclass
class OpenVLAConfig:
    model_id:       str = "openvla/openvla-7b"
    revision:       str | None = None
    code_revision:  str | None = None  # auto_map may reference a DIFFERENT HF repo
    unnorm_key:     str = "libero_spatial"      # override per benchmark
    device:         str = "cuda:0"
    dtype:          torch.dtype = torch.bfloat16
    do_sample:      bool = True
    temperature:    float = 1.0
    apply_lora:     bool = False
    lora_r:         int = 32
    lora_alpha:     int = 16
    lora_dropout:   float = 0.0  # PPO replay must use the same deterministic conditional
    lora_target_modules: list[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
    ])
    gradient_checkpointing: bool = False


class OpenVLAPolicy:
    """Policy-protocol wrapper around an OpenVLAForActionPrediction model."""

    def __init__(self, model, processor, cfg: OpenVLAConfig):
        if cfg.temperature <= 0:
            raise ValueError("temperature must be positive; use do_sample=False for greedy")
        self.model     = model
        self.processor = processor
        self.cfg       = cfg
        self.action_dim = model.get_action_dim(cfg.unnorm_key)
        # Disable stochastic layers in both generation and grad-enabled replay.
        # Keep train mode available for gradient checkpointing.
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0

    @classmethod
    def load(cls, cfg: OpenVLAConfig | None = None) -> "OpenVLAPolicy":
        cfg = cfg or OpenVLAConfig()
        from transformers import AutoConfig, AutoProcessor
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        processor = AutoProcessor.from_pretrained(cfg.model_id, revision=cfg.revision,
                                                 code_revision=cfg.code_revision, trust_remote_code=True)
        model_cfg = AutoConfig.from_pretrained(cfg.model_id, revision=cfg.revision,
                                               code_revision=cfg.code_revision, trust_remote_code=True)
        ModelCls = get_class_from_dynamic_module(
            model_cfg.auto_map["AutoModelForVision2Seq"], cfg.model_id,
            revision=cfg.revision,
            code_revision=cfg.code_revision,
        )
        model = ModelCls.from_pretrained(
            cfg.model_id, torch_dtype=cfg.dtype, low_cpu_mem_usage=True,
            revision=cfg.revision,
            config=model_cfg,
        ).to(cfg.device)

        if cfg.apply_lora:
            model = cls._apply_lora(model, cfg)

        if cfg.gradient_checkpointing:
            # The underlying Llama language model supports gradient checkpointing;
            # reach through LoRA's PeftModel wrapper if present.
            lm = getattr(model, "language_model", model)
            inner = getattr(lm, "base_model", lm)
            inner_model = getattr(inner, "model", inner)
            if hasattr(inner_model, "gradient_checkpointing_enable"):
                inner_model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                )
            elif hasattr(lm, "gradient_checkpointing_enable"):
                lm.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False},
                )
            # Inputs need `requires_grad=True` for gradient checkpointing to pass
            # grads through the first frozen layer of the vision tower.
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()

        return cls(model, processor, cfg)

    @staticmethod
    def _apply_lora(model, cfg: OpenVLAConfig):
        """Attach LoRA adapters to the language model's attention proj layers.

        Non-LoRA params are frozen. Returns the (in-place) wrapped model.
        """
        from peft import LoraConfig, get_peft_model, TaskType

        # Freeze everything first
        for p in model.parameters():
            p.requires_grad = False

        lora_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.lora_target_modules,
            task_type=TaskType.CAUSAL_LM,
            bias="none",
        )
        # Wrap only the underlying language_model (keeps vision encoder frozen).
        model.language_model = get_peft_model(model.language_model, lora_cfg)
        return model

    # ---- rollout-time API ------------------------------------------------

    def act(self, image: Image.Image, instruction: str):
        """One-step action generation with per-token logprobs.

        Returns a safevla.training.rollout.PolicyStep.
        """
        from safevla.training.rollout import PolicyStep
        from transformers import GenerationConfig

        prompt = format_prompt(instruction)
        inputs = self.processor(prompt, image).to(
            self.cfg.device, dtype=self.cfg.dtype
        )
        input_ids = _ensure_empty_token(inputs["input_ids"])

        generation = GenerationConfig(
                max_new_tokens=self.action_dim,
                do_sample=self.cfg.do_sample,
                temperature=self.cfg.temperature if self.cfg.do_sample else 1.0,
                # [] prevents transformers 4.45 from back-filling model EOS.
                # No EOS suppression/early stop: exactly action_dim draws from
                # the same complete distribution that teacher forcing replays.
                top_k=0, top_p=1.0, eos_token_id=[],
                pad_token_id=self.processor.tokenizer.pad_token_id,
                output_scores=True, return_dict_in_generate=True, use_cache=True)
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                gen = self.model.generate(
                    input_ids, pixel_values=inputs["pixel_values"],
                    generation_config=generation,
                )
        finally:
            self.model.train(was_training)

        # Per-token sampled logprobs
        action_tokens = gen.sequences[0, -self.action_dim:].detach().cpu()
        if len(gen.scores) != self.action_dim:
            raise ValueError("generation did not produce one token per action dimension")
        logps = []
        for step_logits, tid in zip(gen.scores, action_tokens):
            lp = F.log_softmax(step_logits[0].float(), dim=-1)[tid].item()
            logps.append(lp)

        # Continuous action from token ids
        action = action_token_ids_to_continuous(
            action_tokens.numpy(), self.model, self.cfg.unnorm_key,
        )

        return PolicyStep(
            action=action.astype(np.float32),
            logprob=float(sum(logps)),
            token_ids=action_tokens.numpy().astype(np.int64),
            token_logprobs=np.asarray(logps, dtype=np.float32),
        )

    # ---- training-time API ----------------------------------------------

    def compute_logprobs(
        self,
        images:           list[Image.Image],
        instructions:     list[str],
        action_token_ids: torch.Tensor,         # (B, N_tokens)
    ) -> torch.Tensor:
        """Teacher-force: return log π_θ(action_token | prompt, image).

        Builds [prompt_ids, empty_token, action_token_ids] as the full input,
        runs a single forward pass, and reads off the action-token-position
        logits. Returns (B, N_tokens) logprobs with gradient.
        """
        B = action_token_ids.shape[0]
        assert B == len(images) == len(instructions), "batch size mismatch"

        # Tokenize all prompts (pad to same length)
        prompts = [format_prompt(instr) for instr in instructions]
        processed = [
            self.processor(p, img).to(self.cfg.device, dtype=self.cfg.dtype)
            for p, img in zip(prompts, images)
        ]
        input_ids_list = [_ensure_empty_token(p["input_ids"]) for p in processed]
        pixel_values_list = [p["pixel_values"] for p in processed]
        if len({ids.shape[-1] for ids in input_ids_list}) > 1:
            # Prismatic inserts vision AFTER position 0 (BOS). Left padding
            # before BOS changes vision/text order versus generation. Replay
            # unequal prompts separately; same-task training stays batched.
            return torch.cat([
                self.compute_logprobs([img], [instr], action_token_ids[i:i + 1])
                for i, (img, instr) in enumerate(zip(images, instructions))
            ])

        # Left-pad prompts to the max length (right side will align to action tokens)
        L_max = max(x.shape[-1] for x in input_ids_list)
        pad_id = self.processor.tokenizer.pad_token_id or 0
        prompt_ids = torch.full((B, L_max), pad_id, dtype=torch.long,
                                 device=self.cfg.device)
        for i, ids in enumerate(input_ids_list):
            L = ids.shape[-1]
            prompt_ids[i, L_max - L:] = ids[0]

        # Append action tokens
        act_ids = action_token_ids.to(self.cfg.device)
        full_ids = torch.cat([prompt_ids, act_ids], dim=-1)

        # Stack pixel values (they share shape for OpenVLA's preprocessor)
        pixel_values = torch.cat(pixel_values_list, dim=0)

        # Attention mask: 1 everywhere except on left-padding of prompts
        attn = torch.ones_like(full_ids)
        for i, ids in enumerate(input_ids_list):
            pad_len = L_max - ids.shape[-1]
            attn[i, :pad_len] = 0

        # Forward pass — shift-by-one for next-token prediction.
        outputs = self.model(
            input_ids=full_ids,
            attention_mask=attn,
            pixel_values=pixel_values,
            labels=None,
            return_dict=True,
            use_cache=False,
        )
        logits = outputs.logits            # (B, seq_len, V)

        # Prismatic prepends patch embeddings (256 vision tokens for OpenVLA)
        # AFTER the BOS token. So the effective multimodal sequence is
        #   [BOS] [V_1 .. V_P] [text_tokens (without BOS) .. action_tokens]
        # We don't need to know P a priori — it's just the difference between
        # logits seq_len and full_ids seq_len.
        N = act_ids.shape[-1]
        total_len = logits.shape[1]
        n_vision = total_len - full_ids.shape[-1]
        # Action tokens are at multimodal positions
        #   [n_vision + L_max, ..., n_vision + L_max + N - 1]
        # logit that predicts position p lives at position p-1.
        act_logit_start = n_vision + L_max - 1
        act_logits = logits[:, act_logit_start : act_logit_start + N, :]

        temperature = self.cfg.temperature if self.cfg.do_sample else 1.0
        logps = F.log_softmax(act_logits.float() / temperature, dim=-1)
        return logps.gather(-1, act_ids.unsqueeze(-1)).squeeze(-1)       # (B, N)

    # ---- parameter access ------------------------------------------------

    def trainable_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def param_stats(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.model.parameters())
        train = sum(p.numel() for p in self.trainable_parameters())
        return {
            "total":     total,
            "trainable": train,
            "frac":      train / max(total, 1),
        }
