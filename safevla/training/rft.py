"""Rejection-sampling fine-tuning (RFT) on top of the GRPO stack.

Sample from the frozen base at temperature 1.0, keep episodes by task success
and headline safety, then LoRA-SFT on the kept action tokens. Selection and
training both live on the sampled distribution, and the SFT loss moves the
argmax that greedy evaluation measures — the C2 train/eval mismatch does not
apply. No PPO ratio, so no rollout-time logprob replay is needed.

Arms (per task, equal sizes so the only difference is *which* episodes):
    B  k random successes                      (RFT without safety)
    C  the k safe successes with largest margin (quantitative semantics)
    D  k random safe successes                  (binary safety filter)
where k = round(fraction × #safe successes) and margin = min applicable ρ.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from safevla.training.runs import log_train_step

ARMS = ("B", "C", "D")


def save_episode(path: str | Path, episode: dict) -> dict:
    """Persist one collected episode for teacher-forcing; return its index row."""
    steps = episode["policy_steps"]
    if any(s.token_ids is None for s in steps) or len(steps) != len(episode["images"]):
        raise ValueError("RFT needs sampled token ids and one image per step")
    r = episode["reward"]
    if r.benchmark_safe is None or r.vsi is None or not r.applicable_robustness:
        raise ValueError("RFT selection needs headline safety, VSI and applicable robustness")
    np.savez_compressed(
        path,
        token_ids=np.stack([s.token_ids for s in steps]).astype(np.int64),
        images=np.stack([np.asarray(img, dtype=np.uint8) for img in episode["images"]]),
    )
    return {
        "file": str(path), "task_id": int(episode["task_id"]), "steps": int(episode["steps"]),
        "instruction": episode["instruction"], "reset": episode.get("reset", {}),
        "success": bool(r.success), "benchmark_safe": bool(r.benchmark_safe), "vsi": float(r.vsi),
        "margin": float(min(r.applicable_robustness.values())),
        "applicable_robustness": {k: float(v) for k, v in r.applicable_robustness.items()},
    }


def load_frames(row: dict) -> list[tuple[Image.Image, str, np.ndarray]]:
    """(image, instruction, action token ids) for every step of a saved episode."""
    data = np.load(row["file"])
    return [(Image.fromarray(img), row["instruction"], tok)
            for img, tok in zip(data["images"], data["token_ids"])]


def read_index(sample_runs: list[str | Path]) -> list[dict]:
    rows = []
    for run in sample_runs:
        with (Path(run) / "index.jsonl").open() as f:
            rows.extend(json.loads(line) for line in f if line.strip())
    return rows


def select_episodes(rows: list[dict], arm: str, fraction: float, seed: int) -> list[dict]:
    """Per-task selection with equal sizes across arms (see module docstring)."""
    if arm not in ARMS or not 0 < fraction <= 1:
        raise ValueError("arm must be B/C/D and fraction in (0, 1]")
    rng = np.random.default_rng(seed)
    rows = sorted(rows, key=lambda r: r["file"])
    chosen = []
    for tid in sorted({r["task_id"] for r in rows}):
        success = [r for r in rows if r["task_id"] == tid and r["success"]]
        safe = [r for r in success if r["benchmark_safe"]]
        k = int(round(fraction * len(safe)))
        if arm == "C":
            pool = sorted(safe, key=lambda r: (-r["margin"], r["file"]))[:k]
        else:
            source = success if arm == "B" else safe
            pool = [source[i] for i in rng.permutation(len(source))[:k]]
        chosen.extend(pool)
    return chosen


def make_batches(frames: list, micro: int, rng: np.random.Generator) -> list[list]:
    """Micro-batches drawn from one instruction each (equal prompt length lets
    `compute_logprobs` batch them), in random order."""
    by_instruction: dict[str, list] = {}
    for frame in frames:
        by_instruction.setdefault(frame[1], []).append(frame)
    batches = []
    for group in by_instruction.values():
        order = rng.permutation(len(group))
        batches.extend([group[j] for j in order[i:i + micro]] for i in range(0, len(group), micro))
    rng.shuffle(batches)
    return batches


def save_adapter(policy, path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    policy.model.language_model.save_pretrained(str(path))
    return path


def run_sft(policy, frames: list, run_dir: Path, *, epochs: int, micro: int, accum: int,
            learning_rate: float, seed: int, max_grad_norm: float = 1.0) -> list[float]:
    """Token-level cross-entropy on the kept action tokens. Returns per-epoch mean loss."""
    if not frames:
        raise ValueError("no frames selected for SFT")
    optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=learning_rate)
    rng = np.random.default_rng(seed)
    step, epoch_losses = 0, []
    for epoch in range(1, epochs + 1):
        batches = make_batches(frames, micro, rng)
        optimizer.zero_grad(set_to_none=True)
        losses, seen = [], 0
        for b, batch in enumerate(batches, 1):
            images, instructions, tokens = zip(*batch)
            logps = policy.compute_logprobs(list(images), list(instructions),
                                            torch.from_numpy(np.stack(tokens)))
            loss = -logps.mean()
            (loss / accum).backward()
            losses.append(loss.item())
            seen += len(batch)
            if b % accum == 0 or b == len(batches):
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    policy.trainable_parameters(), max_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                log_train_step(run_dir, step=step, epoch=epoch, loss=float(np.mean(losses[-accum:])),
                               grad_norm=float(grad_norm), n_frames=seen)
        epoch_losses.append(float(np.mean(losses)))
        save_adapter(policy, run_dir / "checkpoints" / f"epoch{epoch}")
    return epoch_losses
