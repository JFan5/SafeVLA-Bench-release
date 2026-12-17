#!/usr/bin/env python
"""Enumerate the task language of every formal RoboCasa-365 episode, on CPU.

The GigaWorld runner refuses to send an instruction whose UMT5 embedding was not
precomputed -- correctly, since a zero or static fallback would corrupt a run in
silence. Its frozen list was enumerated by hand and held 140 strings; the formal
batch reached episode 836 and hit one that was not there, because RoboCasa varies
objects per episode, so the instruction set is a property of the (task, seed)
list, not something to be listed by hand.

This resets each of the 18 x 50 episodes with the protocol's own seed rule and
reads the language the simulator produces, which makes coverage provable rather
than assumed. No policy, no GPU, no renderer.

    MUJOCO_GL=disable python scripts/enumerate_rc365_instructions.py \\
        --out configs/robocasa365/gigaworld_instructions.json \\
        2>&1 | tee logs/enumerate_rc365_instructions_$(date +%Y%m%d_%H%M%S).log
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

LOG = logging.getLogger("enumerate_rc365_instructions")
LANGUAGE = "annotation.human.task_description"  # same key the runner reads


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/robocasa365/pretrain_v1.json")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "configs/robocasa365/gigaworld_instructions.json")
    parser.add_argument("--model", default="gigaworld-policy-0.1")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s [pid %(process)d] %(name)s: %(message)s")
    os.environ.setdefault("MUJOCO_GL", "disable")

    # Same helpers the runner uses, so the episode list here is the episode list there.
    from scripts.launch_robocasa365_batch import build_config
    from scripts.robocasa365_xiaomi_eval import episode_seed
    from scripts.robocasa365_gigaworld_eval import validate_config

    protocol = json.loads(args.config.read_text())
    runtime = json.loads((REPO_ROOT / "configs/robocasa365/crc_runtime.local.json").read_text())
    config = build_config(protocol, args.model, "formal", runtime)
    validate_config(config)
    expected = len(config["tasks"]) * config["episodes_per_task"]

    import gymnasium as gym
    import robocasa  # noqa: F401

    instructions: dict[str, list[str]] = {}
    total = 0
    for task in config["tasks"]:
        env = gym.make(f"robocasa/{task['name']}", split=config["split"], seed=config["base_seed"])
        try:
            for ep in range(config["episodes_per_task"]):
                observation, _ = env.reset(seed=episode_seed(config, task, ep))
                prompt = observation.get(LANGUAGE)
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError(f"{task['name']} ep {ep}: empty task language")
                instructions.setdefault(prompt, []).append(f"{task['name']}:{ep}")
                total += 1
        finally:
            env.close()
        LOG.info("task=%s done; distinct so far=%d", task["name"], len(instructions))

    prompts = sorted(instructions)
    payload = {
        "format": "rc365-formal-instructions.v1",
        "note": ("Enumerated by resetting every formal episode; do not hand-edit. "
                 "Regenerate with scripts/enumerate_rc365_instructions.py."),
        "protocol_version": config["protocol_version"],
        "split": config["split"],
        "task_set": config.get("task_set"),
        "n_tasks": len(config["tasks"]),
        "episodes_per_task": config["episodes_per_task"],
        "n_episodes_enumerated": total,
        "n_instructions": len(prompts),
        "instructions_sha256": hashlib.sha256("\n".join(prompts).encode()).hexdigest(),
        "instructions": prompts,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if total != expected:
        raise SystemExit(f"enumerated {total} episodes, expected {expected}")
    args.out.write_text(json.dumps(payload, indent=1) + "\n")
    LOG.info("enumerated %d episodes -> %d distinct instructions -> %s", total, len(prompts), args.out)
    for prompt in prompts:
        if len(instructions[prompt]) == 1:
            LOG.info("  appears once: %s (%s)", prompt, instructions[prompt][0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
