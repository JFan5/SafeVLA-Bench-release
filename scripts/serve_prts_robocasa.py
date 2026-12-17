#!/usr/bin/env python3
"""Seed and expose the pinned official PRTS policy without changing inference.

Run one process per statically assigned client worker; the Slurm wrapper uses
PARALLEL=4 by default and budgets replicas against actual node GPU memory.
Only one websocket session is accepted, preventing resumed/reused RNG streams.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import random
import socket
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np

from robocasa365_prts_eval import (
    CHECKPOINT_REVISION, FAST_TOKENIZER_REVISION, REPO_ROOT, UPSTREAM_REVISION, validate_config, validate_upstream,
)
from safevla.eval.cluster_allocation import scheduler_allocation


def validate_checkpoint(config: dict) -> None:
    root = Path(config["model_path"])
    model = json.loads((root / "config.json").read_text())
    stats = json.loads((root / "statistics.json").read_text())
    exact = [(model.get("action_chunk_size"), 32), (model.get("max_action_dim"), 32),
             (model.get("num_denoise_steps"), 5), (model.get("embodiment_tag"), "full_absolute"),
             (model.get("dtype"), "bfloat16"),
             (stats.get("features", {}).get("observation.state", {}).get("shape"), [16]),
             (stats.get("features", {}).get("action", {}).get("shape"), [12]),
             (stats.get("action_mode"), "MEAN_STD"), (stats.get("observation_state_mode"), "MIN_MAX")]
    if any(value != expected for value, expected in exact):
        raise ValueError("Checkpoint does not match the frozen RoboCasa365 inference contract")
    tokenizer = Path(os.environ["HF_HUB_CACHE"]) / "models--physical-intelligence--fast" / "processor_config.json"
    if not tokenizer.is_file():
        raise FileNotFoundError(f"FAST action tokenizer missing: {tokenizer}")
    for filename in ("processor_config.json", "tokenizer.json", "tokenizer_config.json"):
        metadata = tokenizer.parent / ".cache/huggingface/download" / f"{filename}.metadata"
        if not metadata.is_file() or metadata.read_text().splitlines()[0] != FAST_TOKENIZER_REVISION:
            raise ValueError(f"FAST tokenizer revision not verified for {filename}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args(argv)
    if args.worker_id < 0 or not 1 <= args.port <= 65535:
        raise ValueError("Invalid worker id or port")
    allocation = scheduler_allocation()
    if "login" in socket.gethostname().lower():
        raise RuntimeError("PRTS CUDA server must run on a Slurm compute node")
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    validate_config(config)
    source = validate_upstream(config)
    validate_checkpoint(config)
    if version("transformers") != "4.57.3":
        raise RuntimeError("The official PRTS loader requires transformers==4.57.3")
    sys.path[:0] = [str(source), str(source / "third_party/openpi-client/src")]
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"prts_server_{datetime.now():%Y%m%d_%H%M%S}_worker{args.worker_id}_{os.getpid()}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)])
    import torch
    from accelerate.state import PartialState
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device allocated to policy server")
    seed = config["server_seed_base"] + args.worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    PartialState()
    spec = importlib.util.spec_from_file_location("safevla_official_prts_server", source / "scripts/serve_policy.py")
    upstream = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = upstream  # dataclasses resolves its defining module.
    spec.loader.exec_module(upstream)
    checkpoint = upstream.Checkpoint(config="prts_robocasa365", dir=config["model_path"],
                                     action_dim=12, action_mode="MEAN_STD", state_mode="MIN_MAX",
                                     state_relative_action=False)
    policy = upstream._create_policy_from_checkpoint(checkpoint)
    metadata = {**allocation, "upstream_revision": UPSTREAM_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
                "fast_tokenizer_revision": FAST_TOKENIZER_REVISION,
                "worker_id": args.worker_id, "server_seed": seed,
                "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                "single_session": True, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__}
    logging.info("model=prts PARALLEL=%s server=%s", os.environ.get("PARALLEL", "4"), metadata)

    class SingleSessionServer(upstream.websocket_policy_server.WebsocketPolicyServer):
        _claimed = False

        async def _handler(self, websocket):
            if self._claimed:
                await websocket.close(code=1008, reason="Fresh server required; RNG stream already claimed")
                return
            self._claimed = True
            await super()._handler(websocket)

    SingleSessionServer(policy=policy, host="127.0.0.1", port=args.port,
                        metadata=metadata, delta2abs=None).serve_forever()


if __name__ == "__main__":
    main()
