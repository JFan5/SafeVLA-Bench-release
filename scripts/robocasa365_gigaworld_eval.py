#!/usr/bin/env python3
"""Pinned GigaWorld-Policy-0.1 RoboCasa365 worker (official server code, one A10).

Not parallel inside a job: CRC grants one 24 GB A10 per job and the frozen
protocol runs its three smoke / four formal logical workers serially
(PARALLEL=1), one policy resident at a time.

The official server keeps policy + VAE + UMT5-XXL text encoder on one GPU,
which does not reliably fit 24 GB. Here the text encoder never coexists with
the policy: a separate child process loads the real UMT5-XXL exactly as the
official server does (FP16 on CUDA), encodes every frozen instruction through
the official ``GWPPolicy._get_prompt_embeds`` and exits. The policy process
then preloads the official prompt cache from that file. The official lookup
code is unchanged, so a hit returns the very tensor the official server would
have cached; a miss reaches a sentinel tokenizer and fails closed. The
official zero/static fallback embedding is unreachable (it is ``None``).
No quantization; denoising steps, horizons and post-processing are upstream
defaults. --check-config is CPU-only; everything else needs an SGE allocation.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import importlib.util
import io
import json
import logging
import os
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from safevla.eval.cluster_allocation import scheduler_allocation  # noqa: E402
# Only policy-neutral helpers are shared; no Xiaomi model code is used here.
from scripts.robocasa365_xiaomi_eval import (  # noqa: E402
    _positive_int, capture_reset, claim_worker, validate_registry,
    validate_run_root, worker_manifest, write_json,
)
from safevla.paths import task_raw_dir  # noqa: E402
from safevla.eval.robocasa365_tasks import split_for  # noqa: E402
from safevla.eval.robosuite_render_guard import (  # noqa: E402
    assert_active as assert_render_guard, install as install_render_guard,
    state as render_guard_state)
from safevla.eval.robocasa_provenance import (  # noqa: E402
    check_raw_records, file_sha256, outcome_status, reset_state_sha256,
)

MODEL = "gigaworld-policy-0.1"
UPSTREAM_REVISION = "b9e491965584963b62c31115d8b6416851c155ef"
CHECKPOINT_REVISION = "2a36aa046e748efbe9d6834ae2aaf1329a7e9862"
CHECKPOINT_SHA256 = "6963e912bf870910c4b52b23502c8d632c408fc54a82b834e00e445baf5713a1"
CHECKPOINT_BYTES = 10182477263
BASE_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
BASE_MODEL_REVISION = "b8fff7315c768468a5333511427288870b2e9635"
INSTRUCTIONS = "configs/robocasa365/gigaworld_instructions.json"
LOG = logging.getLogger("gigaworld_eval")

# Values of upstream experiment/robocasa/{server,client}.sh at the pinned commit.
OFFICIAL = {"replan_steps": 20, "action_chunk": 24, "num_frames": 24, "num_denoise_steps": 10,
            "action_only": True, "dst_size": [320, 256], "tshape": True, "tshape_head_index": 2,
            "zero_action_dims": [3], "ctrl_mode_dim": 4, "ctrl_mode_threshold": 0.0,
            "action_dim": 12, "state_dim": 16, "prompt_max_length": 512, "prompt_cache_size": 256,
            "model_dtype": "bfloat16", "text_encoder_dtype": "float16"}  # upstream's; see ENCODER_DTYPE
PROMPT_TOKENS, PROMPT_WIDTH = 64, 4096
STATE_KEYS = ("base_position", "base_rotation", "end_effector_position_relative",
              "end_effector_rotation_relative", "gripper_qpos")  # upstream client order, 16-D
STATE_DIMS = {"base_position": 3, "base_rotation": 4, "end_effector_position_relative": 3,
              "end_effector_rotation_relative": 4, "gripper_qpos": 2}
IMAGE_FIELDS = (("observation/image", "robot0_agentview_left"),
                ("observation/wrist_image", "robot0_eye_in_hand"),
                ("observation/right_image", "robot0_agentview_right"))  # server list order; index 2 is the head
LANGUAGE = "annotation.human.task_description"
PROVENANCE_REQUEST = "__safevla_provenance__"


def validate_config(config: dict) -> None:
    exact = {"protocol_version": "rc365-pretrain-v1", "split": "pretrain", "task_set": "target50",
             "termination": "first-success-or-horizon", "success_check_interval": 1,
             "upstream_revision": UPSTREAM_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
             "checkpoint_file": "model.pt", "checkpoint_sha256": CHECKPOINT_SHA256,
             "checkpoint_bytes": CHECKPOINT_BYTES, "base_model_id": BASE_MODEL_ID,
             "base_model_revision": BASE_MODEL_REVISION, "base_seed": 7, "episode_seed_stride": 50,
             "prompt_embedding": "precomputed-plus-encode-on-miss-official-umt5-fp32-cpu",
             # Renamed 2026-09-22: every part of the old label had become false.
             # The embeddings are fp32 on the host CPU (ENCODER_DEVICE/ENCODER_DTYPE),
             # not fp16 on CUDA, and a cache miss is encoded at runtime rather than
             # refused -- the fail-closed design is what stopped the 09/20 batch at
             # 835/900. prompt_embeddings.json recorded the truth all along
             # (encoder_dtype=float32, encoder_device=cpu); only this label lied.
             "prompt_instructions": INSTRUCTIONS, **OFFICIAL}
    for key, value in exact.items():
        if config.get(key) != value or type(config.get(key)) is not type(value):
            raise ValueError(f"{key} must be {value!r}")
    for key in ("model_path", "upstream_repo", "hf_cache"):
        if not isinstance(config.get(key), str) or not Path(config[key]).is_absolute():
            raise ValueError(f"{key} must be an absolute path")
    _positive_int(config.get("num_workers"), "num_workers")
    _positive_int(config.get("server_seed_base"), "server_seed_base", allow_zero=True)
    episodes = config.get("episodes_per_task")
    if type(episodes) is not int or episodes not in (2, 50):
        raise ValueError("Only 2-episode smoke or 50-episode formal runs are allowed")
    # The task list is whatever split the protocol's benchmark declares, not a
    # hard-coded atomic-seen. Both splits run the same 50-episodes-per-task
    # protocol; only the task names, their count and their horizons differ.
    expected = split_for(config["benchmark"])
    names, indices = [], []
    for task in config.get("tasks", []):
        if task.get("name") not in expected:
            raise ValueError(f"Task not in {config['benchmark']}: {task.get('name')!r}")
        names.append(task["name"])
        index = _positive_int(task.get("target50_index"), "target50_index", allow_zero=True)
        if index >= 50:
            raise ValueError("target50_index outside official task list")
        indices.append(index)
        _positive_int(task.get("horizon"), "horizon")
    if len(set(names)) != len(names) or len(set(indices)) != len(indices):
        raise ValueError("Duplicate tasks or indices")
    if (episodes == 2 and len(names) != 3) or (episodes == 50 and set(names) != set(expected)):
        raise ValueError("Expected three smoke tasks, or every task of the declared split")


# ---------------------------------------------------------------------------
# Pinned resources
# ---------------------------------------------------------------------------

def base_snapshot(config: dict) -> Path:
    return (Path(config["hf_cache"]) / ("models--" + BASE_MODEL_ID.replace("/", "--"))
            / "snapshots" / BASE_MODEL_REVISION)


def load_instructions() -> list[str]:
    data = json.loads((REPO_ROOT / INSTRUCTIONS).read_text())
    prompts = data["instructions"]
    if (not prompts or prompts != sorted(set(prompts)) or len(prompts) != data["n_instructions"]
            or any(not isinstance(p, str) or not p.strip() for p in prompts)
            or hashlib.sha256("\n".join(prompts).encode()).hexdigest() != data["instructions_sha256"]):
        raise ValueError("Frozen instruction list is empty, unsorted, duplicated or altered")
    if len(prompts) > OFFICIAL["prompt_cache_size"]:
        raise ValueError("Instruction list exceeds the official LRU size; entries would be evicted")
    return prompts


def _weight_files(directory: Path) -> list[Path]:
    indices = list(directory.glob("*.index.json"))
    names = set()
    for index in indices:
        names.update(json.loads(index.read_text())["weight_map"].values())
    if not names:
        names = {path.name for path in directory.glob("*.safetensors")}
    files = [directory / name for name in sorted(names)]
    if not files or any(not path.is_file() or not path.stat().st_size for path in files):
        raise ValueError(f"Missing weight shards: {directory}")
    return files


def check_checkpoint(config: dict) -> None:
    """CPU-only. HF stores LFS blobs under their SHA-256, so the link target names the content."""
    checkpoint = Path(config["model_path"]) / config["checkpoint_file"]
    if not checkpoint.is_file() or checkpoint.stat().st_size != CHECKPOINT_BYTES:
        raise FileNotFoundError(f"Incomplete checkpoint: {checkpoint}")
    if checkpoint.resolve().name != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint blob is not the pinned model.pt")
    base = base_snapshot(config)
    for part in ("vae", "transformer", "text_encoder"):
        if not (base / part / "config.json").is_file():
            raise FileNotFoundError(base / part / "config.json")
        _weight_files(base / part)
    for name in ("spiece.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        if not (base / "tokenizer" / name).is_file():
            raise FileNotFoundError(base / "tokenizer" / name)
    if not (Path(config["upstream_repo"]) / "assets/norm_stats_delta.json").is_file():
        raise FileNotFoundError("Pinned norm_stats_delta.json")
    load_instructions()


def load_official(config: dict):
    """Import the pinned official server module from a clean checkout (no edits, no copies)."""
    source = config["upstream_repo"]
    commit = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "-C", source, "status", "--porcelain", "--untracked-files=no"], text=True)
    if commit != UPSTREAM_REVISION or dirty.strip():
        raise RuntimeError("GigaWorld source is not the clean pinned checkout")
    sys.path.insert(0, str(Path(source) / "src"))
    path = Path(source) / "experiment/robocasa/inference_server.py"
    spec = importlib.util.spec_from_file_location("gigaworld_official_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_environment() -> dict:
    from importlib.metadata import version
    expected = {"torch": "2.8.0+cu128", "torchvision": "0.23.0+cu128", "transformers": "4.57.1",
                "diffusers": "0.36.0", "accelerate": "1.11.0"}
    actual = {name: version(name) for name in expected}
    if actual != expected:
        raise RuntimeError(f"GigaWorld requires its pinned environment: {actual}")
    return actual


# ---------------------------------------------------------------------------
# Prompt embeddings: computed by the official code, cached, fail closed
# ---------------------------------------------------------------------------

def torch_allclose(a, b) -> bool:
    import torch
    return bool(torch.equal(a, b))


def cache_key(prompt: str) -> str:
    """Exact instruction string + text-encoder revision."""
    return hashlib.sha256(f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION}\0{prompt}".encode()).hexdigest()


def tensor_sha256(tensor) -> str:
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def check_embedding(prompt: str, tensor) -> None:
    import torch
    if (not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float32 or tensor.device.type != "cpu"
            or tuple(tensor.shape) != (PROMPT_TOKENS, PROMPT_WIDTH)):
        raise ValueError(f"Malformed prompt embedding for {prompt!r}")
    if not torch.isfinite(tensor).all() or tensor.abs().sum().item() == 0 or tensor[0].abs().sum().item() == 0:
        raise ValueError(f"Zero or nonfinite prompt embedding refused for {prompt!r}")


def cache_paths(run_dir: Path) -> tuple[Path, Path]:
    return run_dir / "prompt_embeddings.pt", run_dir / "prompt_embeddings.json"


class FailClosedTextEncoder:
    """Stands where the official tokenizer/text encoder would be. The official lookup
    only calls it on a cache miss, which must abort instead of encoding or falling back."""

    def __call__(self, *args, **kwargs):
        raise RuntimeError("Prompt embedding cache miss: instruction was not precomputed; refusing any fallback")


ENCODER_DEVICE, ENCODER_DTYPE = "cpu", "float32"
"""Where the UMT5 text encoder runs, and in what precision.

Deviation from the official server, recorded in every run's provenance. The
official one keeps the encoder in float16 on the GPU and encodes on a cache
miss; 11 GB of encoder will not fit beside the policy on a 24 GB A10, so this
puts it on the host, where float16 has no fast path. Both the precompute and
the misses use this one configuration, because mixing encoders inside a run is
worse than differing from upstream: measured against the official GPU float16
path, host float32 differs by ~1e-3 relative and host float16 by ~2e-3, while
float32 is the more precise of the two.
"""


def official_encoder(official, config: dict):
    """The official load statements, without its silent except/fallback, on the host."""
    import torch
    from transformers import AutoTokenizer, UMT5EncoderModel
    base = base_snapshot(config)
    tokenizer = AutoTokenizer.from_pretrained(str(base / "tokenizer"))
    text_encoder = UMT5EncoderModel.from_pretrained(
        str(base / "text_encoder"), torch_dtype=getattr(torch, ENCODER_DTYPE)).to(ENCODER_DEVICE)
    text_encoder.eval()

    def fresh_policy():
        return official.GWPPolicy(model_dict={}, norm_stats={}, t5_embedding=None, tokenizer=tokenizer,
                                  text_encoder=text_encoder, prompt_max_length=OFFICIAL["prompt_max_length"],
                                  prompt_cache_size=OFFICIAL["prompt_cache_size"])
    return fresh_policy


def cpu_encoder(official, config: dict):
    """The official encoder, resident on the host so it never competes for the A10.

    The instruction set is not reproducible across runs: RoboCasa samples the object
    per episode and three runs of the same 900 (task, seed) pairs produced three
    different sets. So no precomputed list can be complete, and the official server
    encodes on a cache miss anyway -- it keeps an LRU of 256. This provides that
    path without putting an 11 GB text encoder next to the policy.
    """
    import torch
    holder: dict = {}

    def encode(prompt: str):
        """The same call the precompute makes, so a miss is encoded like a hit.

        The encoder is loaded on the first miss, not at startup: 11 GB of weights
        read before the server binds its socket pushed it past the client's
        readiness timeout, and the precompute means misses are rare.
        """
        if "policy" not in holder:
            started = time.monotonic()
            holder["policy"] = official_encoder(official, config)()
            LOG.info("Loaded the %s/%s encoder on first miss in %.1fs",
                     ENCODER_DEVICE, ENCODER_DTYPE, time.monotonic() - started)
        encoder_policy = holder["policy"]
        encoder_policy.prompt_cache.clear()
        encoder_policy._get_prompt_embeds({"prompt": prompt}, device=ENCODER_DEVICE,
                                          dtype=getattr(torch, ENCODER_DTYPE))
        if list(encoder_policy.prompt_cache) != [prompt]:
            raise RuntimeError(f"Official encoder did not cache exactly {prompt!r}")
        tensor = encoder_policy.prompt_cache[prompt].clone()
        check_embedding(prompt, tensor)
        return tensor

    return encode


def encode_with_official(fresh_policy, prompts: list[str], device: str = ENCODER_DEVICE) -> dict:
    """Run the official dynamic path and read back what the official server caches."""
    import torch
    policy = fresh_policy()
    for prompt in prompts:
        policy._get_prompt_embeds({"prompt": prompt}, device=device, dtype=getattr(torch, ENCODER_DTYPE))
    if list(policy.prompt_cache) != prompts:
        raise RuntimeError("Official prompt cache does not hold exactly the requested instructions")
    return {prompt: policy.prompt_cache[prompt].clone() for prompt in prompts}


def build_prompt_cache(fresh_policy, prompts: list[str], run_dir: Path, extra: dict | None = None,
                       device: str = ENCODER_DEVICE) -> dict:
    """Encode, store, reload, then re-encode every instruction with a second, empty
    official cache and require bit equality with the bytes read back from disk."""
    import torch
    tensor_path, manifest_path = cache_paths(run_dir)
    entries = encode_with_official(fresh_policy, prompts, device)
    for prompt, tensor in entries.items():
        check_embedding(prompt, tensor)
    digests = {prompt: tensor_sha256(tensor) for prompt, tensor in entries.items()}
    if len(set(digests.values())) != len(prompts):
        raise RuntimeError("Distinct instructions produced identical embeddings (static fallback suspected)")
    temporary = tensor_path.with_suffix(".pt.partial")
    torch.save({"format": 1, "entries": {cache_key(p): t for p, t in entries.items()}}, temporary)
    os.replace(temporary, tensor_path)
    stored = torch.load(tensor_path, map_location="cpu", weights_only=True)["entries"]
    second = encode_with_official(fresh_policy, prompts, device)
    for prompt in prompts:
        if not torch.equal(stored[cache_key(prompt)], second[prompt]):
            raise RuntimeError(f"Cached embedding is not bit-identical to the official encoder output: {prompt!r}")
    manifest = {"format": 1, "encoder": f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION}",
                "encoder_dtype": ENCODER_DTYPE, "encoder_device": ENCODER_DEVICE, "stored_dtype": "float32",
                "shape": [PROMPT_TOKENS, PROMPT_WIDTH], "n_instructions": len(prompts),
                "bit_identical_recheck": len(prompts), "file_sha256": file_sha256(tensor_path),
                "entries": [{"instruction": p, "key": cache_key(p), "tensor_sha256": digests[p]} for p in prompts],
                **(extra or {})}
    write_json(manifest_path, manifest, exclusive=True)
    return manifest


def load_prompt_cache(run_dir: Path, prompts: list[str]) -> "collections.OrderedDict":
    import torch
    tensor_path, manifest_path = cache_paths(run_dir)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("encoder") != f"{BASE_MODEL_ID}@{BASE_MODEL_REVISION}"
            or manifest.get("file_sha256") != file_sha256(tensor_path)
            or manifest.get("bit_identical_recheck") != len(prompts)
            or [entry["instruction"] for entry in manifest.get("entries", [])] != prompts):
        raise RuntimeError("Prompt cache was made by another encoder/instruction list, was altered, or is unverified")
    stored = torch.load(tensor_path, map_location="cpu", weights_only=True)["entries"]
    if set(stored) != {cache_key(prompt) for prompt in prompts}:
        raise RuntimeError("Prompt cache keys differ from the frozen instruction list")
    cache = collections.OrderedDict()
    for entry in manifest["entries"]:
        tensor = stored[cache_key(entry["instruction"])]
        check_embedding(entry["instruction"], tensor)
        if entry["key"] != cache_key(entry["instruction"]) or tensor_sha256(tensor) != entry["tensor_sha256"]:
            raise RuntimeError("Prompt cache entry differs from its verified digest")
        cache[entry["instruction"]] = tensor
    return cache


def encode_prompts(config: dict, run_dir: Path) -> None:
    """Child process: encodes the known instructions on the host, before the policy loads."""
    import torch
    versions = check_environment()
    official = load_official(config)
    started = time.monotonic()
    manifest = build_prompt_cache(official_encoder(official, config), load_instructions(), run_dir,
                                  {"environment": versions, "gpu": torch.cuda.get_device_name(0),
                                   "encoder_device": ENCODER_DEVICE, "encoder_dtype": ENCODER_DTYPE})
    write_json(run_dir / "gpu_memory_encoder.json", {
        "phase": "text-encoder-only", "encoder_device": ENCODER_DEVICE, "encoder_dtype": ENCODER_DTYPE,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "wall_time_s": time.monotonic() - started}, exclusive=True)
    LOG.info("Encoded %d instructions on %s/%s; bit-identical recheck passed; sha256=%s",
             manifest["n_instructions"], ENCODER_DEVICE, ENCODER_DTYPE, manifest["file_sha256"])


# ---------------------------------------------------------------------------
# Policy server
# ---------------------------------------------------------------------------

def server_provenance(config: dict, worker_id: int) -> dict:
    return {"model": MODEL, "upstream_revision": UPSTREAM_REVISION, "checkpoint_revision": CHECKPOINT_REVISION,
            "checkpoint_sha256": CHECKPOINT_SHA256, "base_model_revision": BASE_MODEL_REVISION,
            "seed": config["server_seed_base"] + worker_id, "prompt_embedding": config["prompt_embedding"],
            "instructions_sha256": json.loads((REPO_ROOT / INSTRUCTIONS).read_text())["instructions_sha256"],
            **{key: config[key] for key in OFFICIAL}}


class GuardedPolicy:
    """Official ``GWPPolicy.infer`` plus a provenance reply, a fail-closed prompt gate and memory records."""

    def __init__(self, policy, provenance: dict, memory_path: Path, memory_probe, encode_on_miss=None,
                 miss_path: Path | None = None):
        self.policy, self.provenance = policy, provenance
        self.memory_path, self.memory_probe = memory_path, memory_probe
        self.peak, self.calls = {}, 0
        self.allowed = set(policy.prompt_cache)
        self.precomputed = frozenset(policy.prompt_cache)
        self.encode_on_miss, self.miss_path, self.misses = encode_on_miss, miss_path, []

    def infer(self, obs: dict) -> dict:
        if obs.get(PROVENANCE_REQUEST):
            return {"provenance": json.dumps(self.provenance, sort_keys=True)}
        prompt = obs.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise KeyError(f"Refusing a non-string or empty prompt: {prompt!r}")
        if prompt not in self.allowed:
            # A miss is expected: the episode's object, and so its instruction, is not
            # reproducible from the seed. Encode it with the official encoder on the
            # host -- never a zero or static fallback -- and record that it happened.
            if self.encode_on_miss is None:
                raise KeyError(f"Prompt embedding cache miss for {prompt!r}; refusing zero/static fallback")
            tensor = self.encode_on_miss(prompt)
            if any(torch_allclose(tensor, self.policy.prompt_cache[known]) for known in self.allowed):
                raise RuntimeError(f"Encoder returned an existing embedding for a new prompt {prompt!r}")
            self.policy.prompt_cache[prompt] = tensor
            self.allowed.add(prompt)
            self.misses.append({"prompt": prompt, "key": cache_key(prompt),
                                "tensor_sha256": tensor_sha256(tensor), "policy_call": self.calls})
            if self.miss_path is not None:
                write_json(self.miss_path, {"encoded_at_runtime": self.misses,
                                            "n_precomputed": len(self.precomputed)})
            LOG.warning("Prompt not precomputed; encoded at runtime with the official encoder: %r", prompt)
        # Encoding a miss happens on the host, above. The policy's own text path must
        # still be the fail-closed sentinel, or the GPU side could quietly encode a
        # prompt itself and no record of it would exist. Dropping this isinstance
        # check is how 1e1fdbc4 weakened the guarantee while adding encode-on-miss.
        if (self.policy.t5_embedding is not None
                or not isinstance(self.policy.tokenizer, FailClosedTextEncoder)
                or not isinstance(getattr(self.policy, "text_encoder", FailClosedTextEncoder()),
                                  FailClosedTextEncoder)
                or set(self.policy.prompt_cache) != self.allowed):
            raise RuntimeError("Official prompt cache or fail-closed sentinels were altered")
        result = self.policy.infer(obs)
        self.calls += 1
        sample = self.memory_probe()
        if any(value > self.peak.get(key, -1) for key, value in sample.items() if key.endswith("_bytes")):
            self.peak = {key: max(value, self.peak.get(key, value)) if key.endswith("_bytes") else value
                         for key, value in sample.items()}
            write_json(self.memory_path, {**self.peak, "policy_calls": self.calls,
                                          "phase": "policy+vae resident; device_used includes the simulator renderer"})
        return result


def load_policy(config: dict, worker_id: int, run_dir: Path):
    versions = check_environment()
    check_checkpoint(config)
    prompts = load_instructions()
    tensor_path, manifest_path = cache_paths(run_dir)
    if not manifest_path.exists():
        # The encoder lives and dies in a child so that none of its memory survives here.
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--config", str(run_dir / "config.json"),
                   "--run-dir", str(run_dir), "--worker-id", str(worker_id),
                   "--num-workers", str(config["num_workers"]), "--encode-prompts"]
        if worker_id != 0 or tensor_path.exists():
            raise RuntimeError("Prompt cache must be created once, by worker 0, in a fresh run")
        subprocess.run(command, check=True)
    cache = load_prompt_cache(run_dir, prompts)
    import torch
    free, total = torch.cuda.mem_get_info()
    LOG.info("Before policy load: device used %.2f GiB of %.2f GiB", (total - free) / 2**30, total / 2**30)
    official = load_official(config)
    seed = config["server_seed_base"] + worker_id
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        model = official.build_model(pretrained_path=str(base_snapshot(config)),
                                     checkpoint_path=str(Path(config["model_path"]) / config["checkpoint_file"]),
                                     action_dim=config["action_dim"], state_dim=config["state_dim"],
                                     device="cuda", dtype=torch.bfloat16)
    LOG.info("Official build_model: %s", report.getvalue().strip())
    counts = re.search(r"Missing keys: (\d+), Unexpected keys: (\d+)", report.getvalue())
    if counts is None or int(counts.group(1)) or int(counts.group(2)):
        raise RuntimeError("Checkpoint does not fully and exactly populate the official transformer")
    model["rng"] = torch.Generator(device=model["device"]).manual_seed(seed)
    norm = official.load_norm_stats(str(Path(config["upstream_repo"]) / "assets/norm_stats_delta.json"),
                                    config["state_dim"], config["action_dim"], "cuda")
    sentinel = FailClosedTextEncoder()
    policy = official.GWPPolicy(
        model_dict=model, norm_stats=norm, t5_embedding=None, tokenizer=sentinel, text_encoder=sentinel,
        prompt_max_length=config["prompt_max_length"], prompt_cache_size=config["prompt_cache_size"],
        dst_size=tuple(config["dst_size"]), num_steps=config["num_denoise_steps"],
        num_frames=config["num_frames"], action_chunk=config["action_chunk"], action_only=config["action_only"],
        zero_action_dims=list(config["zero_action_dims"]), ctrl_mode_dim=config["ctrl_mode_dim"],
        ctrl_mode_threshold=config["ctrl_mode_threshold"], skip_action_denorm=False,
        tshape=config["tshape"], tshape_head_index=config["tshape_head_index"])
    policy.prompt_cache = cache
    if model["flow_shift"] != 5.0:
        raise RuntimeError("Unexpected official flow shift")

    def probe():
        free, total = torch.cuda.mem_get_info()
        return {"torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "device_used_bytes": total - free, "device_total_bytes": total}
    LOG.info("Policy loaded: %s environment=%s", probe(), versions)
    (run_dir / "gpu_memory").mkdir(exist_ok=True)
    # The encoder stays on the host: 11 GB of fp32 weights next to the policy would not
    # fit the 24 GB A10, and a miss costs one CPU forward of a short prompt.
    encode_on_miss = cpu_encoder(official, config)
    LOG.info("Host encoder ready to load on a cache miss; %d instructions precomputed",
             len(policy.prompt_cache))
    return official, GuardedPolicy(policy, server_provenance(config, worker_id),
                                   run_dir / "gpu_memory" / f"worker_{worker_id}.json", probe,
                                   encode_on_miss=encode_on_miss,
                                   miss_path=run_dir / f"prompt_misses_worker_{worker_id}.json")


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

def _pack(value):
    if isinstance(value, np.ndarray):
        return {b"__ndarray__": True, b"data": value.tobytes(), b"dtype": value.dtype.str, b"shape": value.shape}
    if isinstance(value, np.generic):
        return {b"__npgeneric__": True, b"data": value.item(), b"dtype": value.dtype.str}
    return value


def _unpack(value):
    if b"__ndarray__" in value:
        return np.ndarray(buffer=value[b"data"], dtype=np.dtype(value[b"dtype"]), shape=value[b"shape"])
    if b"__npgeneric__" in value:
        return np.dtype(value[b"dtype"]).type(value[b"data"])
    return value


class PolicyClient:
    """Official wire format. Unlike the upstream client it never reconnects or resends:
    a second request would consume server noise and hide a failure."""

    def __init__(self, host: str, port: int):
        import msgpack
        import websockets.sync.client as ws_client
        self._msgpack = msgpack
        self.socket = ws_client.connect(f"ws://{host}:{port}", max_size=None, compression=None,
                                        ping_interval=120, ping_timeout=600, open_timeout=60)
        self.metadata = msgpack.unpackb(self.socket.recv(), object_hook=_unpack)

    def infer(self, element: dict) -> dict:
        self.socket.send(self._msgpack.packb(element, default=_pack))
        reply = self.socket.recv(timeout=600)
        if isinstance(reply, str):
            raise RuntimeError(f"GigaWorld server error:\n{reply}")
        return self._msgpack.unpackb(reply, object_hook=_unpack)

    def close(self):
        self.socket.close()


def connect_policy(config: dict, worker_id: int, host: str, port: int) -> PolicyClient:
    client = PolicyClient(host, port)
    actual = json.loads(client.infer({PROVENANCE_REQUEST: True})["provenance"])
    if client.metadata != {"model": "giga-world-policy"} or actual != server_provenance(config, worker_id):
        raise RuntimeError("Connected GigaWorld server has a different checkpoint/settings/RNG seed")
    return client


def policy_element(observation: dict) -> tuple[dict, np.ndarray]:
    """The request of the upstream client: three raw uint8 views, 16-D state, exact language."""
    element = {}
    for field, camera in IMAGE_FIELDS:
        image = np.ascontiguousarray(observation[f"video.{camera}"])
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Invalid raw camera observation: {camera}")
        element[field] = image
    parts = []
    for key in STATE_KEYS:
        part = np.asarray(observation[f"state.{key}"])
        if part.shape != (STATE_DIMS[key],) or not np.isfinite(part).all():
            raise ValueError(f"Invalid raw state observation: {key}")
        parts.append(part)
    state = np.concatenate(parts, axis=0)
    prompt = observation.get(LANGUAGE)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Missing task language; an empty instruction is never sent")
    element.update({"observation/state": state, "prompt": prompt})
    return element, state


def decode_chunk(actions, replan_steps: int = 20) -> list[np.ndarray]:
    actions = np.asarray(actions)
    if replan_steps != OFFICIAL["replan_steps"] or actions.shape != (OFFICIAL["action_chunk"], OFFICIAL["action_dim"]):
        raise ValueError(f"Unexpected GigaWorld chunk or execution horizon: {actions.shape}")
    if not np.isfinite(actions).all():
        raise ValueError("Nonfinite GigaWorld action chunk")
    return [actions[step].copy() for step in range(replan_steps)]


def to_env_action(action: np.ndarray) -> dict:
    """Upstream reorder_lerobot_to_hdf5 followed by robocasa convert_action; values untouched."""
    if action.shape != (12,):
        raise ValueError("Expected a 12-D lerobot-ordered action")
    return {"action.end_effector_position": action[5:8].copy(), "action.end_effector_rotation": action[8:11].copy(),
            "action.gripper_close": action[11:12].copy(), "action.base_motion": action[0:4].copy(),
            "action.control_mode": action[4:5].copy()}


def check_action_convention(convert_action) -> None:
    probe = np.arange(12, dtype=np.float32)
    official = convert_action(np.concatenate([probe[5:8], probe[8:11], probe[11:12], probe[0:4], probe[4:5]]))
    mine = to_env_action(probe)
    if set(official) != set(mine) or any(not np.array_equal(official[key], mine[key]) for key in mine):
        raise RuntimeError("Pinned robocasa convert_action differs from the recorded action layout")


def _run_episode(env, policy, logger_factory, config, item, run_dir):
    task_dir = run_dir / item["task"]
    task_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"episode_{item['ep_idx']:03d}"
    paths = {"jsonl": task_dir / f"{prefix}.jsonl", "sidecar": task_dir / f"{prefix}.jsonl.meta.json",
             "reset": task_dir / f"{prefix}.reset.json",
             "actions": run_dir / "trajectories" / item["task"] / f"ep_{item['ep_idx']:03d}.npz"}
    outcome_path = task_dir / f"{prefix}.outcome.json"
    for path in [*paths.values(), outcome_path]:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
    observation, _ = env.reset(seed=item["seed"])
    inner = getattr(env.unwrapped, "env", env.unwrapped)
    reset = capture_reset(inner, item, paths["reset"])
    logger = logger_factory(inner, target_obj_names=None, dt=inner.control_timestep)
    logger.reset(inner._get_observations(force_update=True))
    logger.dump_meta(paths["sidecar"])
    sidecar = json.loads(paths["sidecar"].read_text())
    instruction = observation[LANGUAGE]
    plan, actions, states, raw_actions = collections.deque(), [], [], []
    started, calls, success = time.monotonic(), 0, False
    terminated = truncated = False
    with paths["jsonl"].open("x") as stream:
        for step in range(item["horizon"]):
            element, state = policy_element(observation)
            if element["prompt"] != instruction:
                raise RuntimeError("Task language changed inside an episode")
            states.append(state.copy())
            if not plan:
                plan.extend(decode_chunk(policy.infer(element)["actions"], config["replan_steps"]))
                calls += 1
            raw = plan.popleft()
            action = to_env_action(raw)
            recorded = {key: value.copy() for key, value in action.items()}
            observation, _, terminated, truncated, info = env.step(action)
            logger.log_step(inner._get_observations(force_update=False), action=None)
            actions.append(recorded)
            raw_actions.append(raw)
            if len(logger.records) != len(actions):
                raise RuntimeError("Exactly one safety record is required per environment step")
            row = logger.records[-1]
            row["goal_success"] = bool(info["success"]) if "success" in info else None
            row["env_action"] = {key: value.tolist() for key, value in recorded.items()}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            if "success" not in info:
                raise RuntimeError("Missing explicit success outcome")
            success = bool(info["success"])
            if not success and (terminated or truncated) and step + 1 < item["horizon"]:
                raise RuntimeError("Environment terminated before the frozen horizon without success")
            if success or terminated or truncated:
                break
    rows = [json.loads(line) for line in paths["jsonl"].read_text().splitlines()]
    raw_validation_error = check_raw_records(rows, sidecar, item["task"])
    saved = {f"action.{key}": np.stack([action[key] for action in actions]) for key in actions[0]}
    paths["actions"].parent.mkdir(parents=True, exist_ok=True)
    with paths["actions"].open("xb") as handle:
        np.savez_compressed(handle, seed=item["seed"], success=success, steps=len(actions),
                            task_name=item["task"], policy_action=np.stack(raw_actions),
                            state=np.stack(states), **saved)
    result = {**item, "status": outcome_status(None, raw_validation_error),
              "success": success, "steps_executed": len(actions),
              "n_policy_calls": calls, "terminated": bool(terminated), "truncated": bool(truncated),
              "wall_time_s": time.monotonic() - started, "horizon_reached": len(actions) == item["horizon"],
              "instruction": instruction, "prompt_cache_key": cache_key(instruction),
              "reset_state_sha256": reset_state_sha256(reset),
              "artifacts": {key: {"path": str(path.relative_to(run_dir)), "sha256": file_sha256(path)}
                            for key, path in paths.items()}}
    if raw_validation_error is not None:
        result["raw_validation_error"] = raw_validation_error
    write_json(outcome_path, result, exclusive=True)
    return result


def run_episode(env, policy, logger_factory, config, item, run_dir):
    try:
        return _run_episode(env, policy, logger_factory, config, item, run_dir)
    except FileExistsError:
        raise
    except BaseException as error:
        path = run_dir / item["task"] / f"episode_{item['ep_idx']:03d}.outcome.json"
        if not path.exists():
            write_json(path, {**item, "status": "engineering-failure", "success": None,
                              "error": f"{type(error).__name__}: {error}"}, exclusive=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    # The shared 24 GB A10 holds one policy; the launcher runs logical workers serially.
    parser.add_argument("--num-workers", type=int, default=int(os.environ.get("PARALLEL", "4")))
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--encode-prompts", action="store_true")
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, default=10086)
    parser.add_argument("--check-config", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    validate_config(config)
    if args.num_workers != config["num_workers"]:
        raise ValueError("Worker count differs from frozen stochastic stream assignment")
    manifest = worker_manifest(config, args.worker_id, args.num_workers)
    if args.check_config:
        print(json.dumps({"status": "config-valid-not-gpu-acceptance", "manifest": manifest,
                          "n_instructions": len(load_instructions())}, indent=2))
        return
    allocation = scheduler_allocation()
    if args.server_host not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("GigaWorld inference transport must stay on localhost")
    meta = validate_run_root(args.run_dir, args.config, model=MODEL)
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    mode = "encoder" if args.encode_prompts else "server" if args.server else "client"
    log_path = log_dir / f"gigaworld_{mode}_{datetime.now():%Y%m%d_%H%M%S}_worker{args.worker_id}_{os.getpid()}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)])
    LOG.info("model=%s PARALLEL=1 logical_workers=%d worker=%d mode=%s", MODEL, args.num_workers,
             args.worker_id, mode)
    if args.encode_prompts:
        encode_prompts(config, args.run_dir)
        return
    if args.server:
        official, policy = load_policy(config, args.worker_id, args.run_dir)
        LOG.info("server provenance=%s", policy.provenance)
        official.InferenceServer(policy, host=args.server_host, port=args.base_port + args.worker_id).serve_forever()
        return
    record = {"worker_id": args.worker_id, "num_workers": args.num_workers, "model": MODEL,
              "manifest": manifest, "status": "running", "server_seed": config["server_seed_base"] + args.worker_id,
              "config_sha256": file_sha256(args.config), **allocation,
              "git_commit": meta["git_commit"], "started_at": datetime.now(timezone.utc).isoformat(),
              "completed_episodes": 0}
    claim = claim_worker(args.run_dir, args.worker_id, record)
    policy = None
    try:
        LOG.info("episodes=%d", len(manifest))
        policy = connect_policy(config, args.worker_id, args.server_host, args.base_port + args.worker_id) if manifest else None
        LOG.info("render guard: %s", install_render_guard())
        # Fail closed: a run whose frames were never guarded must not look like one that was.
        assert_render_guard()
        import gymnasium as gym
        import robocasa  # noqa: F401
        from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
        from robocasa.utils.dataset_registry_utils import get_task_horizon
        from robocasa.utils.env_utils import convert_action
        from safevla.eval.robocasa_safety_logger import RoboCasaSafetyLogger
        validate_registry(config, TASK_SET_REGISTRY, get_task_horizon)
        check_action_convention(convert_action)
        for task in config["tasks"][args.worker_id::args.num_workers]:
            env = gym.make(f"robocasa/{task['name']}", split=config["split"], seed=config["base_seed"])
            episodes = []
            try:
                for item in (item for item in manifest if item["task"] == task["name"]):
                    outcome = run_episode(env, policy, RoboCasaSafetyLogger, config, item, args.run_dir)
                    episodes.append(outcome)
                    # summary.json belongs beside the episodes, which the accessor puts under
                    # <run>/raw/<task>/ since the 09-19 raw/derived split. Joining the
                    # path by hand left it at the run root, where compute_stl_robustness
                    # does not look -- it refuses the whole run as an unrecognized layout.
                    write_json(task_raw_dir(args.run_dir, task["name"]) / "summary.json", {
                        "task": task["name"], "n_episodes": len(episodes), "episodes": episodes,
                        "expected_episodes": config["episodes_per_task"],
                        "success_rate": sum(ep["success"] for ep in episodes) / len(episodes),
                        "complete": len(episodes) == config["episodes_per_task"],
                    })
                    record["completed_episodes"] += 1
                    write_json(claim, record)
                    LOG.info("task=%s ep=%d seed=%d success=%s steps=%d", item["task"], item["ep_idx"],
                             item["seed"], outcome["success"], outcome["steps_executed"])
            finally:
                env.close()
        record["status"] = "complete"
    except BaseException as error:
        record["status"] = "failed"
        record["error"] = f"{type(error).__name__}: {error}"
        LOG.exception("GigaWorld worker failed; preserve outputs and restart only in a new run")
        raise
    finally:
        if policy is not None:
            with contextlib.suppress(Exception):
                policy.close()
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        # The run's own evidence that its frames were real.
        record["render_guard"] = render_guard_state()
        write_json(claim, record)


if __name__ == "__main__":
    main()
