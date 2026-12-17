"""Unified VLA policy loading for multi-model benchmark evaluation.

Provides a common interface so any supported VLA can be plugged into
LiberoEvalRunner or RoboCasa evaluation with zero caller-side branching.

Usage:
    from safevla.eval.policy_registry import load_policy, list_models

    policy_fn = load_policy("openvla", benchmark="libero_spatial", device="cuda:0")
    action = policy_fn(image, instruction)  # np.ndarray (action_dim,)

    # See all registered models
    for name, info in list_models().items():
        print(f"{name}: {info['description']}")

Adding a new model:
    1. Write a loader function: (config) -> Callable[[PIL.Image, str], np.ndarray]
    2. Register it with @register_model(name, description=..., benchmarks=[...])
    3. The loader receives a ModelConfig and must return the policy_fn callable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np
from PIL import Image


class PolicyFn(Protocol):
    """Policy callable: takes an image and language instruction, returns action."""

    def __call__(self, image: Image.Image, instruction: str) -> np.ndarray: ...


@dataclass
class ModelConfig:
    """Configuration passed to every model loader."""

    model_id: str = ""
    benchmark: str = "libero_spatial"
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelInfo:
    description: str
    params: str
    benchmarks: list[str]
    loader: Callable[[ModelConfig], PolicyFn]


_REGISTRY: dict[str, ModelInfo] = {}


def register_model(
    name: str,
    *,
    description: str,
    params: str = "?",
    benchmarks: list[str] | None = None,
):
    """Decorator to register a model loader."""

    def decorator(fn: Callable[[ModelConfig], PolicyFn]):
        _REGISTRY[name] = ModelInfo(
            description=description,
            params=params,
            benchmarks=benchmarks or [],
            loader=fn,
        )
        return fn

    return decorator


def list_models() -> dict[str, dict[str, Any]]:
    """Return info about all registered models (no imports triggered)."""
    return {
        name: {
            "description": info.description,
            "params": info.params,
            "benchmarks": info.benchmarks,
        }
        for name, info in _REGISTRY.items()
    }


def load_policy(
    model_name: str,
    *,
    benchmark: str = "libero_spatial",
    device: str = "cuda:0",
    **kwargs,
) -> PolicyFn:
    """Load a VLA model by name and return a policy_fn callable.

    Raises KeyError if model_name is not registered.
    """
    if model_name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY.keys()))
        raise KeyError(
            f"Unknown model {model_name!r}. Available: {available}"
        )
    info = _REGISTRY[model_name]
    cfg = ModelConfig(
        model_id=kwargs.pop("model_id", ""),
        benchmark=benchmark,
        device=device,
        extra=kwargs,
    )
    return info.loader(cfg)


# Alias for callers that prefer `get_policy` naming.
get_policy = load_policy


# ---------------------------------------------------------------------------
# Model loaders — each import is deferred to avoid pulling deps at import time
# ---------------------------------------------------------------------------

# Benchmark-to-unnorm-key mapping for OpenVLA family
_OPENVLA_UNNORM_KEYS = {
    "libero_spatial": "libero_spatial",
    "libero_object": "libero_object",
    "libero_goal": "libero_goal",
    "libero_10": "libero_10",
}

_OPENVLA_CHECKPOINTS = {
    "libero_spatial": "openvla/openvla-7b-finetuned-libero-spatial",
    "libero_object": "openvla/openvla-7b-finetuned-libero-object",
    "libero_goal": "openvla/openvla-7b-finetuned-libero-goal",
    "libero_10": "openvla/openvla-7b-finetuned-libero-10",
}


@register_model(
    "openvla",
    description="OpenVLA 7B — Llama-2 + Prismatic VLM, action-token discretization",
    params="7B",
    benchmarks=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
)
def _load_openvla(cfg: ModelConfig) -> PolicyFn:
    import torch
    from transformers import AutoConfig, AutoProcessor
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    model_id = cfg.model_id or _OPENVLA_CHECKPOINTS.get(
        cfg.benchmark, "openvla/openvla-7b"
    )
    unnorm_key = _OPENVLA_UNNORM_KEYS.get(cfg.benchmark, "bridge_orig")
    dt = getattr(torch, cfg.dtype, torch.bfloat16)

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model_cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    ModelCls = get_class_from_dynamic_module(
        model_cfg.auto_map["AutoModelForVision2Seq"], model_id,
    )
    vla = ModelCls.from_pretrained(
        model_id, torch_dtype=dt, low_cpu_mem_usage=True,
    ).to(cfg.device)
    vla.eval()

    def policy_fn(image: Image.Image, instruction: str) -> np.ndarray:
        prompt = f"In: What action should the robot take to {instruction}?\nOut:"
        inputs = processor(prompt, image).to(cfg.device, dtype=dt)
        with torch.no_grad():
            action = vla.predict_action(
                **inputs, unnorm_key=unnorm_key, do_sample=False,
            )
        return action

    return policy_fn


@register_model(
    "safevla-grpo-openvla-7b",
    description="Matched OpenVLA A/B/C/D evaluation using the training policy and language-model LoRA",
    params="7B",
    benchmarks=["libero_spatial"],
)
def _load_downstream_openvla(cfg: ModelConfig) -> PolicyFn:
    """No legacy predict_action shortcut: A and trained arms share decoding.

    Provenance/last-step/test-split gating lives in downstream_protocol.py.
    Adapter tensors must match exactly after loading, not merely avoid an error.
    """
    import torch
    from pathlib import Path
    from safevla.training.openvla_policy import OpenVLAConfig, OpenVLAPolicy
    if not cfg.model_id or not all(cfg.extra.get(k) for k in ("revision", "code_revision", "unnorm_key")):
        raise ValueError("matched downstream evaluation requires pinned model/assets/code and normalization")
    if cfg.extra.get("numeric_mode", "bf16") != "bf16":
        raise ValueError("this numeric mode requires the approved task 02 policy implementation")
    policy = OpenVLAPolicy.load(OpenVLAConfig(
        model_id=cfg.model_id, revision=cfg.extra["revision"], code_revision=cfg.extra["code_revision"],
        unnorm_key=cfg.extra["unnorm_key"], device=cfg.device,
        do_sample=False, apply_lora=False, gradient_checkpointing=False,
    ))
    checkpoint = cfg.extra.get("checkpoint")
    if checkpoint is not None:
        from peft import PeftModel, get_peft_model_state_dict
        from peft.utils.save_and_load import load_peft_weights
        checkpoint = Path(checkpoint)
        if not (checkpoint / "adapter_model.safetensors").is_file():
            raise ValueError("a local, explicit safetensors adapter checkpoint is required")
        expected = load_peft_weights(str(checkpoint), device="cpu")
        # Training attaches LoRA ONLY to language_model, not the outer VLM.
        policy.model.language_model = PeftModel.from_pretrained(
            policy.model.language_model, str(checkpoint), is_trainable=False,
        )
        actual = get_peft_model_state_dict(policy.model.language_model)
        if set(actual) != set(expected) or any(
            not torch.equal(actual[k].detach().cpu(), value) for k, value in expected.items()
        ):
            raise ValueError("adapter reload differs from checkpoint tensors")
    policy.model.eval()
    def policy_fn(image, instruction):
        return policy.act(image, instruction).action
    policy_fn.training_policy = policy
    policy_fn.adapter_loaded = checkpoint is not None
    return policy_fn


def _quat_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [x, y, z, w] -> 3-D axis-angle.

    Matches OFT's experiments/robot/libero/libero_utils.py:quat2axisangle.
    Required because the LIBERO 8-D proprio expected by OFT is
    (eef_pos, eef_axisangle, gripper_qpos) — NOT (eef_pos, eef_quat).
    """
    q = np.asarray(quat, dtype=np.float64)
    # Clip to avoid NaN from acos when the quaternion is slightly outside [-1,+1].
    w = float(np.clip(q[3], -1.0, 1.0))
    den = float(np.sqrt(max(1.0 - w * w, 0.0)))
    if den < 1e-8:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * np.arccos(w)
    return (q[:3] / den) * angle


# ---------------------------------------------------------------------------
# πRL (π0.5 + GRPO/PPO RL post-training, RLinf/RLinf-Pi05-PPO-LIBERO-130).
#
# π0.5 is a flow-matching policy → needs the JAX/PyTorch openpi loader, not
# vanilla HF transformers.  That code lives in /path/to/openpi which has its
# OWN venv (.venv-3.11) with robosuite 1.5 (for RoboCasa).  LIBERO needs
# robosuite 1.4 so we can't run sim + inference in the same venv.
#
# Solution: openpi venv serves the policy over websocket
# (`openpi/scripts/serve_policy.py`), our main venv runs the LIBERO sim
# and queries the server per env step.  Same pattern the project already
# uses for RoboCasa pi05 evals.
#
# Bring up the server side before eval:
#   bash scripts/run_pi_rl_server.sh  # blocks until Ctrl-C
# Then run eval with --model pi-rl in this venv; the wrapper auto-connects
# to PI_RL_SERVER (default 127.0.0.1:8000).

class _PiRLClientPolicy:
    """Websocket client wrapping the openpi serve_policy server."""

    # openpi pi05_libero ships action_horizon=10; replan every 5 steps.
    ACTION_HORIZON = 10
    REPLAN_STEPS = 5
    _RESIZE_SIZE = 224

    def __init__(self, host: str, port: int):
        from collections import deque
        from openpi_client import websocket_client_policy as _ws
        self._client = _ws.WebsocketClientPolicy(host, port)
        self._queue: "deque[np.ndarray]" = deque()
        # LiberoEvalRunner.run_episode populates this each step via
        # `if hasattr(policy_fn, "_last_env_obs"): policy_fn._last_env_obs = obs`
        # — must exist as an attribute (not just settable) for that check.
        self._last_env_obs = None

    def reset(self) -> None:
        self._queue.clear()

    def __call__(self, image: "Image.Image", instruction: str) -> "np.ndarray":
        if self._queue:
            return self._queue.popleft()

        env_obs = getattr(self, "_last_env_obs", None)
        if env_obs is None:
            raise RuntimeError(
                "pi-rl policy needs _last_env_obs from runner. "
                "Ensure LiberoEvalRunner sets policy_fn._last_env_obs = obs each step."
            )

        from openpi_client import image_tools

        # 180° rotate + resize-with-pad to 224×224.
        img = np.ascontiguousarray(env_obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(env_obs["robot0_eye_in_hand_image"][::-1, ::-1])
        img = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(img, self._RESIZE_SIZE, self._RESIZE_SIZE),
        )
        wrist = image_tools.convert_to_uint8(
            image_tools.resize_with_pad(wrist, self._RESIZE_SIZE, self._RESIZE_SIZE),
        )

        # 8-D proprio: eef_pos(3) + eef_axisangle(3) + gripper_qpos(2).
        eef_pos = np.asarray(env_obs["robot0_eef_pos"], dtype=np.float64)
        eef_aa = _quat_to_axis_angle(env_obs["robot0_eef_quat"])
        gripper = np.asarray(env_obs["robot0_gripper_qpos"], dtype=np.float64)
        state = np.concatenate([eef_pos, eef_aa, gripper]).astype(np.float32)

        element = {
            "observation/image": img,
            "observation/wrist_image": wrist,
            "observation/state": state,
            "prompt": str(instruction),
        }
        action_chunk = self._client.infer(element)["actions"]
        # Map pi0.5 gripper convention [-1,+1] (open→close) -> OpenVLA [0,1]
        # (close→open); LiberoEvalRunner re-inverts back to LIBERO native.
        for i in range(min(self.REPLAN_STEPS, len(action_chunk))):
            # Must copy: msgpack returns a read-only ndarray view.
            a = np.array(action_chunk[i], dtype=np.float64, copy=True)
            a[-1] = (1.0 - a[-1]) / 2.0
            self._queue.append(a)
        return self._queue.popleft()


@register_model(
    "pi-rl",
    description=(
        "πRL (π0.5 + PPO, RLinf-Pi05-PPO-LIBERO-130, single multi-task ckpt) "
        "— flow-matching policy served via openpi websocket (port 8000 by default); "
        "client lives in main venv, server in the openpi venv. The πRL paper reports a 97.9% LIBERO average."
    ),
    params="3B",
    benchmarks=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
)
def _load_pi_rl(cfg: "ModelConfig") -> "PolicyFn":
    import os
    host = os.environ.get("PI_RL_HOST", cfg.extra.get("host", "127.0.0.1"))
    port = int(os.environ.get("PI_RL_PORT", cfg.extra.get("port", 8000)))
    return _PiRLClientPolicy(host=host, port=port)


_COSMOS_POLICY_REPO = "/tmp/cosmos-policy"
_COSMOS_POLICY_GIT = "https://github.com/NVlabs/cosmos-policy.git"
_COSMOS_POLICY_HF_REPO = "nvidia/Cosmos-Policy-LIBERO-Predict2-2B"


def _ensure_cosmos_policy_repo() -> str:
    """Clone NVlabs/cosmos-policy to /tmp if absent; add to sys.path (no pip install)."""
    import os
    import subprocess
    import sys

    repo = os.environ.get("COSMOS_POLICY_REPO", _COSMOS_POLICY_REPO)
    if not os.path.isdir(os.path.join(repo, "cosmos_policy")):
        subprocess.check_call(
            ["git", "clone", "--depth", "1", _COSMOS_POLICY_GIT, repo],
        )
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


@register_model(
    "cosmos-policy-libero",
    description=(
        "Cosmos-Policy 2B — NVIDIA Cosmos-Predict2 diffusion-transformer VLA, "
        "98.5% LIBERO average reported by its authors"
    ),
    params="2B",
    benchmarks=["libero_spatial", "libero_object", "libero_goal", "libero_10"],
)
def _load_cosmos_policy_libero(cfg: ModelConfig) -> PolicyFn:
    """Load Cosmos-Policy-LIBERO-Predict2-2B and return a (image, instruction) -> action fn.

    Weights: `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` on HuggingFace (not gated).
    Single checkpoint covers all 4 LIBERO suites. Downloaded on first call via
    huggingface_hub.snapshot_download to `~/.cache/huggingface/hub/`.

    Heavy upstream deps (flash-attn, transformer-engine, megatron-core,
    natten, torch 2.7 cu128) conflict with the main SafeVLA venv's
    torch 2.11 + robosuite 1.4 stack. **Run this loader from a dedicated
    `cosmos_policy_env`** set up per NVlabs/cosmos-policy README. The loader
    auto-clones the upstream repo to /tmp/cosmos-policy but does NOT install
    anything into site-packages.

    Inference uses NVIDIA's `get_action` utility: 9-dim proprio (gripper_qpos +
    eef_pos + eef_quat), two 224x224 RGB views (agentview + eye_in_hand), T5
    text embedding looked up from the checkpoint's precomputed pickle.
    Returns 16-step action chunk (executed open-loop, requery at chunk end).
    """
    import collections
    import os
    import types

    import torch

    _ensure_cosmos_policy_repo()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError(
            "Cosmos-Policy needs huggingface_hub. `uv pip install huggingface-hub`."
        ) from e

    try:
        from cosmos_policy.experiments.robot.cosmos_utils import (
            get_action,
            get_model,
            init_t5_text_embeddings_cache,
            load_dataset_stats,
        )
        from cosmos_policy.experiments.robot.libero.run_libero_eval import (
            prepare_observation,
        )
    except ImportError as e:
        raise ImportError(
            "Cosmos-Policy upstream has heavy deps (flash-attn, "
            "transformer-engine, megatron-core, natten, torch==2.7 cu128). "
            "Do NOT install into the main SafeVLA venv. Create a dedicated "
            "env following NVlabs/cosmos-policy README:\n"
            "  git clone https://github.com/NVlabs/cosmos-policy /tmp/cosmos-policy\n"
            "  cd /tmp/cosmos-policy && uv sync --extra cu128 --group libero\n"
            "Then re-run this loader from that env.\n"
            f"Underlying error: {e}"
        ) from e

    # Resolve checkpoint + auxiliary files from HF (single local snapshot)
    ckpt_repo = cfg.extra.get("checkpoint_repo") or cfg.model_id or _COSMOS_POLICY_HF_REPO
    local_dir = cfg.extra.get("local_dir") or snapshot_download(
        repo_id=ckpt_repo, allow_patterns=[
            "Cosmos-Policy-LIBERO-Predict2-2B.pt",
            "config.json",
            "libero_dataset_statistics.json",
            "libero_t5_embeddings.pkl",
        ],
    )
    ckpt_path = os.path.join(local_dir, "Cosmos-Policy-LIBERO-Predict2-2B.pt")
    dataset_stats_path = os.path.join(local_dir, "libero_dataset_statistics.json")
    t5_embeddings_path = os.path.join(local_dir, "libero_t5_embeddings.pkl")

    # Build a draccus-style eval config with the exact flags the upstream
    # README uses to reproduce 98.5% SR on LIBERO (see
    # cosmos_policy/experiments/robot/libero/run_libero_eval.py docstring).
    dp_cfg = types.SimpleNamespace(
        model_family="cosmos",
        config="cosmos_predict2_2b_480p_libero__inference_only",
        suite="libero",
        ckpt_path=ckpt_path,
        # Cosmos expects this path relative to the repo/import root; an
        # absolute path is converted into an invalid dotted module name.
        config_file="cosmos_policy/config/config.py",
        use_third_person_image=True,
        num_third_person_images=1,
        use_wrist_image=True,
        num_wrist_images=1,
        use_proprio=True,
        flip_images=True,
        use_variance_scale=False,
        use_jpeg_compression=True,
        ar_future_prediction=False,
        ar_value_prediction=False,
        ar_qvalue_prediction=False,
        num_denoising_steps_action=5,
        num_denoising_steps_future_state=1,
        num_denoising_steps_value=1,
        unnormalize_actions=True,
        normalize_proprio=True,
        dataset_stats_path=dataset_stats_path,
        t5_text_embeddings_path=t5_embeddings_path,
        trained_with_image_aug=True,
        chunk_size=16,
        num_open_loop_steps=16,
        deterministic=True,
        seed=195,
        randomize_seed=False,
        data_collection=False,
        num_queries_best_of_n=1,
        use_parallel_inference=False,
        unnorm_key="libero",
    )
    # Allow caller to override any field from cfg.extra (e.g. seed)
    for k, v in cfg.extra.items():
        if k not in ("checkpoint_repo", "local_dir"):
            setattr(dp_cfg, k, v)

    # Instantiate model + caches
    # Current Cosmos-Policy HEAD resolves the base Cosmos-Predict2 checkpoint
    # while importing experiment configs, before `s3_checkpoint_dir=ckpt_path`
    # can override it. That base repo is gated, while the LIBERO fine-tuned
    # checkpoint is already resolved above. Avoid the import-time download; the
    # actual model load still uses `ckpt_path`.
    try:
        from cosmos_policy._src.imaginaire.utils import checkpoint_db

        checkpoint_db.get_checkpoint_path = lambda uri: uri
    except Exception:
        pass
    model, cosmos_config = get_model(dp_cfg)
    dataset_stats = load_dataset_stats(dataset_stats_path)
    init_t5_text_embeddings_cache(t5_embeddings_path, worker_id=0)

    action_queue: collections.deque = collections.deque(maxlen=dp_cfg.num_open_loop_steps)

    def policy_fn(image: Image.Image, instruction: str) -> np.ndarray:
        env_obs = getattr(policy_fn, "_last_env_obs", None)
        if env_obs is None:
            raise RuntimeError(
                "cosmos-policy loader needs raw env obs dict via "
                "policy_fn._last_env_obs (set by LiberoEvalRunner). "
                "Upgrade libero_runner.py or call via the unified pipeline."
            )

        if not action_queue:
            observation = prepare_observation(
                env_obs, resize_size=224, flip_images=dp_cfg.flip_images,
            )
            with torch.no_grad():
                action_return_dict = get_action(
                    dp_cfg,
                    model,
                    dataset_stats,
                    observation,
                    instruction,
                    seed=dp_cfg.seed,
                    randomize_seed=dp_cfg.randomize_seed,
                    num_denoising_steps_action=dp_cfg.num_denoising_steps_action,
                    generate_future_state_and_value_in_parallel=True,
                )
            action_queue.extend(action_return_dict["actions"])

        action = np.asarray(action_queue.popleft(), dtype=np.float64)
        # Cosmos outputs 7-dim LIBERO-native action (gripper: -1 open / +1 close).
        # LiberoEvalRunner._postprocess_action assumes OpenVLA convention
        # (gripper in [0,1], re-inverts). Remap to OpenVLA so postprocess
        # yields the correct LIBERO action: g' = (1 - g_libero) / 2.
        action[-1] = (1.0 - action[-1]) / 2.0
        return action

    policy_fn._last_env_obs = None  # runner sets each step
    policy_fn.reset = lambda: action_queue.clear()  # type: ignore
    return policy_fn
