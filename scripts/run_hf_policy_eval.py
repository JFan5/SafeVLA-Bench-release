#!/usr/bin/env python
"""LIBERO evaluation of a torch / Hugging Face checkpoint with safety logging.

Covers the lerobot-format policies (SmolVLA, X-VLA), MolmoAct2, VLANeXt,
VLA-Adapter, SimVLA, UniVLA, InternVLA-M1, MemoryVLA, OpenVLA-OFT and RIPT-VLA.
Only the
*policy* comes from upstream. The environment loop, the render guard and the
per-step safety signals stay with ``LiberoEvalRunner`` -- the STL pipeline needs
step-level simulator state that upstream vectorised evals do not keep -- so these
rows are protocol-identical to the pi0 / pi0.5 / GR00T ones. Each policy family
runs from its own venv; the loaders import lazily.

lerobot policies: the observation is rebuilt in the exact layout of lerobot's
``LiberoEnv`` and then pushed through lerobot's own chain, unmodified:

    preprocess_observation -> env_preprocessor -> preprocessor
        -> policy.select_action -> postprocessor -> env_postprocessor

so image flips, state layout, normalisation, X-VLA's domain id and its
rot6d -> axis-angle conversion are whatever the pinned lerobot does.

MolmoAct2: ``model.predict_action`` from the checkpoint's own remote code, fed
the same LIBERO convention its training data (HuggingFaceVLA/libero, through the
repo's vendored lerobot env) uses: both cameras rotated 180 degrees, 8-dim state
(eef pos, eef axis-angle, gripper qpos), delta end-effector control, and the
checkpoint's n_action_steps=10 of each 10-step chunk executed before replanning.

VLANeXt: the authors' own eval helpers, imported from their checkout
($VLANEXT_ROOT) -- ``_make_eval_observation`` (180-degree rotation, 0.9 centre
crop, image / state / action histories), ``get_action`` and
``_denormalize_action`` -- with the settings of their libero_bench_config.yaml
(5 flow-matching steps, 8 of each chunk executed). One checkpoint per suite.

VLA-Adapter: likewise the authors' ``initialize_model`` / ``prepare_observation``
/ ``get_action`` from $VLA_ADAPTER_ROOT, with the flags of their README eval
command (proprio, two images, no FiLM, Pro checkpoints, full 8-step chunks).

SimVLA: the authors evaluate through a websocket server; its ``load_model`` and
``infer`` are called in-process instead, with the observation their default
client builds (180-degree rotation, openpi ``resize_with_pad`` to 224, 8-dim
state) and its replan_steps=5 of each 10-step chunk.

UniVLA: the model is queried every step for latent-action tokens, which the
authors' ActionDecoder turns into a 12-step window and ensembles over time. The
decoder class and get_latent_action come from $UNIVLA_ROOT; the few lines that
thread the latent-action history through the prompt are copied from their
eval_libero loop, since upstream has them inline.

InternVLA-M1: the authors' M1Inference client wrapper (action stats, chunking,
resize) is kept; only its websocket transport is replaced by a direct call to
the model's predict_action, with the server's own bf16 cast and PIL conversion.

MemoryVLA: the authors' deploy.py builds its MemVLAService at import from argv;
it is imported with the argv of their eval_libero.sh (cfg_scale 1.5, action
chunking, window 8) and its step() is used as is. The image takes the same
route as through their Flask client -- JPEG quality 95, then a file the service
opens. One deviation, forced by the 24 GB card: they serve fp32, here bf16.

OpenVLA-OFT: the official repo's initialize_model / prepare_observation /
get_action with its LIBERO.md flags. This project's earlier OFT rows came from a
reimplemented preprocessing path that lost 33-86 pp of SR; this one does not
reimplement anything, which is the point of running it.

RIPT-VLA: RL post-training on top of those same OFT checkpoints -- a LoRA
adapter, an action head and a Laplace scale head. Its own OpenVLA_OFT_Policy
loads all three; actions come from its get_vla_action_batch with the
deterministic settings its eval path uses (use_laplace_sampling=False,
scale_factor=1.0).

Single process (PARALLEL=1): one A10 also hosts LIBERO's EGL renderer, and the
account-level parallelism is across SGE jobs (one suite per job).

    PARALLEL=1 <lerobot-env>/bin/python scripts/run_hf_policy_eval.py \\
        --policy smolvla_libero --benchmark libero_spatial --episodes 20 \\
        2>&1 | tee logs/run_hf_policy_eval_$(date +%Y%m%d_%H%M%S).log
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from run_pi05_eval import (  # noqa: E402
    GpuMemorySampler, PROJECT_MAX_STEPS, _git_commit, _gpu_name, quat2axisangle,
)
from safevla.paths import eval_run_dir, make_timestamp  # noqa: E402
from safevla.eval.robosuite_render_guard import guard_report, install_render_guard  # noqa: E402

logger = logging.getLogger("run_hf_policy_eval")

# policy key -> canonical model name, hub id, and the controller mode the
# checkpoint was trained for (lerobot docs: X-VLA runs with
# --env.control_mode=absolute, SmolVLA with the default relative mode).
POLICY_SPECS: dict[str, dict[str, str]] = {
    "smolvla_libero": {
        "model": "smolvla",
        "repo_id": "HuggingFaceVLA/smolvla_libero",
        "control_mode": "relative",
    },
    "xvla_libero": {
        "model": "x-vla",
        "repo_id": "lerobot/xvla-libero",
        "control_mode": "absolute",
    },
    "molmoact2_libero": {
        "model": "molmoact2",
        "repo_id": "allenai/MolmoAct2-LIBERO",
        "control_mode": "relative",
    },
    "vlanext_libero": {
        "model": "vlanext",
        "repo_id": "DravenALG/VLANeXt",
        "control_mode": "relative",
    },
    "simvla_libero": {
        "model": "simvla",
        "repo_id": "YuankaiLuo/SimVLA-LIBERO",
        "control_mode": "relative",
    },
    "univla_libero": {
        "model": "univla",
        "repo_id": "qwbu/univla-7b-224-sft-libero",
        "control_mode": "relative",
    },
    "internvla_m1_libero": {
        "model": "internvla-m1",
        "repo_id": "InternRobotics/InternVLA-M1-LIBERO-{Spatial,Object,Goal,Long}",
        "control_mode": "relative",
    },
    "memoryvla_libero": {
        "model": "memoryvla",
        "repo_id": "shihao1895/memvla-libero-{spatial,object,goal,100}",
        "control_mode": "relative",
    },
    "openvla_oft_libero": {
        "model": "openvla-oft-7b",
        "repo_id": "moojink/openvla-7b-oft-finetuned-libero-{spatial,object,goal,10}",
        "control_mode": "relative",
    },
    "ript_vla_libero": {
        "model": "ript-vla-7b",
        "repo_id": "tanshh97/RIPT_VLA (LoRA + heads on moojink/openvla-7b-oft-finetuned-libero-*)",
        "control_mode": "relative",
    },
    "vla_adapter_libero": {
        "model": "vla-adapter",
        "repo_id": "VLA-Adapter/LIBERO-{Spatial,Object,Goal,Long}-Pro",
        "control_mode": "relative",
    },
}

# The authors recommend their Pro checkpoints; one per suite. Kept as plain
# directories, not HF-cache snapshots: their loader writes into the checkpoint
# folder (update_auto_map, modeling-file sync) and would write through the
# cache's symlinks into shared blobs.
UNIVLA_CKPT_ROOT = "/path/to/checkpoints/UniVLA"
UNIVLA_SUITE_DIR = {
    "libero_spatial": "univla-libero-spatial",
    "libero_object": "univla-libero-object",
    "libero_goal": "univla-libero-goal",
    "libero_10": "univla-libero-10",
}
INTERNVLA_M1_CKPT_ROOT = "/path/to/checkpoints/InternVLA-M1"
INTERNVLA_M1_SUITE_DIR = {
    "libero_spatial": "LIBERO-Spatial",
    "libero_object": "LIBERO-Object",
    "libero_goal": "LIBERO-Goal",
    "libero_10": "LIBERO-Long",
}
MEMORYVLA_CKPT_ROOT = "/path/to/checkpoints/MemoryVLA"
MEMORYVLA_SUITE_CKPT = {  # libero_10 is served by the authors' libero-100 checkpoint
    "libero_spatial": "memvla-libero-spatial",
    "libero_object": "memvla-libero-object",
    "libero_goal": "memvla-libero-goal",
    "libero_10": "memvla-libero-100",
}
OPENVLA_OFT_CKPT_ROOT = "/path/to/checkpoints/OpenVLA-OFT"
OPENVLA_OFT_SUITE_DIR = {
    "libero_spatial": "openvla-7b-oft-finetuned-libero-spatial",
    "libero_object": "openvla-7b-oft-finetuned-libero-object",
    "libero_goal": "openvla-7b-oft-finetuned-libero-goal",
    "libero_10": "openvla-7b-oft-finetuned-libero-10",
}
RIPT_VLA_CKPT_ROOT = "/path/to/checkpoints/RIPT-VLA/openvla_oft"
RIPT_VLA_SUITE_NAME = {
    "libero_spatial": "LIBERO_SPATIAL",
    "libero_object": "LIBERO_OBJECT",
    "libero_goal": "LIBERO_GOAL",
    "libero_10": "LIBERO_LONG",
}
VLA_ADAPTER_CKPT_ROOT = "/path/to/checkpoints/VLA-Adapter"
VLA_ADAPTER_SUITE_DIR = {
    "libero_spatial": "LIBERO-Spatial-Pro",
    "libero_object": "LIBERO-Object-Pro",
    "libero_goal": "LIBERO-Goal-Pro",
    "libero_10": "LIBERO-Long-Pro",
}

# VLANeXt config/libero_bench_config.yaml, verbatim where it affects inference.
VLANEXT_BENCH_CONFIG = {
    "data": {"augmentation": {"center_crop": True, "center_crop_ratio": 0.9}},
    "model": {"diffusion_steps": 5, "scheduler_type": "flow_match"},
    "eval": {"num_steps_execute": 8, "image_size": 256},
}

# MolmoAct2 reports fp32 inference (~24-26 GB); an A10 has 24 GB shared with the
# EGL renderer, so this runs the model card's documented bfloat16 path instead.
MOLMOACT2_DTYPE = "bfloat16"


def make_lerobot_policy(policy_key: str, device: str = "cuda"):
    """Load a lerobot checkpoint and wrap it as a LiberoEvalRunner policy_fn."""
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    spec = POLICY_SPECS[policy_key]
    repo_id, control_mode = spec["repo_id"], spec["control_mode"]

    t0 = time.time()
    policy_cfg = PreTrainedConfig.from_pretrained(repo_id)
    policy_cfg.pretrained_path = repo_id
    policy_cfg.device = device
    policy = get_policy_class(policy_cfg.type).from_pretrained(repo_id, config=policy_cfg)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=repo_id,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=LiberoEnvConfig(), policy_cfg=policy_cfg
    )
    logger.info(
        "[%s] loaded %s (type=%s, n_action_steps=%s, chunk_size=%s, control_mode=%s) in %.1fs",
        spec["model"], repo_id, policy_cfg.type, getattr(policy_cfg, "n_action_steps", None),
        getattr(policy_cfg, "chunk_size", None), control_mode, time.time() - t0,
    )

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = policy_cfg
        # Absolute pose targets must not go through the runner's [-1, 1] clip.
        absolute_actions = control_mode == "absolute"

        def __init__(self):
            self._env = None

        def bind_env(self, env) -> None:
            # Same switch, at the same point (after the settle steps), as
            # lerobot's LiberoEnv.reset().
            self._env = env
            for robot in env.env.robots:
                robot.controller.use_delta = control_mode == "relative"

        def reset(self) -> None:
            policy.reset()

        def _raw_observation(self, obs: dict) -> dict:
            controller = self._env.env.robots[0].controller
            return {
                "pixels": {
                    "image": np.ascontiguousarray(obs["agentview_image"]),
                    "image2": np.ascontiguousarray(obs["robot0_eye_in_hand_image"]),
                },
                "robot_state": {
                    "eef": {
                        "pos": obs["robot0_eef_pos"][None],
                        "quat": obs["robot0_eef_quat"][None],
                        "mat": np.asarray(controller.ee_ori_mat)[None],
                    },
                    "gripper": {
                        "qpos": obs["robot0_gripper_qpos"][None],
                        "qvel": obs["robot0_gripper_qvel"][None],
                    },
                    "joints": {
                        "pos": obs["robot0_joint_pos"][None],
                        "vel": obs["robot0_joint_vel"][None],
                    },
                },
            }

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None or self._env is None:
                raise RuntimeError("lerobot policy needs _last_env_obs and bind_env from the runner")
            t = time.time()
            observation = preprocess_observation(self._raw_observation(obs))
            observation["task"] = [str(instruction)]
            observation = env_preprocessor(observation)
            observation = preprocessor(observation)
            with torch.inference_mode():
                action = policy.select_action(observation)
            action = postprocessor(action)
            action = env_postprocessor({"action": action})["action"]
            PolicyFn.infer_calls += 1
            PolicyFn.infer_seconds += time.time() - t

            action = action.to("cpu").numpy().astype(np.float64)
            assert action.shape == (1, 7), action.shape
            action = action[0]
            # lerobot emits the LIBERO-native gripper (-1 open, +1 close);
            # LiberoEvalRunner._postprocess_action expects the OpenVLA convention
            # and maps it back, so the round trip is the identity on sign.
            action[-1] = (1.0 - action[-1]) / 2.0
            return action

    return PolicyFn()


def make_molmoact2_policy(policy_key: str, device: str = "cuda"):
    """Load MolmoAct2-LIBERO and wrap it as a LiberoEvalRunner policy_fn."""
    import collections

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    spec = POLICY_SPECS[policy_key]
    repo_id = spec["repo_id"]
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        repo_id, trust_remote_code=True, dtype=getattr(torch, MOLMOACT2_DTYPE)
    ).to(device).eval()
    n_action_steps = 10  # norm_stats.json: metadata_by_tag/libero/n_action_steps
    logger.info("[%s] loaded %s dtype=%s n_action_steps=%d in %.1fs",
                spec["model"], repo_id, MOLMOACT2_DTYPE, n_action_steps, time.time() - t0)

    class _Config:
        type = "molmoact2"
        chunk_size = 10

    _Config.n_action_steps = n_action_steps
    queue: collections.deque = collections.deque()

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config

        def reset(self) -> None:
            queue.clear()

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            if queue:
                return queue.popleft()
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("MolmoAct2 policy needs _last_env_obs from the runner")
            images = [
                np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            ]
            state = np.concatenate([
                obs["robot0_eef_pos"],
                quat2axisangle(obs["robot0_eef_quat"].copy()),
                obs["robot0_gripper_qpos"],
            ]).astype(np.float32)
            t = time.time()
            with torch.inference_mode(), torch.autocast("cuda" if torch.cuda.is_available() else "cpu", dtype=getattr(torch, MOLMOACT2_DTYPE)):
                out = model.predict_action(
                    processor=processor, images=images, task=str(instruction), state=state,
                    norm_tag="libero", inference_action_mode="continuous",
                    enable_depth_reasoning=False, num_steps=10, normalize_language=True,
                    enable_cuda_graph=False,
                )
            PolicyFn.infer_calls += 1
            PolicyFn.infer_seconds += time.time() - t
            chunk = np.asarray(torch.as_tensor(out.actions).float().cpu().numpy(), dtype=np.float64)
            chunk = chunk.reshape(-1, chunk.shape[-1])
            assert chunk.shape[0] >= n_action_steps and chunk.shape[1] == 7, chunk.shape
            for a in chunk[:n_action_steps]:
                a = a.copy()
                # LIBERO-native gripper -> the OpenVLA convention the runner maps back from.
                a[-1] = (1.0 - a[-1]) / 2.0
                queue.append(a)
            return queue.popleft()

    return PolicyFn()


def make_vlanext_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Load the per-suite VLANeXt checkpoint and wrap the authors' eval helpers."""
    import os

    from huggingface_hub import snapshot_download

    # Their image resize goes through tf.image; left alone, TensorFlow would claim
    # the whole 24 GB card next to the torch model and the EGL renderer.
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

    vlanext_root = os.environ.get("VLANEXT_ROOT", "/path/to/libero-models/VLANeXt")
    if vlanext_root not in sys.path:
        sys.path.insert(0, vlanext_root)
    from src.datasets.libero_act import (
        get_libero_action_stats,
        get_libero_normalization_suite_name,
        normalize_libero_action_stats_version,
    )
    from src.evaluation.libero_bench.parallel_eval_utils import (
        _denormalize_action,
        _get_normalized_zero_action,
        _make_eval_observation,
    )
    from src.evaluation.libero_bench.robot_utils import get_action, get_model
    from src.evaluation.libero_bench.VLANeXt_utils import get_processor

    spec = POLICY_SPECS[policy_key]
    ckpt = Path(snapshot_download(spec["repo_id"], local_files_only=True)) / f"VLANeXt_{suite}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    class _NS:
        def __init__(self, d):
            for k, v in d.items():
                setattr(self, k, _NS(v) if isinstance(v, dict) else v)

    raw = json.loads(json.dumps(VLANEXT_BENCH_CONFIG))
    raw["eval"]["finetuned_checkpoint"] = str(ckpt)
    raw["eval"]["task_suite_name"] = suite
    cfg = _NS(raw)

    t0 = time.time()
    model = get_model(cfg)
    processor = get_processor(cfg)
    data_cfg = model.train_config["data"]
    action_min, action_max = get_libero_action_stats(
        get_libero_normalization_suite_name(
            data_cfg["task_suite_name"], configured_suite_name=data_cfg.get("normalization_suite_name")
        ),
        normalize_libero_action_stats_version(data_cfg.get("normalization_stats_version")),
    )
    input_modality = data_cfg.get("input_modality", "image")
    view_mode = data_cfg.get("view_mode", "single")
    n_exec = int(cfg.eval.num_steps_execute)
    logger.info("[vlanext] loaded %s (train suite=%s, modality=%s, view=%s, exec=%d) in %.1fs",
                ckpt.name, data_cfg["task_suite_name"], input_modality, view_mode, n_exec, time.time() - t0)

    class _Config:
        type = "vlanext"
        n_action_steps = n_exec
        chunk_size = getattr(model, "num_actions", None)

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config

        def __init__(self):
            self.reset()

        def reset(self) -> None:
            self._state = {
                "replay_images": [], "image_history": [], "image_history_wrist": [],
                "state_history": [], "action_history": [], "action_buffer": [],
                "history_action_pad": _get_normalized_zero_action(
                    action_min, action_max, getattr(model, "action_dim", 7)),
            }

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("VLANeXt policy needs _last_env_obs from the runner")
            st = self._state
            # The authors build the observation every step (it feeds the histories),
            # and only query the model when the executed part of the chunk is used up.
            observation = _make_eval_observation(
                obs, st, cfg.eval.image_size, True, 0.9, input_modality, view_mode)
            st["replay_images"].clear()  # video frames for their own recorder; unbounded otherwise
            if not st["action_buffer"]:
                t = time.time()
                chunks = get_action(cfg, model, [observation], [str(instruction)], processor=processor)
                PolicyFn.infer_calls += 1
                PolicyFn.infer_seconds += time.time() - t
                chunks = np.asarray(chunks)
                chunk = chunks[0] if chunks.ndim == 3 else chunks
                st["action_buffer"] = list(chunk[: min(n_exec, len(chunk))])
            raw_action = st["action_buffer"].pop(0)
            st["action_history"].append(raw_action)
            action = np.asarray(_denormalize_action(raw_action, action_min, action_max), dtype=np.float64)
            # LIBERO-native gripper -> the OpenVLA convention the runner maps back from.
            action[-1] = (1.0 - action[-1]) / 2.0
            return action

    return PolicyFn()


def make_vla_adapter_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Load the per-suite VLA-Adapter Pro checkpoint through the authors' eval code."""
    import os

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")  # their resize uses tf.image; keep TF off the card

    root = os.environ.get("VLA_ADAPTER_ROOT", "/path/to/libero-models/VLA-Adapter")
    if root not in sys.path:
        sys.path.insert(0, root)
    from experiments.robot.libero.run_libero_eval import (
        GenerateConfig, initialize_model, prepare_observation,
    )
    from experiments.robot.robot_utils import get_action, get_image_resize_size

    ckpt = Path(os.environ.get("VLA_ADAPTER_CKPT_ROOT", VLA_ADAPTER_CKPT_ROOT)) / VLA_ADAPTER_SUITE_DIR[suite]
    if not (ckpt / "config.json").is_file():
        raise FileNotFoundError(ckpt)
    cfg = GenerateConfig(
        pretrained_checkpoint=str(ckpt), task_suite_name=suite,
        use_proprio=True, num_images_in_input=2, use_film=False, use_pro_version=True,
    )
    t0 = time.time()
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    resize_size = get_image_resize_size(cfg)
    logger.info("[vla-adapter] loaded %s (unnorm_key=%s, open_loop=%d) in %.1fs",
                ckpt.name, cfg.unnorm_key, cfg.num_open_loop_steps, time.time() - t0)

    class _Config:
        type = "vla-adapter"
        n_action_steps = cfg.num_open_loop_steps
        chunk_size = cfg.num_open_loop_steps

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config
        ckpt_dir = str(ckpt)

        def __init__(self):
            self._queue: list = []

        def reset(self) -> None:
            self._queue = []

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("VLA-Adapter policy needs _last_env_obs from the runner")
            if not self._queue:
                observation, _ = prepare_observation(obs, resize_size)
                t = time.time()
                actions = get_action(
                    cfg, model, observation, str(instruction), processor=processor,
                    action_head=action_head, proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector,
                    use_film=cfg.use_film, use_minivlm=cfg.use_minivlm,
                )
                PolicyFn.infer_calls += 1
                PolicyFn.infer_seconds += time.time() - t
                self._queue = [np.asarray(a, dtype=np.float64) for a in actions][: cfg.num_open_loop_steps]
            # OpenVLA-family gripper convention (0 close, 1 open): exactly what
            # LiberoEvalRunner._postprocess_action expects, so no remapping here.
            return self._queue.pop(0)

    return PolicyFn()


def make_simvla_policy(policy_key: str, device: str = "cuda"):
    """Load SimVLA-LIBERO and call the authors' server-side infer() in-process."""
    import collections
    import os

    from huggingface_hub import snapshot_download
    from openpi_client import image_tools

    root = os.environ.get("SIMVLA_ROOT", "/path/to/libero-models/SimVLA")
    for path in (root, str(Path(root) / "evaluation" / "libero")):
        if path not in sys.path:
            sys.path.insert(0, path)
    import serve_smolvlm_libero as server

    spec = POLICY_SPECS[policy_key]
    ckpt = snapshot_download(spec["repo_id"], local_files_only=True)
    smolvlm = snapshot_download("HuggingFaceTB/SmolVLM-500M-Instruct", local_files_only=True)
    t0 = time.time()
    server.load_model(ckpt, str(Path(root) / "norm_stats" / "libero_norm.json"), smolvlm)
    replan_steps, resize = 5, 224  # libero_client.py defaults (WebSocketClient)
    logger.info("[simvla] loaded %s (horizon=%d, replan=%d) in %.1fs",
                spec["repo_id"], server.CONFIG["action_horizon"], replan_steps, time.time() - t0)

    class _Config:
        type = "simvla"
        n_action_steps = replan_steps
        chunk_size = server.CONFIG["action_horizon"]

    plan: collections.deque = collections.deque()

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config

        def reset(self) -> None:
            plan.clear()

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            if plan:
                return plan.popleft()
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("SimVLA policy needs _last_env_obs from the runner")
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            element = {
                "observation/image": image_tools.convert_to_uint8(image_tools.resize_with_pad(img, resize, resize)),
                "observation/wrist_image": image_tools.convert_to_uint8(image_tools.resize_with_pad(wrist, resize, resize)),
                "observation/state": np.concatenate([
                    obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                    obs["robot0_gripper_qpos"],
                ]).astype(np.float32),
                "prompt": str(instruction),
            }
            t = time.time()
            chunk = np.asarray(server.infer(element)["actions"], dtype=np.float64)
            PolicyFn.infer_calls += 1
            PolicyFn.infer_seconds += time.time() - t
            assert len(chunk) >= replan_steps and chunk.shape[1] == 7, chunk.shape
            for a in chunk[:replan_steps]:
                a = a.copy()
                # LIBERO-native gripper -> the OpenVLA convention the runner maps back from.
                a[-1] = (1.0 - a[-1]) / 2.0
                plan.append(a)
            return plan.popleft()

    return PolicyFn()


def make_univla_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Load the per-suite UniVLA checkpoint and its latent-action decoder."""
    import os

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")  # centre crop runs through tf.image

    import torch

    root = os.environ.get("UNIVLA_ROOT", "/path/to/libero-models/UniVLA")
    if root not in sys.path:
        sys.path.insert(0, root)
    from experiments.robot.libero.libero_utils import get_libero_image
    from experiments.robot.libero.run_libero_eval import ActionDecoder, GenerateConfig
    from experiments.robot.openvla_utils import get_processor
    from experiments.robot.robot_utils import get_image_resize_size, get_latent_action, get_model

    ckpt = Path(os.environ.get("UNIVLA_CKPT_ROOT", UNIVLA_CKPT_ROOT)) / UNIVLA_SUITE_DIR[suite]
    if not (ckpt / "config.json").is_file():
        raise FileNotFoundError(ckpt)
    cfg = GenerateConfig(
        pretrained_checkpoint=str(ckpt), action_decoder_path=str(ckpt / "action_decoder.pt"),
        task_suite_name=suite,
    )
    cfg.unnorm_key = suite
    t0 = time.time()
    action_decoder = ActionDecoder(cfg.window_size)
    action_decoder.net.load_state_dict(torch.load(cfg.action_decoder_path))
    action_decoder.eval().cuda()
    model = get_model(cfg)
    if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
        cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
    assert cfg.unnorm_key in model.norm_stats, cfg.unnorm_key
    processor = get_processor(cfg)
    resize_size = get_image_resize_size(cfg)
    detokenize = [f"<ACT_{i}>" for i in range(32)]
    logger.info("[univla] loaded %s (unnorm_key=%s, window=%d) in %.1fs",
                ckpt.name, cfg.unnorm_key, cfg.window_size, time.time() - t0)

    class _Config:
        type = "univla"
        n_action_steps = 1
        chunk_size = cfg.window_size

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config
        ckpt_dir = str(ckpt)

        def __init__(self):
            self._prev_hist = [""]

        def reset(self) -> None:
            action_decoder.reset()
            self._prev_hist = [""]

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("UniVLA policy needs _last_env_obs from the runner")
            observation = {
                "full_image": get_libero_image(obs, resize_size),
                "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"].copy()),
                                         obs["robot0_gripper_qpos"])),
            }
            t = time.time()
            # --- as in upstream eval_libero ---
            latent_action, visual_embed, generated_ids = get_latent_action(
                cfg, model, observation, str(instruction), processor=processor,
                hist_action=self._prev_hist[-1],
            )
            self._prev_hist.append("".join(detokenize[i.item() - 32001] for i in generated_ids[0]))
            stats = model.get_action_stats(cfg.unnorm_key)
            mask = stats.get("mask", np.ones_like(stats["q01"], dtype=bool))
            action = action_decoder(latent_action, visual_embed, mask,
                                    np.array(stats["q01"]), np.array(stats["q99"]))
            # --- end upstream ---
            PolicyFn.infer_calls += 1
            PolicyFn.infer_seconds += time.time() - t
            # OpenVLA-family gripper convention; the runner normalises and inverts it.
            return np.asarray(action, dtype=np.float64)

    return PolicyFn()


def make_internvla_m1_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Load the per-suite InternVLA-M1 checkpoint behind the authors' M1Inference wrapper."""
    import os

    import torch

    root = os.environ.get("INTERNVLA_M1_ROOT", "/path/to/libero-models/InternVLA-M1")
    if root not in sys.path:
        sys.path.insert(0, root)
    from deployment.model_server.tools import image_tools as m1_image_tools
    from examples.LIBERO import model2libero_interface as iface
    from InternVLA.model.framework.M1 import InternVLA_M1

    ckpt_dir = Path(os.environ.get("INTERNVLA_M1_CKPT_ROOT", INTERNVLA_M1_CKPT_ROOT)) / INTERNVLA_M1_SUITE_DIR[suite]
    ckpts = sorted((ckpt_dir / "checkpoints").glob("steps_*_pytorch_model.pt"))
    if len(ckpts) != 1:
        raise FileNotFoundError(f"expected one checkpoint under {ckpt_dir}/checkpoints, found {ckpts}")
    ckpt = ckpts[0]

    t0 = time.time()
    vla = InternVLA_M1.from_pretrained(str(ckpt))
    vla = vla.to(torch.bfloat16).to(device).eval()  # run_server.sh passes --use_bf16

    class _InProcessClient:
        """Stands in for WebsocketClientPolicy: same payload handling as the server's infer route."""

        def __init__(self, *_, **__):
            pass

        def infer(self, payload: dict) -> dict:
            payload = dict(payload)
            payload["batch_images"] = m1_image_tools.to_pil_preserve(payload["batch_images"])
            with torch.inference_mode():
                return {"status": "ok", "ok": True, "data": vla.predict_action(**payload)}

    iface.WebsocketClientPolicy = _InProcessClient
    m1 = iface.M1Inference(policy_ckpt_path=str(ckpt), unnorm_key="franka", image_size=[224, 224])
    logger.info("[internvla-m1] loaded %s (chunk=%d) in %.1fs", ckpt, m1.action_chunk_size, time.time() - t0)

    class _Config:
        type = "internvla-m1"
        n_action_steps = m1.action_chunk_size
        chunk_size = m1.action_chunk_size

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config
        ckpt_dir = str(ckpt)

        def __init__(self):
            self._step = 0

        def reset(self) -> None:
            self._step = 0
            m1.task_description = None  # forces M1Inference.reset() on the next step

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("InternVLA-M1 policy needs _last_env_obs from the runner")
            images = [
                np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]),
                np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]),
            ]
            t = time.time()
            if self._step % m1.action_chunk_size == 0:
                PolicyFn.infer_calls += 1
            raw = m1.step(images=images, task_description=str(instruction), step=self._step)["raw_action"]
            PolicyFn.infer_seconds += time.time() - t
            self._step += 1
            # open_gripper is in [0, 1] with 1 = open: the OpenVLA convention the runner
            # binarises at 0.5 and inverts, exactly as upstream's _binarize_gripper_open.
            return np.concatenate([
                np.asarray(raw["world_vector"], dtype=np.float64).reshape(3),
                np.asarray(raw["rotation_delta"], dtype=np.float64).reshape(3),
                np.asarray(raw["open_gripper"], dtype=np.float64).reshape(1),
            ])

    return PolicyFn()


def make_memoryvla_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Import the authors' deploy.py so that it builds its MemVLAService for this suite."""
    import os
    import tempfile

    import cv2
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")  # libero_utils resizes through tf.image
    import torch

    root = os.environ.get("MEMORYVLA_ROOT", "/path/to/libero-models/MemoryVLA")
    # evaluation/libero uses flat sibling imports (from robot_utils import ...).
    for path in (str(Path(root) / "evaluation" / "libero"), root):
        if path not in sys.path:
            sys.path.insert(0, path)
    name = MEMORYVLA_SUITE_CKPT[suite]
    ckpt = Path(os.environ.get("MEMORYVLA_CKPT_ROOT", MEMORYVLA_CKPT_ROOT)) / name / "checkpoints" / f"{name}.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)

    # deploy.py moves the fp32 model to CUDA before its optional bf16 cast; 7B in fp32 does
    # not fit a 24 GB A10. Cast before the move by wrapping the loader it imports.
    import vla as memvla_pkg
    if not getattr(memvla_pkg.load_vla, "_bf16_wrapped", False):
        _orig_load = memvla_pkg.load_vla

        def _load_bf16(*args, **kwargs):
            return _orig_load(*args, **kwargs).to(torch.bfloat16)

        _load_bf16._bf16_wrapped = True
        memvla_pkg.load_vla = _load_bf16

    window = 8  # eval_libero.sh: action_chunking_window
    argv, sys.argv = sys.argv, [
        "deploy.py", "--saved_model_path", str(ckpt), "--unnorm_key", f"{suite}_no_noops",
        "--adaptive_ensemble_alpha", "0.1", "--cfg_scale", "1.5", "--use_bf16",
        "--action_chunking", "--action_chunking_window", str(window),
    ]
    t0 = time.time()
    try:
        sys.modules.pop("deploy", None)  # one service per suite
        import deploy as memvla_deploy
    finally:
        sys.argv = argv
    service = memvla_deploy.inferencer
    from libero_utils import get_libero_image  # MemoryVLA/evaluation/libero
    logger.info("[memoryvla] loaded %s (unnorm_key=%s_no_noops, window=%d, bf16) in %.1fs",
                ckpt.name, suite, window, time.time() - t0)

    class _Config:
        type = "memoryvla"
        n_action_steps = window
        chunk_size = window

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config
        ckpt_dir = str(ckpt)

        def __init__(self):
            self._queue: list = []
            self._first = True
            self._tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False).name

        def reset(self) -> None:
            self._queue = []
            self._first = True

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            if self._queue:
                return self._queue.pop(0)
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("MemoryVLA policy needs _last_env_obs from the runner")
            img = get_libero_image(obs, 224)
            # vla_policy.py: cv2.imencode('.jpg', img, quality 95) -> Flask saves the bytes ->
            # MemVLAService.step opens that file. cv2 gets the RGB array unconverted upstream too.
            ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            assert ok
            with open(self._tmp, "wb") as f:
                f.write(encoded.tobytes())
            t = time.time()
            with torch.inference_mode():
                chunk = service.step(self._tmp, task_description=str(instruction),
                                     episode_first_frame="True" if self._first else "False")
            PolicyFn.infer_calls += 1
            PolicyFn.infer_seconds += time.time() - t
            self._first = False
            chunk = np.asarray(chunk, dtype=np.float64).reshape(-1, 7)
            assert len(chunk) == window, chunk.shape
            # Upstream maps gripper 1.0 -> -1 (open) and 0.0 -> +1 (close): the OpenVLA
            # convention the runner's _postprocess_action already applies.
            self._queue = list(chunk)
            return self._queue.pop(0)

    return PolicyFn()


def make_openvla_oft_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Load the per-suite official OpenVLA-OFT checkpoint through the official eval code."""
    import os

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")  # their resize / centre crop use tf.image

    root = os.environ.get("OPENVLA_OFT_ROOT", "/path/to/libero-models/openvla-oft")
    if root not in sys.path:
        sys.path.insert(0, root)
    from experiments.robot.libero.run_libero_eval import (
        GenerateConfig, initialize_model, prepare_observation,
    )
    from experiments.robot.robot_utils import get_action, get_image_resize_size

    ckpt = Path(os.environ.get("OPENVLA_OFT_CKPT_ROOT", OPENVLA_OFT_CKPT_ROOT)) / OPENVLA_OFT_SUITE_DIR[suite]
    if not (ckpt / "config.json").is_file():
        raise FileNotFoundError(ckpt)
    cfg = GenerateConfig(pretrained_checkpoint=str(ckpt), task_suite_name=suite)  # LIBERO.md uses the defaults
    t0 = time.time()
    model, action_head, proprio_projector, noisy_action_projector, processor = initialize_model(cfg)
    resize_size = get_image_resize_size(cfg)
    logger.info("[openvla-oft] loaded %s (unnorm_key=%s, open_loop=%d) in %.1fs",
                ckpt.name, cfg.unnorm_key, cfg.num_open_loop_steps, time.time() - t0)

    class _Config:
        type = "openvla-oft"
        n_action_steps = cfg.num_open_loop_steps
        chunk_size = cfg.num_open_loop_steps

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config
        ckpt_dir = str(ckpt)

        def __init__(self):
            self._queue: list = []

        def reset(self) -> None:
            self._queue = []

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("OpenVLA-OFT policy needs _last_env_obs from the runner")
            if not self._queue:
                observation, _ = prepare_observation(obs, resize_size)
                t = time.time()
                actions = get_action(
                    cfg, model, observation, str(instruction), processor=processor,
                    action_head=action_head, proprio_projector=proprio_projector,
                    noisy_action_projector=noisy_action_projector, use_film=cfg.use_film,
                )
                PolicyFn.infer_calls += 1
                PolicyFn.infer_seconds += time.time() - t
                self._queue = [np.asarray(a, dtype=np.float64) for a in actions][: cfg.num_open_loop_steps]
            # OpenVLA gripper convention (0 close, 1 open): what the runner's
            # _postprocess_action normalises and inverts, as upstream's process_action does.
            return self._queue.pop(0)

    return PolicyFn()


def preflight(policy_key: str, suite: str) -> None:
    """Build the policy once with the hub reachable, then exit.

    The eval jobs run offline (HF_HUB_OFFLINE=1), so a base model or vision
    backbone that upstream pulls at load time is a crash minutes into a GPU
    slot -- InternVLA-M1 and MemoryVLA both did this. Running the same loader on
    a login node populates the cache and fails here instead.
    """
    import functools

    import torch

    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(var, None)
    # Several checkpoints hold CUDA-serialised tensors, which torch.load refuses on a
    # login node. The point here is to fetch what upstream downloads at load time, so
    # map them to CPU rather than skip the components that carry them.
    torch.load = functools.partial(torch.load, map_location="cpu")
    make, per_suite = loader_for(policy_key)
    make(policy_key, suite, device="cpu") if per_suite else make(policy_key, device="cpu")
    logger.info("preflight ok: %s (%s) loads with the hub reachable", policy_key, suite)


def make_ript_vla_policy(policy_key: str, suite: str, device: str = "cuda"):
    """Load RIPT-VLA's LoRA adapter and heads over the official OFT checkpoint."""
    import os

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")

    import torch

    oft_root = os.environ.get("OPENVLA_OFT_ROOT", "/path/to/libero-models/openvla-oft")
    ript_root = os.environ.get("RIPT_VLA_ROOT", "/path/to/libero-models/ript-vla")
    for path in (oft_root, ript_root):
        if path not in sys.path:
            sys.path.insert(0, path)
    from experiments.robot.libero.run_libero_eval import prepare_observation
    from ript.algos.rl_optimizers.openvla_oft_interface import OpenVLA_OFT_Policy
    # get_vla_action_batch lives in the env runner, beside the rollout loop that calls it.
    from ript.env_runner.openvla_oft_libero_runner import get_vla_action_batch

    name = RIPT_VLA_SUITE_NAME[suite]
    ript = Path(os.environ.get("RIPT_VLA_CKPT_ROOT", RIPT_VLA_CKPT_ROOT))
    base = Path(os.environ.get("OPENVLA_OFT_CKPT_ROOT", OPENVLA_OFT_CKPT_ROOT)) / OPENVLA_OFT_SUITE_DIR[suite]
    header = ript / "scale_header" / f"{name}_scale_header.pth"
    adaptor = ript / "ript_adaptors" / f"{name}_lora"
    for path in (base / "config.json", header, adaptor / "adapter_config.json"):
        if not path.exists():
            raise FileNotFoundError(path)

    t0 = time.time()
    # lora_rank / dropout from the adapter's own config, not guessed.
    adapter_cfg = json.loads((adaptor / "adapter_config.json").read_text())
    policy = OpenVLA_OFT_Policy(
        pretrained_checkpoint=str(base), header_checkpoint=str(header), task_suite_name=suite,
        lora_rank=adapter_cfg["r"], lora_dropout=adapter_cfg.get("lora_dropout", 0.0),
        lora_adaptor_ckpt=str(adaptor), device_id=0, seed=7,
    )
    cfg = policy.cfg
    model = policy.model.module if hasattr(policy.model, "module") else policy.model
    action_head = policy.action_head.module if hasattr(policy.action_head, "module") else policy.action_head
    scale_head = policy.scale_head.module if hasattr(policy.scale_head, "module") else policy.scale_head
    proprio = policy.proprio_projector.module if hasattr(policy.proprio_projector, "module") else policy.proprio_projector
    model.eval()
    logger.info("[ript-vla] loaded %s over %s (lora_r=%d, open_loop=%d) in %.1fs",
                name, base.name, adapter_cfg["r"], cfg.num_open_loop_steps, time.time() - t0)

    class _Config:
        type = "ript-vla"
        n_action_steps = cfg.num_open_loop_steps
        chunk_size = cfg.num_open_loop_steps

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        config = _Config
        ckpt_dir = f"{base} + {adaptor}"

        def __init__(self):
            self._queue: list = []

        def reset(self) -> None:
            self._queue = []

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError("RIPT-VLA policy needs _last_env_obs from the runner")
            if not self._queue:
                observation, _ = prepare_observation(obs, 224)
                t = time.time()
                with torch.inference_mode():
                    actions, _, _, _, _ = get_vla_action_batch(
                        cfg, vla=model, obs_batch=[observation], task_label=str(instruction),
                        processor=policy.processor, action_head=action_head,
                        proprio_projector=proprio, noisy_action_projector=None,
                        scale_head=scale_head, use_film=cfg.use_film,
                        # train_ript_openvla_oft.py builds its eval runner with these.
                        use_laplace_sampling=False, scale_factor=1.0,
                    )
                PolicyFn.infer_calls += 1
                PolicyFn.infer_seconds += time.time() - t
                self._queue = [np.asarray(a, dtype=np.float64) for a in actions[0]][: cfg.num_open_loop_steps]
            # OpenVLA gripper convention, as upstream's process_action(action, "openvla") expects.
            return self._queue.pop(0)

    return PolicyFn()


def loader_for(policy_key: str):
    """(loader, per_suite) for a POLICY_SPECS key; per_suite loaders also take the suite."""
    loaders = {
        "smolvla_libero": (make_lerobot_policy, False),
        "xvla_libero": (make_lerobot_policy, False),
        "molmoact2_libero": (make_molmoact2_policy, False),
        "simvla_libero": (make_simvla_policy, False),
        "vlanext_libero": (make_vlanext_policy, True),
        "vla_adapter_libero": (make_vla_adapter_policy, True),
        "univla_libero": (make_univla_policy, True),
        "internvla_m1_libero": (make_internvla_m1_policy, True),
        "memoryvla_libero": (make_memoryvla_policy, True),
        "openvla_oft_libero": (make_openvla_oft_policy, True),
        "ript_vla_libero": (make_ript_vla_policy, True),
    }
    return loaders[policy_key]


def _ckpt_revision(repo_id: str) -> str:
    """Commit hash of the locally staged snapshot the job actually loads."""
    try:
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(repo_id, local_files_only=True)).name
    except Exception:
        return "unknown"


def parse_args():
    p = argparse.ArgumentParser(description="HF / lerobot policy x LIBERO evaluation with safety logging")
    p.add_argument("--policy", required=True, choices=sorted(POLICY_SPECS))
    p.add_argument("--benchmark", type=str, default="libero_spatial",
                   help="Comma-separated suite names")
    p.add_argument("--task_ids", type=int, nargs="+", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=PROJECT_MAX_STEPS)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--tag", type=str, default="pretrained")
    p.add_argument("--timestamp", type=str, default=None)
    p.add_argument("--no_render_guard", action="store_true",
                   help="Never for a run whose numbers go in the paper")
    p.add_argument("--preflight", action="store_true",
                   help="Load the policy with the hub reachable to populate the cache, then exit")
    return p.parse_args()


def run_single_suite(policy_fn, benchmark: str, args, sampler: GpuMemorySampler):
    from safevla.eval.libero_runner import LiberoEvalRunner

    spec = POLICY_SPECS[args.policy]
    save_dir = str(eval_run_dir(benchmark, args.model, args.tag, args.timestamp))
    logger.info("suite=%s episodes=%d max_steps=%d save_dir=%s",
                benchmark, args.episodes, args.max_steps, save_dir)
    runner = LiberoEvalRunner(
        benchmark_name=benchmark,
        task_ids=args.task_ids,
        camera_height=256,
        camera_width=256,
        camera_name="agentview_image",
        max_steps=args.max_steps,
    )
    t_start = time.time()
    results = runner.evaluate(
        policy_fn,
        num_episodes=args.episodes,
        save_dir=save_dir,
        save_videos=False,
        save_trajectories=True,
        verbose=True,
    )
    wall_s = time.time() - t_start
    n_ep = max(int(results.get("total_episodes", 0)), 1)

    import torch
    import transformers
    try:
        import lerobot
        lerobot_version = lerobot.__version__
    except ImportError:
        lerobot_version = None
    cfg = policy_fn.config
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    meta = {
        "benchmark": benchmark,
        "model": args.model,
        "tag": args.tag,
        "timestamp": args.timestamp,
        "git_commit": args.git_commit,
        "ckpt_id": spec["repo_id"],
        "ckpt_revision": _ckpt_revision(spec["repo_id"]),
        "ckpt_dir": getattr(policy_fn, "ckpt_dir", None),
        "gpu": args.gpu_name,
        "launch_cmd": args.launch_cmd,
        "lerobot_version": lerobot_version,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "dtype": MOLMOACT2_DTYPE if args.policy.startswith("molmoact2") else None,
        "policy_type": cfg.type,
        "control_mode": spec["control_mode"],
        "n_action_steps": getattr(cfg, "n_action_steps", None),
        "chunk_size": getattr(cfg, "chunk_size", None),
        "episodes_per_task": args.episodes,
        "task_ids": args.task_ids,
        "max_steps": args.max_steps,
        "device": args.device,
        "parallel": 1,
        "wall_seconds": round(wall_s, 1),
        "seconds_per_episode": round(wall_s / n_ep, 2),
        "inference_calls": policy_fn.infer_calls,
        "inference_seconds": round(policy_fn.infer_seconds, 1),
        "gpu_memory": sampler.report(),
        "render_guard": guard_report(),
        "overall_success_rate": results.get("overall_success_rate"),
        "total_episodes": results.get("total_episodes"),
        "total_successes": results.get("total_successes"),
        "created_at": datetime.now().isoformat(),
    }
    (save_path / "meta.json").write_text(json.dumps(meta, indent=2))
    legacy = {
        "model": args.model,
        "model_id": spec["repo_id"],
        "checkpoint_uri": spec["repo_id"],
        "benchmark": benchmark,
        "episodes_per_task": args.episodes,
        "max_steps": args.max_steps,
        "device": args.device,
        "timestamp": datetime.now().isoformat(),
    }
    (save_path / "run_meta.json").write_text(json.dumps(legacy, indent=2))
    return save_dir, results


def main():
    args = parse_args()
    args.model = POLICY_SPECS[args.policy]["model"]
    args.timestamp = args.timestamp or make_timestamp()
    args.git_commit = _git_commit()
    args.gpu_name = _gpu_name()
    args.launch_cmd = " ".join(sys.argv)

    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_lerobot_eval_{args.model}_{args.tag}_{args.timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [pid %(process)d] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    logger.info("start model=%s policy=%s tag=%s ts=%s PARALLEL=1 gpu=%s commit=%s log=%s",
                args.model, args.policy, args.tag, args.timestamp, args.gpu_name,
                args.git_commit, log_path)

    if args.preflight:
        preflight(args.policy, [x.strip() for x in args.benchmark.split(",")][0])
        return

    if not args.no_render_guard:
        install_render_guard(fix=True, detect=True, raise_on_dead=True)
    else:
        logger.warning("render guard DISABLED by --no_render_guard")

    sampler = GpuMemorySampler()
    sampler.start()
    make, per_suite = loader_for(args.policy)
    if not per_suite:
        policy_fn = make(args.policy, device=args.device)
    try:
        for suite in [s.strip() for s in args.benchmark.split(",")]:
            t0 = time.time()
            if per_suite:
                policy_fn = make(args.policy, suite, device=args.device)
            save_dir, results = run_single_suite(policy_fn, suite, args, sampler)
            logger.info("%s %s done in %.1fmin SR=%.1f%% peak_gpu=%d MiB -> %s",
                        args.model, suite, (time.time() - t0) / 60,
                        results.get("overall_success_rate", 0.0) * 100, sampler.peak_mib, save_dir)
    finally:
        sampler.stop()
        rg = guard_report()
        logger.info("render guard final: frames_checked=%s dead_frames=%s stale_frees=%s",
                    rg.get("frames_checked"), rg.get("dead_frames"), rg.get("stale_frees"))


if __name__ == "__main__":
    main()
