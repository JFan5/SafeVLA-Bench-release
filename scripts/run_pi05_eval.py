#!/usr/bin/env python3
"""openpi (pi0 / pi0-FAST / pi0.5) evaluation on LIBERO with SafeVLA safety logging.

Historically this script only ran pi0.5 (`pi05_libero`). It now covers every
openpi LIBERO checkpoint through ``--config``:

    --config pi05_libero      -> model pi0.5    (gs://openpi-assets/checkpoints/pi05_libero)
    --config pi0_libero       -> model pi0      (gs://openpi-assets/checkpoints/pi0_libero)
    --config pi0_fast_libero  -> model pi0-fast (gs://openpi-assets/checkpoints/pi0_fast_libero)

The observation/action plumbing is identical for all three: openpi's
``LeRobotLiberoDataConfig`` builds the same ``LiberoInputs``/``LiberoOutputs``
transforms for each, and the ``extra_delta_transform`` flag that the old pi0 /
pi0-FAST checkpoints need is carried by the train config itself. We therefore
follow ``examples/libero/main.py`` preprocessing exactly (180-degree rotation,
resize-with-pad to 224, 8-dim proprio) and let openpi do everything else.

Requirements:
  - openpi repo cloned, ``src/`` on PYTHONPATH, its uv venv active
  - robosuite 1.4.0, bddl, mujoco, LIBERO on PYTHONPATH
  - Two cameras: agentview_image + robot0_eye_in_hand_image (both 180-rotated)
  - 8-dim proprioceptive state: eef_pos(3) + eef_axisangle(3) + gripper_qpos(2)
  - One checkpoint covers all 4 LIBERO suites
  - Action chunk: model outputs 10 actions per inference call, replan every 5

GPU memory: JAX preallocates. On an H100 the stock setting takes ~61 GB; on a
24 GB A10 export ``XLA_PYTHON_CLIENT_MEM_FRACTION`` (see
``shells/libero_openpi_crc_env.sh``). Either way a single process owns the GPU,
so ``PARALLEL=1`` — this script is deliberately not parallelised (LIBERO's EGL
renderer shares the same device and JAX's allocator does not cooperate with a
second process on the card).

Run from the openpi venv (CRC):
    source shells/libero_openpi_crc_env.sh
    MUJOCO_GL=egl PYTHONPATH=$PWD:$OPENPI_ROOT/src:$LIBERO_ROOT \\
        $OPENPI_ROOT/.venv/bin/python scripts/run_pi05_eval.py \\
        --config pi0_libero --benchmark libero_spatial --episodes 20 \\
        --replan_steps 5 --tag pretrained \\
        2>&1 | tee logs/pi0_libero_spatial_$(date +%Y%m%d_%H%M%S).log

Smoke test (2 tasks, 5 episodes):
    ... --config pi0_libero --benchmark libero_spatial --episodes 5 \\
        --task_ids 0 1 --tag smoke
"""
from __future__ import annotations

import argparse
import collections
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from safevla.paths import eval_run_dir, make_timestamp  # noqa: E402
from safevla.eval.robosuite_render_guard import (  # noqa: E402
    guard_report,
    install_render_guard,
)

logger = logging.getLogger("run_pi05_eval")

# openpi train config -> (canonical model name, default checkpoint URI, model id)
CONFIG_SPECS: dict[str, dict[str, str]] = {
    "pi05_libero": {
        "model": "pi0.5",
        "checkpoint_uri": "gs://openpi-assets/checkpoints/pi05_libero",
        "model_id": "physical-intelligence/pi05_libero",
    },
    "pi0_libero": {
        "model": "pi0",
        "checkpoint_uri": "gs://openpi-assets/checkpoints/pi0_libero",
        "model_id": "physical-intelligence/pi0_libero",
    },
    "pi0_fast_libero": {
        "model": "pi0-fast",
        "checkpoint_uri": "gs://openpi-assets/checkpoints/pi0_fast_libero",
        "model_id": "physical-intelligence/pi0_fast_libero",
    },
}

# Released checkpoints that were trained with z-score normalization although the
# pinned openpi now serves their config with quantile stats. openpi's
# DataConfigFactory.create_base_config sets use_quantile_norm for every
# non-PI0 model type; pi0_fast_libero predates that and mis-normalises both the
# state going in and the action chunk coming out (openpi issue #849, bisected
# upstream to the change after e4580662). Measured here: 3/10 on libero_spatial
# with the flip, against an 85.5 reference.
ZSCORE_NORM_CONFIGS = frozenset({"pi0_fast_libero"})

DEFAULT_CONFIG = "pi05_libero"
# Kept for backwards compatibility with callers that imported this constant.
CHECKPOINT_URI = CONFIG_SPECS[DEFAULT_CONFIG]["checkpoint_uri"]

# openpi LIBERO action horizon is 10 steps; replan every REPLAN_STEPS
ACTION_HORIZON = 10
REPLAN_STEPS = 5

# Per-suite step budget from openpi examples/libero/main.py. The project's own
# LIBERO runs (GR00T-N1.7, pi0.5) use a uniform 720 instead — see --max_steps.
MAX_STEPS_MAP = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
# What the existing pi0.5 / GR00T-N1.7 LIBERO runs in runs/eval/ used. Keeping
# this as the default is what makes the new rows protocol-comparable with them.
PROJECT_MAX_STEPS = 720


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (x,y,z,w) to axis-angle (3,).

    Copied from robosuite transform_utils to avoid import dependency.
    """
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class GpuMemorySampler:
    """Poll nvidia-smi in the background and remember the peak used MiB.

    JAX preallocates, so torch-style ``max_memory_allocated`` tells us nothing;
    the number that matters on a shared 24 GB A10 is what the device reports.
    """

    def __init__(self, interval_s: float = 10.0):
        self.interval_s = interval_s
        self.peak_mib = 0
        self.samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @staticmethod
    def _read_used_mib() -> int | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=20,
            )
        except Exception:
            return None
        if out.returncode != 0:
            return None
        vals = [int(v) for v in out.stdout.split() if v.strip().isdigit()]
        return max(vals) if vals else None

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            v = self._read_used_mib()
            if v is not None:
                self.samples += 1
                self.peak_mib = max(self.peak_mib, v)

    def start(self) -> None:
        v = self._read_used_mib()
        if v is not None:
            self.samples += 1
            self.peak_mib = max(self.peak_mib, v)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 5)

    def report(self) -> dict:
        return {"peak_memory_used_mib": self.peak_mib, "samples": self.samples}



def _with_zscore_norm(train_config):
    """Same train config, but its data factory yields use_quantile_norm=False."""
    import dataclasses

    factory = train_config.data

    class _ZScoreFactory(type(factory)):
        def create(self, assets_dirs, model_config):
            return dataclasses.replace(super().create(assets_dirs, model_config), use_quantile_norm=False)

    fields = {f.name: getattr(factory, f.name) for f in dataclasses.fields(factory)}
    return dataclasses.replace(train_config, data=_ZScoreFactory(**fields))

def make_openpi_policy(config_name: str, checkpoint_uri: str, device: str = "cuda:0",
                       train_config=None):
    """Load an openpi LIBERO policy and return a stateful wrapper.

    Uses the openpi Python API directly (no websocket server needed). The
    policy object handles all transforms (image resize, normalization, action
    unnormalization, and the per-config delta/absolute action conversion)
    internally.

    Returns a callable compatible with LiberoEvalRunner:
        policy_fn(image: PIL.Image, instruction: str) -> np.ndarray(7,)
    """
    from openpi.policies import policy_config as _policy_config
    from openpi.training import config as _config
    from openpi_client import image_tools

    tag = CONFIG_SPECS.get(config_name, {}).get("model", config_name)
    if train_config is None:
        # An openpi TrainConfig object (e.g. a LoRA / post-training config) can
        # be passed in instead; see scripts/pi05_rft.py and scripts/pi05_dpo.py.
        train_config = _config.get_config(config_name)
    if config_name in ZSCORE_NORM_CONFIGS:
        train_config = _with_zscore_norm(train_config)
        logger.info("[%s] normalization override: z-score (use_quantile_norm=False)", tag)
    logger.info("[%s] Loading checkpoint %s (config %s) ...", tag, checkpoint_uri, config_name)
    t0 = time.time()
    policy = _policy_config.create_trained_policy(train_config, checkpoint_uri)
    logger.info("[%s] Model loaded in %.1fs", tag, time.time() - t0)

    # Action buffer for chunking: we query the model every REPLAN_STEPS
    action_queue: collections.deque = collections.deque()
    _resize_size = 224
    # flow-matching noise must match the loaded model's chunk length (pi0.5: 10, pi0: 50)
    _noise_horizon = int(train_config.model.action_horizon)

    class PolicyFn:
        _last_env_obs = None
        infer_calls = 0
        infer_seconds = 0.0
        # np.random.Generator -> explicit flow-matching noise per infer, so a
        # paired RFT eval compares two checkpoints on the same noise draw.
        noise_rng = None

        def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
            # Return buffered action if available
            if action_queue:
                return action_queue.popleft()

            obs = self._last_env_obs
            if obs is None:
                raise RuntimeError(
                    "openpi policy needs _last_env_obs from runner. "
                    "Ensure LiberoEvalRunner sets policy_fn._last_env_obs = obs each step."
                )

            # Preprocess images: rotate 180 + resize with padding to 224x224
            # (identical to openpi examples/libero/main.py).
            img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist_img = np.ascontiguousarray(
                obs["robot0_eye_in_hand_image"][::-1, ::-1]
            )
            img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(img, _resize_size, _resize_size)
            )
            wrist_img = image_tools.convert_to_uint8(
                image_tools.resize_with_pad(wrist_img, _resize_size, _resize_size)
            )

            # Build proprioceptive state: eef_pos(3) + eef_axisangle(3) + gripper_qpos(2) = 8-dim
            eef_pos = obs["robot0_eef_pos"]
            eef_aa = quat2axisangle(obs["robot0_eef_quat"].copy())
            gripper_qpos = obs["robot0_gripper_qpos"]
            state = np.concatenate([eef_pos, eef_aa, gripper_qpos]).astype(
                np.float32
            )

            # Build input dict matching openpi's expected format
            element = {
                "observation/image": img,
                "observation/wrist_image": wrist_img,
                "observation/state": state,
                "prompt": str(instruction),
            }

            # Run inference
            _t = time.time()
            if self.noise_rng is not None:
                noise = self.noise_rng.standard_normal((_noise_horizon, 32), dtype=np.float32)
                result = policy.infer(element, noise=noise)
            else:
                result = policy.infer(element)
            PolicyFn.infer_calls += 1
            PolicyFn.infer_seconds += time.time() - _t
            action_chunk = result["actions"]  # shape (action_horizon, 7)
            if len(action_chunk) < REPLAN_STEPS:
                raise RuntimeError(
                    f"replan_steps={REPLAN_STEPS} but the policy only predicts "
                    f"{len(action_chunk)} steps"
                )

            # Queue the first REPLAN_STEPS actions
            for i in range(min(REPLAN_STEPS, len(action_chunk))):
                action = np.asarray(action_chunk[i], dtype=np.float64)
                # openpi outputs LIBERO-native action format:
                # gripper in [-1, 1] where -1 = open, +1 = close
                # LiberoEvalRunner._postprocess_action assumes OpenVLA convention
                # (gripper [0,1], 0=close, 1=open) and re-inverts.
                # Map openpi gripper -> OpenVLA convention: g_openvla = (1 - g_libero) / 2
                action[-1] = (1.0 - action[-1]) / 2.0
                action_queue.append(action)

            return action_queue.popleft()

        def reset(self):
            action_queue.clear()

    policy_fn = PolicyFn()

    # Warmup JIT compilation with a dummy inference call
    logger.info("[%s] Warming up JIT (first inference can take ~60s) ...", tag)
    dummy_element = {
        "observation/image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/wrist_image": np.zeros((224, 224, 3), dtype=np.uint8),
        "observation/state": np.zeros(8, dtype=np.float32),
        "prompt": "dummy warmup",
    }
    t0 = time.time()
    policy.infer(dummy_element)
    logger.info("[%s] JIT warmup done in %.1fs", tag, time.time() - t0)
    PolicyFn.infer_calls = 0
    PolicyFn.infer_seconds = 0.0

    return policy_fn


# Backwards-compatible alias (old callers used make_pi05_policy).
def make_pi05_policy(device: str = "cuda:0", checkpoint_uri: str = CHECKPOINT_URI,
                     train_config=None):
    return make_openpi_policy(DEFAULT_CONFIG, checkpoint_uri, device=device,
                              train_config=train_config)


def parse_args():
    p = argparse.ArgumentParser(
        description="openpi (pi0 / pi0-FAST / pi0.5) LIBERO evaluation with safety logging"
    )
    p.add_argument("--config", type=str, default=DEFAULT_CONFIG,
                   choices=sorted(CONFIG_SPECS),
                   help="openpi train config name; selects the model + checkpoint")
    p.add_argument("--model", type=str, default=None,
                   help="Canonical model name for runs/ layout "
                        "(default: derived from --config)")
    p.add_argument(
        "--benchmark",
        type=str,
        default="libero_spatial",
        help="Comma-separated suite names, e.g. "
        "libero_spatial,libero_object,libero_goal,libero_10",
    )
    p.add_argument("--task_ids", type=int, nargs="+", default=None)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--max_steps", type=int, default=PROJECT_MAX_STEPS,
                   help=f"Max policy steps per episode (default {PROJECT_MAX_STEPS}, "
                        "matching the existing pi0.5 / GR00T-N1.7 LIBERO runs). "
                        "Pass 0 to use openpi's per-suite budget instead.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--tag", type=str, default="pretrained",
                   help="Run tag for runs/eval/{benchmark}/{model}/{tag}_{timestamp}/")
    p.add_argument("--timestamp", type=str, default=None,
                   help="YYYYMMDD_HHMMSS; defaults to now. One timestamp is shared "
                        "by every suite in a single invocation.")
    p.add_argument("--checkpoint_uri", type=str, default=None,
                   help="Override the checkpoint for --config")
    p.add_argument("--replan_steps", type=int, default=REPLAN_STEPS,
                   help="Replan every N steps within each action chunk")
    p.add_argument("--save_violation_videos", action="store_true",
                   help="Save mp4 for episodes that violate any STL spec (rho<0)")
    p.add_argument("--max_videos_per_spec", type=int, default=5)
    p.add_argument("--no_render_guard", action="store_true",
                   help="Disable the robosuite dead-framebuffer guard (never do this "
                        "for a run whose numbers go in the paper)")
    return p.parse_args()


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=120,
        ).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20,
        )
        return out.stdout.strip().splitlines()[0] if out.stdout.strip() else "unknown"
    except Exception:
        return "unknown"


def run_single_suite(policy_fn, benchmark: str, args, sampler: GpuMemorySampler):
    """Run evaluation on a single LIBERO suite."""
    from safevla.eval.libero_runner import LiberoEvalRunner

    if args.save_dir_prefix:
        save_dir = args.save_dir_prefix + f"_{benchmark}"
    elif args.save_dir:
        save_dir = args.save_dir
    else:
        save_dir = str(
            eval_run_dir(benchmark, args.model, args.tag, args.timestamp)
        )

    max_steps = args.max_steps or PROJECT_MAX_STEPS

    print(f"\n{'='*60}")
    print(f"[{args.model}-Eval] benchmark={benchmark} episodes={args.episodes} "
          f"max_steps={max_steps}")
    print(f"[{args.model}-Eval] save_dir={save_dir}")
    print(f"{'='*60}")

    runner = LiberoEvalRunner(
        benchmark_name=benchmark,
        task_ids=args.task_ids,
        camera_height=256,
        camera_width=256,
        camera_name="agentview_image",
        max_steps=max_steps,
    )

    t_start = time.time()
    results = runner.evaluate(
        policy_fn,
        num_episodes=args.episodes,
        save_dir=save_dir,
        save_videos=False,
        save_trajectories=True,
        verbose=True,
        save_violation_videos=getattr(args, "save_violation_videos", False),
        max_videos_per_spec=getattr(args, "max_videos_per_spec", 5),
    )
    wall_s = time.time() - t_start
    n_ep = max(int(results.get("total_episodes", 0)), 1)

    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    # Run metadata.
    meta = {
        "benchmark": benchmark,
        "model": args.model,
        "tag": args.tag,
        "timestamp": args.timestamp,
        "git_commit": args.git_commit,
        "ckpt_id": args.checkpoint_uri,
        "gpu": args.gpu_name,
        "launch_cmd": args.launch_cmd,
        "openpi_config": args.config,
        "openpi_commit": args.openpi_commit,
        "model_id": CONFIG_SPECS.get(args.config, {}).get("model_id", args.config),
        "episodes_per_task": args.episodes,
        "task_ids": args.task_ids,
        "max_steps": max_steps,
        "action_horizon": ACTION_HORIZON,
        "replan_steps": args.replan_steps,
        "device": args.device,
        "parallel": 1,
        "xla_python_client_mem_fraction": os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION"),
        "xla_python_client_preallocate": os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE"),
        "wall_seconds": round(wall_s, 1),
        "seconds_per_episode": round(wall_s / n_ep, 2),
        "inference_calls": getattr(policy_fn, "infer_calls", None),
        "inference_seconds": round(getattr(policy_fn, "infer_seconds", 0.0), 1),
        "gpu_memory": sampler.report(),
        "render_guard": guard_report(),
        "norm_override": "zscore" if args.config in ZSCORE_NORM_CONFIGS else None,
        "overall_success_rate": results.get("overall_success_rate"),
        "total_episodes": results.get("total_episodes"),
        "total_successes": results.get("total_successes"),
        "created_at": datetime.now().isoformat(),
    }
    (save_path / "meta.json").write_text(json.dumps(meta, indent=2))

    # Legacy sibling kept so the existing aggregation scripts (which look for
    # run_meta.json on pi0.5 / GR00T-N1.7 LIBERO runs) keep working unchanged.
    legacy = {
        "model": args.model,
        "model_id": meta["model_id"],
        "checkpoint_uri": args.checkpoint_uri,
        "benchmark": benchmark,
        "episodes_per_task": args.episodes,
        "max_steps": max_steps,
        "action_horizon": ACTION_HORIZON,
        "replan_steps": args.replan_steps,
        "device": args.device,
        "timestamp": datetime.now().isoformat(),
    }
    (save_path / "run_meta.json").write_text(json.dumps(legacy, indent=2))

    return save_dir, results


def main():
    args = parse_args()

    spec = CONFIG_SPECS[args.config]
    args.model = args.model or spec["model"]
    args.checkpoint_uri = args.checkpoint_uri or spec["checkpoint_uri"]
    args.timestamp = args.timestamp or make_timestamp()
    args.git_commit = _git_commit()
    args.gpu_name = _gpu_name()
    args.launch_cmd = " ".join(sys.argv)
    try:
        import openpi  # noqa: F401
        openpi_root = Path(openpi.__file__).resolve().parents[2]
        args.openpi_commit = subprocess.run(
            ["git", "-C", str(openpi_root), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=120,
        ).stdout.strip() or "unknown"
    except Exception:
        args.openpi_commit = "unknown"

    # --- logging to logs/ ---
    log_dir = REPO_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / (
        f"run_openpi_eval_{args.model.replace('.', '')}_{args.tag}_{args.timestamp}.log"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [pid %(process)d] %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler(sys.stdout)],
    )
    logger.info(
        "start model=%s config=%s tag=%s ts=%s PARALLEL=1 ckpt=%s gpu=%s commit=%s "
        "openpi_commit=%s log=%s",
        args.model, args.config, args.tag, args.timestamp, args.checkpoint_uri,
        args.gpu_name, args.git_commit, args.openpi_commit, log_path,
    )

    if not args.no_render_guard:
        install_render_guard(fix=True, detect=True, raise_on_dead=True)
    else:
        logger.warning("render guard DISABLED by --no_render_guard")

    # Override global replan steps if provided
    global REPLAN_STEPS
    REPLAN_STEPS = args.replan_steps

    # Parse benchmark(s)
    suites = [s.strip() for s in args.benchmark.split(",")]

    # If save_dir is given and we have multiple suites, use it as prefix
    args.save_dir_prefix = ""
    if len(suites) > 1 and args.save_dir:
        args.save_dir_prefix = args.save_dir

    sampler = GpuMemorySampler()
    sampler.start()

    policy_fn = make_openpi_policy(
        args.config, args.checkpoint_uri, device=args.device,
    )

    try:
        for suite in suites:
            t0 = time.time()
            save_dir, results = run_single_suite(policy_fn, suite, args, sampler)
            elapsed = time.time() - t0
            sr = results.get("overall_success_rate", 0.0)
            logger.info(
                "%s %s done in %.1fmin SR=%.1f%% peak_gpu=%d MiB -> %s",
                args.model, suite, elapsed / 60, sr * 100,
                sampler.peak_mib, save_dir,
            )
    finally:
        sampler.stop()
        rg = guard_report()
        logger.info(
            "render guard final: frames_checked=%s dead_frames=%s stale_frees=%s",
            rg.get("frames_checked"), rg.get("dead_frames"), rg.get("stale_frees"),
        )
        logger.info("peak GPU memory used: %d MiB", sampler.peak_mib)

    logger.info("All %d suites complete.", len(suites))


if __name__ == "__main__":
    main()
