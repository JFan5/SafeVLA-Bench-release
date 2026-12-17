#!/usr/bin/env python3
"""GR00T-N1.6 evaluation on LIBERO with SafeVLA safety logging (CRC / SGE).

Sibling of ``scripts/run_groot_n17_eval.py``, with four substantive changes:

1.  **Checkpoint root is a parameter**, not a hardcoded path. NVIDIA never
    published a GR00T-N1.6 LIBERO checkpoint (see
    ``shells/download_libero_gr00t_n16_ckpts.sh`` for the evidence and the
    third-party reproduction we use instead), so the ckpt identity has to be
    recorded per run rather than assumed.
2.  **The robosuite render guard is installed before any env is built.**
    robosuite 1.4.0 ``MjRenderContext.__del__`` frees GL objects without making
    its own context current (binding_utils.py:196-199) and ``read_pixels``
    hands back an uninitialised ``np.empty`` buffer (binding_utils.py:166-171),
    so a stale render context reaped mid-episode silently feeds the policy
    garbage frames. This runner creates one env per task and reuses it across
    episodes, which is exactly the shape that triggers it. See
    ``safevla/eval/robosuite_render_guard.py``.
3.  **meta.json carries the full run-metadata field set** (benchmark,
    model, tag, timestamp, git_commit, ckpt_id, gpu, launch_cmd) alongside
    run_meta.json, which the n1.7 run also has.
4.  **The STL pipeline runs inline** at the end, so a finished job leaves
    stl_robustness.json and safety_analysis.json next to the trajectories
    instead of needing a second manual pass.

Single process by design on a 24 GB A10: one GR00T-N1.6 3B policy in bfloat16
plus a MuJoCo offscreen context does not leave room for a second. Throughput
comes from one single-GPU SGE job per suite, not from forking inside a job.

Usage (the paper runs were SGE jobs that sourced shells/libero_crc_env.sh first):

    PARALLEL=1 /path/to/libero-models/gr00t-n16-libero-env/bin/python \\
        scripts/run_groot_n16_libero_eval.py \\
        --benchmark libero_spatial --episodes 20 --max_steps 720 \\
        --tag pretrained 2>&1 | tee logs/...
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from safevla.paths import canonicalize_model, eval_run_dir, make_timestamp  # noqa: E402

MODEL = "gr00t-n1.6"
EMBODIMENT_TAG = "LIBERO_PANDA"
DEFAULT_CKPT_ROOT = Path(
    os.environ.get(
        "GR00T_N16_LIBERO_CKPT_ROOT",
        "/path/to/checkpoints/GR00T-N1.6-LIBERO",
    )
)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

# Official Isaac-GR00T numbers, examples/LIBERO/README.md @ n1.6.1-release.
# Stated as counts; the README's own percentages disagree with its fractions
# (it prints 97.65% for 195/200), so the counts are what we compare against.
OFFICIAL_SR = {
    "libero_spatial": 195 / 200,
    "libero_object": 197 / 200,
    "libero_goal": 195 / 200,
    "libero_10": 189 / 200,
}

# State / video / action modality keys for the libero_panda embodiment, as laid
# out by upstream gr00t/eval/sim/LIBERO/libero_env.py:_process_observation.
# Asserted against the checkpoint's own modality config at load time.
STATE_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
VIDEO_KEYS = ("image", "wrist_image")
ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")

logger = logging.getLogger("gr00t_n16_libero")


# --------------------------------------------------------------------------- #
# observation / action plumbing (mirrors upstream libero_env.py)
# --------------------------------------------------------------------------- #
def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Quaternion (x,y,z,w) -> axis-angle (3,). Copied from robosuite."""
    quat = np.asarray(quat, dtype=np.float64).copy()
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def obs_to_groot_input(obs: dict, instruction: str) -> dict:
    """LIBERO obs dict -> the nested (B=1, T=1, ...) dict Gr00tPolicy wants.

    The 180-degree image rotation is upstream's, not ours: GR00T's own LIBERO
    adapter does ``obs["agentview_image"][::-1, ::-1]`` for both cameras
    (gr00t/eval/sim/LIBERO/libero_env.py:_process_observation).
    """
    xyz = obs["robot0_eef_pos"]
    rpy = quat2axisangle(obs["robot0_eef_quat"])
    gripper = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)

    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])

    def _s(v: float) -> np.ndarray:
        return np.array([[[v]]], dtype=np.float32)  # (1,1,1)

    return {
        "video": {
            "image": img[np.newaxis, np.newaxis],
            "wrist_image": wrist[np.newaxis, np.newaxis],
        },
        "state": {
            "x": _s(xyz[0]), "y": _s(xyz[1]), "z": _s(xyz[2]),
            "roll": _s(rpy[0]), "pitch": _s(rpy[1]), "yaw": _s(rpy[2]),
            "gripper": gripper[np.newaxis, np.newaxis],  # (1,1,2)
        },
        "language": {
            "annotation.human.action.task_description": [[instruction]],
        },
    }


def extract_action_chunk(action_dict: dict, n_steps: int) -> list[np.ndarray]:
    """Pull the first n_steps 7-dim actions out of GR00T's (B=1, T, D) output.

    Gripper is emitted in [0, 1]; LiberoEvalRunner._postprocess_action does the
    [0,1] -> [-1,1] rescale, sign-binarisation and inversion, which is exactly
    upstream's normalize_gripper_action(binarize=True) + invert_gripper_action.
    Do NOT apply it here as well.
    """
    horizon = int(action_dict[ACTION_KEYS[0]].shape[1])
    n = min(n_steps, horizon)
    out = []
    for t in range(n):
        parts = []
        for k in ACTION_KEYS:
            val = action_dict[k]
            if hasattr(val, "numpy"):
                val = val.numpy()
            parts.append(np.atleast_1d(np.asarray(val)[0, t]).ravel())
        out.append(np.concatenate(parts).astype(np.float64))
    return out


class Gr00tN16LiberoPolicy:
    """Adapter: Gr00tPolicy action chunks -> one 7-dim action per runner step.

    ``_last_env_obs`` is the hook LiberoEvalRunner uses to hand a policy the
    full observation dict (it only does so when the attribute already exists).
    GR00T needs proprioception and the wrist camera, so it must be present.
    """

    def __init__(self, model_path: Path, device: str, n_action_steps: int):
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        logger.info("loading GR00T-N1.6 from %s on %s", model_path, device)
        self.policy = Gr00tPolicy(
            embodiment_tag=EmbodimentTag[EMBODIMENT_TAG],
            model_path=str(model_path),
            device=device,
        )
        cfg = self.policy.modality_configs
        got_state = tuple(cfg["state"].modality_keys)
        got_video = tuple(cfg["video"].modality_keys)
        if got_state != STATE_KEYS or got_video != VIDEO_KEYS:
            raise RuntimeError(
                "checkpoint modality keys do not match the libero_panda layout "
                f"this adapter builds: state={got_state} (want {STATE_KEYS}), "
                f"video={got_video} (want {VIDEO_KEYS})"
            )
        self.n_action_steps = n_action_steps
        self._buffer: list[np.ndarray] = []
        self._last_env_obs: dict | None = None
        self.n_inferences = 0

    def __call__(self, image: Image.Image, instruction: str) -> np.ndarray:
        del image  # the runner's single RGB view is not enough for GR00T
        if self._buffer:
            return self._buffer.pop(0)
        obs = self._last_env_obs
        if obs is None:
            raise RuntimeError(
                "GR00T policy never received _last_env_obs from the runner"
            )
        action_dict, _info = self.policy.get_action(
            obs_to_groot_input(obs, instruction)
        )
        self.n_inferences += 1
        chunk = extract_action_chunk(action_dict, self.n_action_steps)
        if not chunk:
            raise RuntimeError("GR00T returned an empty action chunk")
        first = chunk.pop(0)
        self._buffer.extend(chunk)
        return first

    def reset(self) -> None:
        self._buffer.clear()


# --------------------------------------------------------------------------- #
# run bookkeeping
# --------------------------------------------------------------------------- #
def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _gpu_info() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,uuid",
             "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().replace("\n", "; ")
    except Exception:  # noqa: BLE001
        return "unknown"


def _peak_gpu_mem_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / 1e9
    except Exception:  # noqa: BLE001
        pass
    return None


def _setup_logging(benchmark: str, tag: str, timestamp: str) -> Path:
    logs_dir = REPO_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"gr00t_n16_libero_{benchmark}_{tag}_{timestamp}.log"
    handler = logging.FileHandler(log_path)
    fmt = logging.Formatter(
        "%(asctime)s pid=%(process)d %(levelname)s %(name)s: %(message)s"
    )
    handler.setFormatter(fmt)
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    root.addHandler(stream)
    logger.info(
        "start pid=%d PARALLEL=%s model=%s benchmark=%s tag=%s timestamp=%s "
        "host=%s job=%s",
        os.getpid(), os.environ.get("PARALLEL", "unset"), MODEL, benchmark, tag,
        timestamp, os.uname().nodename, os.environ.get("JOB_ID", "none"),
    )
    return log_path


def _run_stl_pipeline(run_dir: Path, benchmark_id: str) -> dict[str, str]:
    """compute_stl_robustness.py then backfill_safety_analysis_from_stl.py.

    Run in-process so a finished job needs no manual follow-up. Failures are
    reported but do not destroy the (expensive) trajectories already on disk.
    """
    status: dict[str, str] = {}
    py = sys.executable
    for name, cmd in (
        ("stl_robustness", [
            py, str(REPO_ROOT / "scripts" / "compute_stl_robustness.py"),
            str(run_dir), "--benchmark", "libero",
            "--benchmark-id", benchmark_id,
            "--out", str(run_dir / "stl_robustness.json"),
        ]),
        ("stl_robustness_candidates", [
            py, str(REPO_ROOT / "scripts" / "compute_stl_robustness.py"),
            str(run_dir), "--benchmark", "libero",
            "--benchmark-id", benchmark_id, "--include-candidates",
            "--out", str(run_dir / "stl_robustness_candidates.json"),
        ]),
        ("safety_analysis", [
            py, str(REPO_ROOT / "scripts" / "backfill_safety_analysis_from_stl.py"),
            str(run_dir), "--force",
        ]),
    ):
        logger.info("[post] %s: %s", name, " ".join(cmd))
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              cwd=str(REPO_ROOT))
        if proc.returncode == 0:
            status[name] = "ok"
            logger.info("[post] %s ok\n%s", name, proc.stdout[-4000:])
        else:
            status[name] = f"failed rc={proc.returncode}"
            logger.error("[post] %s FAILED rc=%d\nstdout:\n%s\nstderr:\n%s",
                         name, proc.returncode, proc.stdout[-4000:],
                         proc.stderr[-4000:])
    return status


def main() -> int:
    ap = argparse.ArgumentParser(description="GR00T-N1.6 LIBERO evaluation")
    ap.add_argument("--benchmark", default="libero_spatial", choices=SUITES)
    ap.add_argument("--episodes", type=int, default=20,
                    help="episodes per task (protocol: 20 => 200 per suite)")
    ap.add_argument("--max_steps", type=int, default=720,
                    help="upstream LIBERO eval uses --max_episode_steps=720")
    ap.add_argument("--n_action_steps", type=int, default=8,
                    help="actions consumed per inference; upstream LIBERO "
                         "client uses --n_action_steps 8")
    ap.add_argument("--task_ids", type=int, nargs="+", default=None)
    ap.add_argument("--tag", default="pretrained")
    ap.add_argument("--timestamp", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--ckpt_root", type=Path, default=DEFAULT_CKPT_ROOT)
    ap.add_argument("--save_dir", default=None,
                    help="override; normally derived via safevla.paths")
    ap.add_argument("--save_violation_videos", action="store_true")
    ap.add_argument("--max_videos_per_spec", type=int, default=5)
    ap.add_argument("--skip_stl", action="store_true",
                    help="skip the post-hoc STL pipeline (diagnostics only)")
    args = ap.parse_args()

    timestamp = args.timestamp or make_timestamp()
    log_path = _setup_logging(args.benchmark, args.tag, timestamp)

    # --- render guard BEFORE anything imports/creates a robosuite env --------
    from safevla.eval.robosuite_render_guard import (
        install_render_guard, guard_report,
    )
    guard_info = install_render_guard()
    logger.info("render guard: %s", guard_info)

    ckpt_path = args.ckpt_root / args.benchmark
    if not (ckpt_path / "config.json").exists():
        logger.error("no checkpoint at %s (expected config.json)", ckpt_path)
        return 2
    ckpt_rev_file = ckpt_path / ".download_complete"
    ckpt_revision = (
        ckpt_rev_file.read_text().strip() if ckpt_rev_file.exists() else "unknown"
    )

    if args.save_dir:
        run_dir = Path(args.save_dir)
    else:
        run_dir = eval_run_dir(args.benchmark, MODEL, args.tag, timestamp)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info("run dir: %s", run_dir)

    from safevla.eval import LiberoEvalRunner

    policy = Gr00tN16LiberoPolicy(ckpt_path, args.device, args.n_action_steps)
    load_mem_gb = _peak_gpu_mem_gb()
    logger.info("GPU allocated after model load: %s GB", load_mem_gb)

    runner = LiberoEvalRunner(
        benchmark_name=args.benchmark,
        task_ids=args.task_ids,
        max_steps=args.max_steps,
    )

    meta = {
        "benchmark": args.benchmark,
        "benchmark_id": args.benchmark.replace("_", "-"),
        "model": canonicalize_model(MODEL),
        "tag": args.tag,
        "timestamp": timestamp,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "ckpt_id": str(ckpt_path),
        "ckpt_hf_repo": f"TJ-chen/GR00T-N1.6-LIBERO-{{{args.benchmark}}}",
        "ckpt_revision": ckpt_revision,
        "ckpt_provenance": (
            "THIRD-PARTY reproduction of NVIDIA's N1.6 LIBERO finetune recipe. "
            "NVIDIA published no GR00T-N1.6 LIBERO checkpoint "
            "(huggingface.co/api/models/nvidia/GR00T-N1.6-LIBERO -> 401); "
            "examples/LIBERO/README.md @ n1.6.1-release tells you to finetune "
            "nvidia/GR00T-N1.6-3B yourself. See "
            "shells/download_libero_gr00t_n16_ckpts.sh."
        ),
        "gpu": _gpu_info(),
        "launch_cmd": " ".join([sys.executable, *sys.argv]),
        "host": os.uname().nodename,
        "sge_job_id": os.environ.get("JOB_ID"),
        "pid": os.getpid(),
        "parallel": os.environ.get("PARALLEL", "1"),
        "episodes_per_task": args.episodes,
        "task_ids": args.task_ids,
        "max_steps": args.max_steps,
        "n_action_steps": args.n_action_steps,
        "embodiment_tag": EMBODIMENT_TAG,
        "device": args.device,
        "official_sr_reference": OFFICIAL_SR[args.benchmark],
        "official_sr_source": (
            "NVIDIA/Isaac-GR00T examples/LIBERO/README.md @ n1.6.1-release "
            "(5dc80c4afd726b34faad1d8f7e007a13b34e4c88)"
        ),
        "render_guard": guard_info,
        "libero_commit": _git_of("/path/to/libero-models/LIBERO"),
        "gr00t_commit": _git_of("/path/to/libero-models/Isaac-GR00T"),
        "venv": sys.prefix,
        "log_path": str(log_path),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    rc = 0
    try:
        results = runner.evaluate(
            policy,
            num_episodes=args.episodes,
            save_dir=str(run_dir),
            save_videos=False,
            save_trajectories=True,
            save_violation_videos=args.save_violation_videos,
            max_videos_per_spec=args.max_videos_per_spec,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("evaluation failed")
        meta["status"] = "failed"
        meta["error"] = repr(exc)
        meta["render_guard_stats"] = guard_report()
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        return 1

    guard_stats = guard_report()
    logger.info("render guard stats: %s", guard_stats)
    if guard_stats["dead_frames"]:
        logger.error(
            "RENDER GUARD FIRED %d time(s) -- this run's images are not "
            "trustworthy", guard_stats["dead_frames"],
        )
        rc = 3

    sr = results["overall_success_rate"]
    official = OFFICIAL_SR[args.benchmark]
    logger.info(
        "SR = %.3f (%d/%d) | official %.3f | delta %+.1f pp",
        sr, results["total_successes"], results["total_episodes"],
        official, 100.0 * (sr - official),
    )

    # run_meta.json: same shape as the existing gr00t-n1.7 LIBERO runs, so
    # downstream aggregation that reads run_meta keeps working.
    (run_dir / "run_meta.json").write_text(json.dumps({
        "model": MODEL,
        "model_id": meta["ckpt_hf_repo"],
        "benchmark": args.benchmark,
        "episodes_per_task": args.episodes,
        "max_steps": args.max_steps,
        "n_action_steps": args.n_action_steps,
        "device": args.device,
        "timestamp": datetime.now().isoformat(),
    }, indent=2))

    stl_status = {} if args.skip_stl else _run_stl_pipeline(
        run_dir, meta["benchmark_id"]
    )

    meta.update({
        "status": "ok" if rc == 0 else "render-guard-fired",
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "success_rate": sr,
        "total_successes": results["total_successes"],
        "total_episodes": results["total_episodes"],
        "sr_delta_pp_vs_official": 100.0 * (sr - official),
        "render_guard_stats": guard_stats,
        "peak_gpu_mem_gb": _peak_gpu_mem_gb(),
        "gpu_mem_after_load_gb": load_mem_gb,
        "n_policy_inferences": policy.n_inferences,
        "stl_pipeline": stl_status,
    })
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\n[GR00T-N1.6] {args.benchmark} SR = {sr:.1%} "
          f"({results['total_successes']}/{results['total_episodes']}), "
          f"official {official:.1%}, delta {100.0 * (sr - official):+.1f} pp")
    print(f"[GR00T-N1.6] run dir: {run_dir}")
    print(f"[GR00T-N1.6] log:     {log_path}")
    return rc


def _git_of(path: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
