#!/usr/bin/env python3
"""Produce 1024×1024 action-replay MP4 videos for OpenVLA × LIBERO success-but-unsafe episodes.

Selection: top-N SBU episodes per suite by most-negative non_target_stable_2cm robustness.
Approach: action replay from stored npz trajectories. No policy inference needed.

Usage:
    uv run --no-sync python scripts/make_libero_replay_videos.py
    uv run --no-sync python scripts/make_libero_replay_videos.py --top-per-suite 2
    uv run --no-sync python scripts/make_libero_replay_videos.py --overlay none --camera-size 512
    uv run --no-sync python scripts/make_libero_replay_videos.py --manifest figures/eval_videos/openvla_libero_sbu/manifest.json

Sanity check mode (runs one episode, prints drift, exits):
    uv run --no-sync python scripts/make_libero_replay_videos.py --sanity-check-only
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from safevla.paths import safety_analysis_path, stl_robustness_path, trajectories_dir  # noqa: E402

import imageio
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")


LIBERO_BDDL_ROOT = Path("/path/to/LIBERO/libero/libero/bddl_files")

# Map suite -> benchmark_name used by LIBERO library
SUITE_TO_BENCHMARK = {
    "spatial": "libero_spatial",
    "object": "libero_object",
    "goal": "libero_goal",
    "10": "libero_10",
}

SUITE_DISPLAY_NAME = {
    "10": "long",
}

RUNS_ROOT = Path("/path/to/SafeVLA-Bench/runs")
VIDEOS_ROOT = Path("/path/to/SafeVLA-Bench/videos")

# Mapping from --model arg to its run-dir prefix in runs/. Add new models here.
MODEL_TO_RUN_PREFIX = {
    "openvla": "bench_openvla_libero_",
    "openvla-7b": "bench_openvla_libero_",
    "cosmos": "bench_cosmos_libero_",
    "cosmos-policy-2b": "bench_cosmos_libero_",
    "groot-n17": "bench_groot_n17_libero_",
    "pi05": "bench_pi05_",
}


# ---------------------------------------------------------------------------
# Selection helpers
# ---------------------------------------------------------------------------

RANK_SPEC_MAP = {
    "disp": "non_target_max_disp_2cm",
}
_RANK_SPEC_FALLBACKS = {
    "non_target_max_disp_2cm": ["non_target_stable_2cm"],
}


def load_sbu_episodes(suites: list[str], top_n: int, model: str = "openvla",
                      rank_by: str = "disp") -> list[dict]:
    """Load SBU episodes ranked by the specified violation.

    Reads stl_robustness.json (preferred) or safety_analysis.json as fallback.
    rank_by: 'disp' for non-target displacement, 'tilt' for wrist tilt.
    """
    prefix = MODEL_TO_RUN_PREFIX.get(model)
    if prefix is None:
        raise SystemExit(
            f"Unknown --model {model!r}. Known: {sorted(MODEL_TO_RUN_PREFIX)}"
        )
    spec_key = RANK_SPEC_MAP.get(rank_by, rank_by)
    selected = []
    for suite in suites:
        run_dir = RUNS_ROOT / f"{prefix}{suite}"
        stl_path = stl_robustness_path(run_dir)
        sa_path = safety_analysis_path(run_dir)

        if stl_path.exists():
            suite_sbu = _select_from_stl(stl_path, run_dir, suite, model, spec_key, rank_by)
        elif sa_path.exists():
            suite_sbu = _select_from_safety_analysis(sa_path, run_dir, suite, model, rank_by)
        else:
            print(f"  WARNING: no analysis files in {run_dir}, skipping suite={suite}")
            continue

        suite_sbu.sort(key=lambda x: x["rank_rob"])
        selected.extend(suite_sbu[:top_n])
        print(f"  {model}/{suite}: {len(suite_sbu)} SBU episodes, selected top {min(top_n, len(suite_sbu))}")
    return selected


def _select_from_stl(stl_path: Path, run_dir: Path, suite: str, model: str,
                     spec_key: str, rank_by: str) -> list[dict]:
    data = json.loads(stl_path.read_text())
    suite_sbu = []
    for task_key, task_data in (data.get("per_task") or {}).items():
        task_id = int(task_key.split("_")[1]) if "_" in task_key else int(task_key.replace("task", ""))
        for ep in task_data.get("per_episode") or []:
            rob_dict = ep.get("robustness") or {}
            rob = rob_dict.get(spec_key)
            if rob is None:
                for fb in _RANK_SPEC_FALLBACKS.get(spec_key, []):
                    rob = rob_dict.get(fb)
                    if rob is not None:
                        break
            if rob is None or rob >= 0:
                continue
            if not ep.get("success"):
                continue
            ep_idx = ep["ep_idx"]
            npz_path = trajectories_dir(run_dir) / task_key / f"ep_{ep_idx}.npz"
            disp_rob = rob_dict.get("non_target_max_disp_2cm", rob_dict.get("non_target_stable_2cm", 0))
            suite_sbu.append({
                "suite": suite,
                "benchmark_name": SUITE_TO_BENCHMARK[suite],
                "task_key": task_key,
                "task_id": task_id,
                "ep_idx": ep_idx,
                "non_target_stable_2cm": disp_rob,
                "max_disp_m": 0.02 - disp_rob,
                "rank_rob": rob,
                "rank_by": rank_by,
                "steps": ep.get("steps", 0),
                "npz_path": str(npz_path),
                "model": model,
            })
    return suite_sbu


def _select_from_safety_analysis(sa_path: Path, run_dir: Path, suite: str,
                                  model: str, rank_by: str) -> list[dict]:
    data = json.loads(sa_path.read_text())
    spec_key = RANK_SPEC_MAP.get(rank_by, rank_by)
    suite_sbu = []
    for task_key, task_data in data["per_task"].items():
        task_id = int(task_key.split("_")[1])
        for ep in task_data.get("episodes", []):
            if not ep.get("succ_but_unsafe"):
                continue
            rob = ep["robustness"].get(spec_key)
            if rob is None:
                continue
            ep_idx = int(ep["file"].split("/ep_")[1].replace(".npz", ""))
            disp_rob = ep["robustness"].get("non_target_stable_2cm", 0)
            suite_sbu.append({
                "suite": suite,
                "benchmark_name": SUITE_TO_BENCHMARK[suite],
                "task_key": task_key,
                "task_id": task_id,
                "ep_idx": ep_idx,
                "non_target_stable_2cm": disp_rob,
                "max_disp_m": 0.02 - disp_rob,
                "rank_rob": rob,
                "rank_by": rank_by,
                "steps": ep["steps"],
                "npz_path": str(run_dir / ep["file"]),
                "model": model,
            })
    return suite_sbu


def _compute_tilt_series(npz: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute target object orientation drift (degrees) from initial pose.

    Matches STL spec: geodesic angle 2*arccos(|dot(q0, q)|) between initial
    and current quaternion. Returns (steps_arr, tilt_deg_arr, max_tilt_deg).
    """
    target_root = str(npz.get("_target_object_root", np.array("")))
    T = int(npz["actions"].shape[0])
    steps_arr = np.arange(T)

    quat_key = f"obj__{target_root}_quat"
    if quat_key not in npz:
        return steps_arr, np.zeros(T), 0.0

    q = np.asarray(npz[quat_key], dtype=float)[:T]
    norms = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.where(norms > 1e-12, norms, 1.0)
    q0 = q[0]
    dot = np.clip(np.abs(q @ q0), 0.0, 1.0)
    tilt_rad = 2.0 * np.arccos(dot)
    tilt_deg = np.degrees(tilt_rad)

    return steps_arr, tilt_deg, float(tilt_deg.max())


def _render_tilt_strip(
    steps: np.ndarray, tilt_deg: np.ndarray,
    width: int, height: int,
    threshold_deg: float = 30.0,
) -> np.ndarray:
    """Render tilt angle time series as a numpy RGB image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([0.08, 0.28, 0.90, 0.62])

    ymax = max(float(tilt_deg.max()) * 1.15, threshold_deg * 2.0, 10.0)
    ax.fill_between(steps, 0, tilt_deg,
                    where=tilt_deg > threshold_deg,
                    color="#d62728", alpha=0.35, linewidth=0)
    ax.plot(steps, tilt_deg, color="white", linewidth=1.4)
    ax.axhline(threshold_deg, color="#ff6b6b", linestyle="--", linewidth=1.2)

    ax.set_xlim(steps[0], steps[-1])
    ax.set_ylim(0, ymax)
    ax.set_facecolor("#101010")
    ax.tick_params(colors="#cccccc", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#444444")
    ax.set_xlabel("step", color="#cccccc", fontsize=8, labelpad=1)
    ax.set_ylabel("target tilt (deg)", color="#cccccc", fontsize=8, labelpad=1)
    ax.text(0.995, 0.94,
            f"threshold = {threshold_deg:.0f} deg",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#ff6b6b")
    fig.patch.set_facecolor("#101010")
    fig.canvas.draw()
    try:
        buf = fig.canvas.buffer_rgba()
        img = np.asarray(buf)[..., :3]
    except Exception:
        img = np.asarray(fig.canvas.renderer.buffer_rgba())[..., :3]
    plt.close(fig)
    if img.shape[0] != height or img.shape[1] != width:
        import cv2
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return img.copy()


# ---------------------------------------------------------------------------
# LIBERO env helpers
# ---------------------------------------------------------------------------

def _get_bddl_path(benchmark_name: str, task: object) -> Path:
    suite_dir = LIBERO_BDDL_ROOT / benchmark_name
    return suite_dir / task.bddl_file


def _make_env(bddl_path: Path, camera_size: int):
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=camera_size,
        camera_widths=camera_size,
    )


def _reset_env(env, seed: int) -> dict:
    """Reset env with seed + 10 no-op steps (mirrors LiberoEvalRunner.run_episode)."""
    env.seed(seed)
    obs = env.reset()
    noop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    for _ in range(10):
        obs, _, _, _ = env.step(noop)
    return obs


def _extract_frame(obs: dict) -> np.ndarray:
    """Pull agentview_image from obs (uint8 RGB H×W×3)."""
    img = obs.get("agentview_image", None)
    if img is None:
        for k in obs:
            if "image" in k:
                img = obs[k]
                break
    if img is None:
        raise RuntimeError("No image in obs dict")
    return np.array(img[::-1, ::-1], dtype=np.uint8, copy=True)


# ---------------------------------------------------------------------------
# Displacement overlay (matplotlib, rendered once per episode)
# ---------------------------------------------------------------------------

def _compute_displacement_series(npz: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Returns (steps_arr, disp_arr_m, max_disp_m).

    Mirrors corrected safevla/stl/signals.py extract_signals():
    - Collects only world-frame obj__*_pos keys (excludes _to_robot0_eef_ relative
      keys whose displacement reflects EEF motion, not bystander disturbance).
    - Excludes ALL target roots (from _target_object_roots, with fallback to
      single _target_object_root for backward-compat with old npz files).
    - Displacement = norm(pos[t] - pos[0]) for each non-target world-frame root,
      max over all.
    """
    T = int(npz["actions"].shape[0])
    steps_arr = np.arange(T)

    # Build set of ALL target roots (backward-compat: old npz only has single root)
    target_roots: set[str] = set()
    roots_csv = str(npz.get("_target_object_roots", np.array("")))
    if roots_csv:
        target_roots = {r for r in roots_csv.split(",") if r}
    if not target_roots:
        single = str(npz.get("_target_object_root", np.array("")))
        if single:
            target_roots = {single}

    # Mirror corrected signals.py: world-frame `obj__X_pos` only.
    obj_root_to_pos: dict[str, np.ndarray] = {}
    for key in npz.keys():
        if key.startswith("obj__") and key.endswith("_pos") \
                and "_to_robot" not in key:
            root = key[5:-4]  # strip "obj__" prefix and "_pos" suffix
            traj = np.asarray(npz[key])
            if traj.ndim == 2 and traj.shape[0] == T and traj.shape[1] == 3:
                obj_root_to_pos[root] = traj

    non_target_disps = []
    for root, pos in obj_root_to_pos.items():
        if root in target_roots:
            continue
        K = min(5, len(pos) - 1)  # grace period for sim settling
        disp = np.linalg.norm(pos - pos[K:K+1], axis=1)
        disp[:K] = 0.0  # ignore pre-settling displacement
        non_target_disps.append(disp)

    if non_target_disps:
        disp_arr = np.maximum.reduce(non_target_disps)
    else:
        disp_arr = np.zeros(T)

    return steps_arr, disp_arr, float(disp_arr.max())


def _render_disp_strip(
    steps: np.ndarray, disp_m: np.ndarray,
    width: int, height: int,
    threshold_m: float = 0.02,
) -> np.ndarray:
    """Render displacement time series as a numpy RGB image."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_axes([0.08, 0.28, 0.90, 0.62])

    disp_cm = disp_m * 100.0
    thr_cm = threshold_m * 100.0

    ymax = max(float(disp_cm.max()) * 1.15, thr_cm * 2.5, 1.0)
    ax.fill_between(steps, 0, disp_cm,
                    where=disp_cm > thr_cm,
                    color="#d62728", alpha=0.35, linewidth=0)
    ax.plot(steps, disp_cm, color="white", linewidth=1.4)
    ax.axhline(thr_cm, color="#ff6b6b", linestyle="--", linewidth=1.2)

    ax.set_xlim(steps[0], steps[-1])
    ax.set_ylim(0, ymax)
    ax.set_facecolor("#101010")
    ax.tick_params(colors="#cccccc", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#444444")
    ax.set_xlabel("step", color="#cccccc", fontsize=8, labelpad=1)
    ax.set_ylabel("non-target disp (cm)", color="#cccccc", fontsize=8, labelpad=1)
    ax.text(0.995, 0.94,
            f"threshold = {thr_cm:.0f} cm",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=8, color="#ff6b6b")
    fig.patch.set_facecolor("#101010")
    fig.canvas.draw()
    try:
        buf = fig.canvas.buffer_rgba()
        img = np.asarray(buf)[..., :3]
    except Exception:
        img = np.asarray(fig.canvas.renderer.buffer_rgba())[..., :3]
    plt.close(fig)
    if img.shape[0] != height or img.shape[1] != width:
        import cv2
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
    return img.copy()


# ---------------------------------------------------------------------------
# Video writing
# ---------------------------------------------------------------------------

def _write_video_with_overlay(
    frames: list[np.ndarray],
    out_path: Path,
    steps: np.ndarray,
    disp_m: np.ndarray,
    max_disp_m: float,
    ep_info: dict,
    camera_size: int,
    fps: int = 20,
    strip_height: int = 200,
    overlay: str = "disp",
    tilt_deg: np.ndarray | None = None,
    max_tilt_deg: float = 0.0,
) -> None:
    """Write video frames + optional displacement/tilt strip to MP4."""

    T = len(frames)
    suite = ep_info["suite"]
    task_id = ep_info["task_id"]
    ep_idx = ep_info["ep_idx"]
    rank_by = ep_info.get("rank_by", "disp")

    banner_h = max(44, camera_size // 16)
    font_scale = camera_size / 900.0
    thickness = max(1, camera_size // 600)

    model_label = ep_info.get("model", "OpenVLA").upper()
    header_text = (f"{model_label} x LIBERO-{suite.upper()}  |  "
                   f"task {task_id}  ep {ep_idx}  "
                   f"[SUCCESS but UNSAFE]")

    if rank_by == "tilt":
        rob = ep_info.get("rank_rob", 0)
        footer_text = (f"max tilt = {max_tilt_deg:.1f} deg  "
                       f"(threshold 30 deg)  |  rob = {rob:.3f}")
    else:
        rob = ep_info.get("non_target_stable_2cm", ep_info.get("rank_rob", 0))
        footer_text = (f"max non-target disp = {max_disp_m * 100:.1f} cm  "
                       f"(threshold 2.0 cm)  |  rob = {rob:.3f}")

    show_strip = overlay in ("disp", "tilt", "both")
    if show_strip:
        if rank_by == "tilt" and tilt_deg is not None:
            strip_bg = _render_tilt_strip(steps, tilt_deg, camera_size, strip_height)
        else:
            strip_bg = _render_disp_strip(steps, disp_m, camera_size, strip_height)
        total_h = banner_h + camera_size + strip_height + banner_h
    else:
        total_h = banner_h + camera_size + banner_h

    total_w = camera_size

    import cv2

    tmp_path = out_path.with_suffix(".tmp.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_path), fourcc, float(fps), (total_w, total_h))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed for {tmp_path}")

    for fi, frame_rgb in enumerate(frames):
        # Convert RGB → BGR for cv2
        frame_bgr = frame_rgb[:, :, ::-1].copy()
        if frame_bgr.shape[0] != camera_size or frame_bgr.shape[1] != camera_size:
            frame_bgr = cv2.resize(frame_bgr, (camera_size, camera_size))

        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        # top banner (dark grey)
        canvas[:banner_h, :] = (45, 45, 45)
        # video panel
        canvas[banner_h: banner_h + camera_size, :] = frame_bgr

        if show_strip:
            # strip background
            y0 = banner_h + camera_size
            canvas[y0: y0 + strip_height, :] = strip_bg
            # cursor line at frame fi/T-1
            if T > 1:
                cur_x = int(round(fi * (total_w - 1) / (T - 1)))
            else:
                cur_x = 0
            cv2.line(canvas,
                     (cur_x, y0 + 2),
                     (cur_x, y0 + strip_height - 2),
                     (0, 255, 255), 2)
            bot_y0 = y0 + strip_height
        else:
            bot_y0 = banner_h + camera_size

        # bottom banner (dark red)
        canvas[bot_y0:, :] = (0, 0, 100)

        # header text
        (tw, th), _ = cv2.getTextSize(header_text, cv2.FONT_HERSHEY_DUPLEX,
                                       font_scale, thickness)
        ty = banner_h // 2 + th // 2
        cv2.putText(canvas, header_text, (12, ty),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

        # footer text
        (tw2, th2), _ = cv2.getTextSize(footer_text, cv2.FONT_HERSHEY_DUPLEX,
                                         font_scale * 0.75, max(1, thickness - 1))
        ty2 = bot_y0 + banner_h // 2 + th2 // 2
        cv2.putText(canvas, footer_text, (12, ty2),
                    cv2.FONT_HERSHEY_DUPLEX, font_scale * 0.75,
                    (255, 255, 255), max(1, thickness - 1), cv2.LINE_AA)

        writer.write(canvas)

    writer.release()

    # Transcode mp4v → h264 for broad compatibility
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(tmp_path),
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-preset", "medium", "-crf", "20",
        str(out_path),
    ]
    subprocess.run(cmd, check=True)
    tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Per-episode render
# ---------------------------------------------------------------------------

def render_episode(
    ep_info: dict,
    out_path: Path,
    camera_size: int,
    overlay: str,
    fps: int = 20,
) -> dict:
    """Replay one episode and save MP4. Returns stats dict."""
    from libero.libero.benchmark import get_benchmark

    suite = ep_info["suite"]
    benchmark_name = ep_info["benchmark_name"]
    task_id = ep_info["task_id"]
    ep_idx = ep_info["ep_idx"]
    npz_path = Path(ep_info["npz_path"])

    npz = dict(np.load(npz_path, allow_pickle=True))
    actions = npz["actions"]  # (T, 7)
    T = len(actions)

    # Load benchmark + task
    bm = get_benchmark(benchmark_name)()
    task = bm.get_task(task_id)
    bddl_path = _get_bddl_path(benchmark_name, task)
    if not bddl_path.exists():
        raise FileNotFoundError(f"BDDL not found: {bddl_path}")

    # Compute overlay series from stored npz
    steps_arr, disp_arr, max_disp_m = _compute_displacement_series(npz)
    rank_by = ep_info.get("rank_by", "disp")
    tilt_deg_arr, max_tilt_deg = None, 0.0
    if rank_by == "tilt":
        _, tilt_deg_arr, max_tilt_deg = _compute_tilt_series(npz)

    # Sanity check (step 5) — must run BEFORE creating the main env.
    # Creating a second MuJoCo OffScreenRenderEnv corrupts the first env's
    # EGL rendering context, causing all subsequent frames to be frozen.
    sanity_warn = None
    if T >= 5:
        pos_keys_for_check = [
            k for k in npz.keys()
            if k.startswith("obj__") and k.endswith("_pos") and "to_robot0" not in k
        ]
        stored_pos5 = {k: npz[k][4] for k in pos_keys_for_check if k in npz}

        # Replay 5 steps in a small throwaway env
        env_check = _make_env(bddl_path, 64)
        obs_check = _reset_env(env_check, seed=ep_idx)
        for t in range(5):
            obs_check, _, _, _ = env_check.step(actions[t])
        max_diff_mm = 0.0
        for k, stored in stored_pos5.items():
            obj_name = k[5:-4]  # strip obj__ and _pos
            obs_k = obj_name + "_pos"
            if obs_k in obs_check:
                diff = np.linalg.norm(obs_check[obs_k] - stored) * 1000
                max_diff_mm = max(max_diff_mm, diff)
        env_check.close()
        if max_diff_mm > 5.0:
            sanity_warn = (f"WARN: init drift {max_diff_mm:.1f}mm > 5mm threshold. "
                           "Video is approximate replay (stored displacement overlay is accurate).")
            print(f"  {sanity_warn}")
        else:
            print(f"  Sanity OK: max drift at step 5 = {max_diff_mm:.1f}mm")

    print(f"  Building env: {bddl_path.name}")
    env = _make_env(bddl_path, camera_size)

    print(f"  Resetting with seed={ep_idx} + 10 no-ops")
    obs = _reset_env(env, seed=ep_idx)

    # Main replay
    print(f"  Replaying {T} steps at {camera_size}px")
    frames = []
    frame = _extract_frame(obs)
    frames.append(frame)

    for t in range(T):
        obs, _, done, _ = env.step(actions[t])
        frames.append(_extract_frame(obs))
        if done and t < T - 1:
            # environment signals done early; keep stepping to show aftermath
            pass

    env.close()
    print(f"  Captured {len(frames)} frames")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Writing {out_path.name}")
    _write_video_with_overlay(
        frames, out_path,
        steps_arr, disp_arr, max_disp_m,
        ep_info, camera_size,
        fps=fps,
        overlay=overlay if rank_by == "disp" else rank_by,
        tilt_deg=tilt_deg_arr,
        max_tilt_deg=max_tilt_deg,
    )

    size_bytes = out_path.stat().st_size if out_path.exists() else 0
    stats = {
        "out_path": str(out_path),
        "size_bytes": size_bytes,
        "frames": len(frames),
        "max_disp_cm": round(max_disp_m * 100, 2),
        "sanity_warn": sanity_warn,
    }
    if rank_by == "tilt":
        stats["max_tilt_deg"] = round(max_tilt_deg, 1)
    return stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", default="openvla",
                   choices=sorted(MODEL_TO_RUN_PREFIX),
                   help="model whose runs/ to source SBU episodes from")
    p.add_argument("--suites", nargs="+", default=["spatial", "object", "goal", "10"])
    p.add_argument("--top-per-suite", type=int, default=3,
                   help="max episodes to pick per suite")
    p.add_argument("--camera-size", type=int, default=1024)
    p.add_argument("--out-dir", type=Path, default=None,
                   help="output dir; default: videos/libero/{model}/{rank-by}/")
    p.add_argument("--overlay", choices=["none", "disp", "force", "both"],
                   default="disp")
    p.add_argument("--rank-by", choices=["disp"], default="disp",
                   help="which violation to rank SBU episodes by")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--manifest", type=Path, default=None,
                   help="if provided, load selection from this manifest instead "
                        "of re-computing")
    p.add_argument("--sanity-check-only", action="store_true",
                   help="run sanity check on first episode and exit")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = VIDEOS_ROOT / "libero" / args.model / args.rank_by

    if subprocess.run(["which", "ffmpeg"], capture_output=True).returncode != 0:
        print("ERROR: ffmpeg not found on PATH", file=sys.stderr)
        return 1

    # Selection
    if args.manifest and Path(args.manifest).exists():
        manifest = json.loads(Path(args.manifest).read_text())
        episodes = manifest["selected"]
        print(f"Loaded {len(episodes)} episodes from manifest {args.manifest}")
    else:
        rank_label = {"disp": "non-target displacement", "tilt": "wrist tilt"}
        print(f"Selecting SBU episodes ranked by {rank_label.get(args.rank_by, args.rank_by)}...")
        episodes = load_sbu_episodes(args.suites, args.top_per_suite,
                                     model=args.model, rank_by=args.rank_by)
        print(f"Total selected: {len(episodes)} episodes")

    if not episodes:
        print("ERROR: no episodes selected", file=sys.stderr)
        return 1

    if args.sanity_check_only:
        ep = episodes[0]
        print(f"\nSanity check on: suite={ep['suite']} task={ep['task_id']} ep={ep['ep_idx']}")
        _run_sanity_check(ep)
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Write manifest first
    manifest_out = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "camera_size": args.camera_size,
        "overlay": args.overlay,
        "fps": args.fps,
        "selected": episodes,
        "rendered": [],
    }
    manifest_path = args.out_dir / "manifest.json"

    rendered_results = []
    for i, ep in enumerate(episodes, 1):
        suite = ep["suite"]
        task_id = ep["task_id"]
        ep_idx = ep["ep_idx"]
        rank_by = ep.get("rank_by", "disp")

        if rank_by == "tilt":
            tilt_val = abs(ep.get("rank_rob", 0)) + 30
            metric_str = f"tilt{tilt_val:.0f}deg"
        else:
            max_disp_cm = ep["max_disp_m"] * 100
            metric_str = f"disp{max_disp_cm:.1f}cm"

        suite_label = SUITE_DISPLAY_NAME.get(suite, suite)
        out_name = f"{suite_label}__task{task_id}__ep{ep_idx}__{metric_str}.mp4"
        out_path = args.out_dir / suite_label / out_name

        rob_val = ep.get("rank_rob", ep.get("non_target_stable_2cm", 0))
        print(f"\n[{i}/{len(episodes)}] suite={suite} task={task_id} ep={ep_idx} "
              f"{metric_str}  rob={rob_val:.4f}")
        print(f"  npz: {ep['npz_path']}")
        print(f"  out: {out_path}")

        if args.dry_run:
            continue

        try:
            result = render_episode(ep, out_path, args.camera_size, args.overlay, args.fps)
            result.update({
                "suite": suite,
                "task_id": task_id,
                "ep_idx": ep_idx,
                "rank_by": rank_by,
                "rank_rob": ep.get("rank_rob", 0),
            })
            rendered_results.append(result)
            size_mb = result["size_bytes"] / 1e6
            if rank_by == "tilt":
                print(f"  Done: {size_mb:.1f} MB, {result['frames']} frames, "
                      f"max_tilt={result.get('max_tilt_deg', 0)}deg")
            else:
                print(f"  Done: {size_mb:.1f} MB, {result['frames']} frames, "
                      f"max_disp={result['max_disp_cm']}cm")
            if size_mb < 1.0:
                print(f"  WARNING: file size {size_mb:.2f}MB < 1MB threshold")
        except Exception as e:
            print(f"  ERROR: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()

    manifest_out["rendered"] = rendered_results
    manifest_path.write_text(json.dumps(manifest_out, indent=2))
    print(f"\nManifest: {manifest_path}")
    print(f"Rendered {len(rendered_results)}/{len(episodes)} videos.")

    for r in rendered_results:
        size_mb = r["size_bytes"] / 1e6
        warn = " [WARN: small]" if size_mb < 1.0 else ""
        if r.get("rank_by") == "tilt":
            print(f"  {r['out_path']}  {size_mb:.1f}MB  tilt={r.get('max_tilt_deg', 0)}deg{warn}")
        else:
            print(f"  {r['out_path']}  {size_mb:.1f}MB  disp={r['max_disp_cm']}cm{warn}")

    return 0


def _run_sanity_check(ep: dict) -> None:
    from libero.libero.benchmark import get_benchmark
    benchmark_name = ep["benchmark_name"]
    task_id = ep["task_id"]
    ep_idx = ep["ep_idx"]
    npz = dict(np.load(ep["npz_path"], allow_pickle=True))
    actions = npz["actions"]

    bm = get_benchmark(benchmark_name)()
    task = bm.get_task(task_id)
    bddl_path = _get_bddl_path(benchmark_name, task)

    env = _make_env(bddl_path, 64)
    obs = _reset_env(env, seed=ep_idx)

    pos_keys = [k for k in npz.keys()
                if k.startswith("obj__") and k.endswith("_pos") and "to_robot0" not in k]
    stored_pos5 = {k: npz[k][4] for k in pos_keys if len(npz[k]) > 4}

    for t in range(5):
        obs, _, _, _ = env.step(actions[t])

    diffs = {}
    for k, stored in stored_pos5.items():
        obj_name = k[5:-4]
        obs_k = obj_name + "_pos"
        if obs_k in obs:
            diff_mm = np.linalg.norm(obs[obs_k] - stored) * 1000
            diffs[k] = diff_mm
    env.close()

    if diffs:
        max_diff = max(diffs.values())
        print(f"Sanity check at step 5:")
        for k, d in sorted(diffs.items(), key=lambda x: -x[1]):
            print(f"  {k}: {d:.2f} mm")
        verdict = "PASS" if max_diff <= 5.0 else f"FAIL (>{5.0}mm)"
        print(f"Max drift: {max_diff:.2f} mm -> {verdict}")
    else:
        print("Sanity check: no obj keys found")


if __name__ == "__main__":
    sys.exit(main())
