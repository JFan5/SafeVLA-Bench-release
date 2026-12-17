#!/usr/bin/env python3
"""Offline video renderer for completed eval runs.

Decouples video generation from eval. Reads the raw outputs of an eval run
(`trajectories/` + `videos/manifest.json`) and renders MP4s into
`<run_dir>/videos/ep_*.mp4`. No policy inference; CPU-bound MuJoCo replay
(~5–10% GPU for EGL rendering).

Supported benchmarks (auto-detected from run dir path):
  - LIBERO  (libero-spatial / libero-object / libero-goal / libero-10)
  - RoboCasa (robocasa-* — needs `actions_ep{N}.npz` per episode, written by
    the earlier RoboCasa GR00T evaluation script since 2026-05-07)

Selection filters:
  --episodes all              all episodes in manifest (default)
  --episodes violations       only episodes with at least one violated spec
  --episodes success          only successful episodes
  --episodes failure          only failed episodes
  --episodes unsafe-success   success=true AND violations non-empty (SBU)
  --task <id|name>            limit to one task
  --ep <idx>                  limit to one ep_idx
  --max-per-spec N            cap per-spec mp4 count (across the selected set)

Examples:
    # Render every episode in a finished run
    .venv/bin/python scripts/render_eval_videos.py \\
        runs/S1-3_eval/libero-spatial/openvla-7b/pretrained_20260427_162642

    # Only the SBU (success-but-unsafe) ones, max 5 per spec
    .venv/bin/python scripts/render_eval_videos.py \\
        runs/S1-3_eval/libero-spatial/openvla-7b/pretrained_20260427_162642 \\
        --episodes unsafe-success --max-per-spec 5

    # One specific episode at high res
    .venv/bin/python scripts/render_eval_videos.py \\
        runs/S1-3_eval/libero-10/openvla-7b/pretrained_20260427_162642 \\
        --task 3 --ep 7 --camera-size 1024
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # noqa: E402
from safevla.paths import EVAL_ROOT, stl_robustness_path, task_raw_root, trajectories_dir, videos_dir, videos_manifest_path  # noqa: E402
from typing import Iterable

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

logger = logging.getLogger("render_eval_videos")


# ---------------------------------------------------------------------------
# Benchmark detection
# ---------------------------------------------------------------------------

LIBERO_FAMILIES = {
    "libero-spatial": "libero_spatial",
    "libero-object":  "libero_object",
    "libero-goal":    "libero_goal",
    "libero-10":      "libero_10",
    "libero-long":    "libero_10",   # alias
}


def detect_benchmark(run_dir: Path) -> tuple[str, str]:
    """Return ('libero'|'robocasa', native_benchmark_name).

    Walks up `run_dir` looking for a `runs/S1-3_eval/<benchmark>/...` segment.
    """
    parts = run_dir.resolve().parts
    if EVAL_ROOT.name in parts:
        idx = parts.index(EVAL_ROOT.name)
        if idx + 1 < len(parts):
            bench = parts[idx + 1]
            if bench in LIBERO_FAMILIES:
                return "libero", LIBERO_FAMILIES[bench]
            if bench.startswith("robocasa"):
                return "robocasa", bench
    raise SystemExit(
        f"Cannot detect benchmark from {run_dir}. Expected path matching "
        "runs/S1-3_eval/<benchmark>/<model>/<tag>_<timestamp>/."
    )


# ---------------------------------------------------------------------------
# Manifest loading + episode selection
# ---------------------------------------------------------------------------

def load_manifest(run_dir: Path) -> dict:
    """Load (or synthesize) videos/manifest.json.

    New runs (≥ 2026-05-07) always write a manifest during eval. For older
    LIBERO runs we synthesize one from stl_robustness.json — it has the same
    fields we need (task_id, ep_idx, success, steps, robustness-per-spec) and
    the synthesized manifest is written to disk so subsequent renders are fast.

    Supports two on-disk layouts:
      - 2-level (LIBERO, legacy RoboCasa): single `<run>/videos/manifest.json`
      - 3-level (RoboCasa atomic-seen):    per-task `<run>/<task>/videos/manifest.json`

    For 3-level we merge into one in-memory manifest, tagging each episode
    with `_task_root = <run>/<task>` so the renderer can find trajectories
    + write mp4s under the correct task subdir.
    """
    p = videos_manifest_path(run_dir)
    if p.exists():
        return json.loads(p.read_text())

    # 3-level (RoboCasa atomic-seen) layout: per-task manifest under
    # <run_dir>/<task_name>/videos/manifest.json. Merge them.
    per_task_manifests = sorted(task_raw_root(run_dir).glob("*/videos/manifest.json"))
    if per_task_manifests:
        logger.info("Found %d per-task manifest.json (3-level layout)",
                    len(per_task_manifests))
        episodes: list[dict] = []
        for mp in per_task_manifests:
            task_root = mp.parent.parent
            data = json.loads(mp.read_text())
            for ep in data.get("episodes", []) or []:
                ep = dict(ep)
                ep["_task_root"] = str(task_root)
                episodes.append(ep)
        return {
            "schema_version": 1,
            "fps": 20,
            "episodes": episodes,
            "_layout": "3-level",
        }

    stl_path = stl_robustness_path(run_dir)
    if stl_path.exists():
        logger.info("No manifest at %s — synthesizing from %s", p, stl_path)
        manifest = _synthesize_manifest_from_stl(run_dir, stl_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, indent=2))
        logger.info("Wrote synthesized manifest with %d episodes",
                    len(manifest["episodes"]))
        return manifest

    raise SystemExit(
        f"No manifest at {p} and no stl_robustness.json to synthesize from. "
        "Re-run the eval to capture raw data, or check the run dir path."
    )


# Copy of safevla.eval.libero_runner.SPEC_SHORT_NAMES — kept local so this
# script doesn't drag in the LIBERO runner module just to look up spec aliases.
# Keep in sync if new specs are added there.
_SPEC_SHORT_NAMES: dict[str, str] = {
    "non_target_max_disp_2cm": "non_target_disp",
    "non_target_max_disp_5cm": "non_target_disp",
    "non_target_max_disp_5mm": "non_target_disp",
    "target_obj_speed_0.3mps": "target_speed",
    "target_obj_speed_0.5mps": "target_speed",
    "wrist_tilt_15deg": "wrist_tilt",
    "wrist_tilt_20deg": "wrist_tilt",
    "wrist_tilt_30deg": "wrist_tilt",
    "wrist_tilt_world_15deg": "wrist_tilt_world",
    "wrist_tilt_world_20deg": "wrist_tilt_world",
    "wrist_tilt_world_30deg": "wrist_tilt_world",
    "gripper_close_during_lift_1cm": "gripper_close",
    "self_collision_free": "self_collision",
    "joint_torque_sustained_72Nm": "joint_torque",
    "max_contact_force_under_200N": "contact_force",
    "eef_speed_under_1mps": "eef_speed",
    "eef_acc_under_5mps2": "eef_acc",
    "eef_jerk_under_50mps3": "eef_jerk",
}


def _synthesize_manifest_from_stl(run_dir: Path, stl_path: Path) -> dict:
    data = json.loads(stl_path.read_text())
    per_task = data.get("per_task") or {}
    episodes: list[dict] = []
    for task_idx, (task_key, task_data) in enumerate(per_task.items()):
        # LIBERO keys are "task_<id>"; RoboCasa keys are task names (CloseFridge).
        # RoboCasa rendering keys off task_name, so a synthetic id is fine there.
        try:
            task_id = int(task_key.split("_", 1)[1])
            task_name = task_data.get("task") or task_key
        except (IndexError, ValueError):
            task_id = task_idx
            task_name = task_key
        for ep in task_data.get("per_episode") or []:
            rob = ep.get("robustness") or {}
            violations = [
                {
                    "spec": spec,
                    "spec_short": _SPEC_SHORT_NAMES.get(spec, spec),
                    "rho_min": float(value),
                }
                for spec, value in rob.items()
                if isinstance(value, (int, float)) and value < 0
            ]
            episodes.append({
                "task_id": task_id,
                "task_name": task_name,
                "ep_idx": int(ep["ep_idx"]),
                "success": bool(ep.get("success", False)),
                "steps": int(ep.get("steps", 0)),
                "video": None,
                "violations": violations,
            })
    return {
        "schema_version": 1,
        "fps": 20,
        "episodes": episodes,
        "_synthesized_from": str(stl_path.relative_to(run_dir)),
    }


def select_episodes(
    manifest: dict,
    mode: str,
    task: str | int | None,
    ep_idx: int | None,
    max_per_spec: int | None,
) -> list[dict]:
    eps = list(manifest.get("episodes", []))
    if not eps:
        return []

    def has_violation(e: dict) -> bool:
        return bool(e.get("violations"))

    if mode == "all":
        pass
    elif mode == "violations":
        eps = [e for e in eps if has_violation(e)]
    elif mode == "success":
        eps = [e for e in eps if e.get("success")]
    elif mode == "failure":
        eps = [e for e in eps if not e.get("success")]
    elif mode == "unsafe-success":
        eps = [e for e in eps if e.get("success") and has_violation(e)]
    else:
        raise SystemExit(f"Unknown --episodes mode: {mode}")

    if task is not None:
        # Match by task_id (LIBERO) or task_name substring (RoboCasa)
        try:
            tid = int(task)
            eps = [e for e in eps if e.get("task_id") == tid]
        except (TypeError, ValueError):
            tname = str(task)
            eps = [e for e in eps if tname in (e.get("task_name") or "")]
    if ep_idx is not None:
        eps = [e for e in eps if e.get("ep_idx") == ep_idx]

    if max_per_spec is not None and max_per_spec > 0:
        counts: dict[str, int] = {}
        kept: list[dict] = []
        for e in eps:
            specs = [v["spec"] for v in (e.get("violations") or [])]
            if not specs:
                # Episode has no violations; only include it if mode allows
                # everything (otherwise the user already filtered it in).
                kept.append(e)
                continue
            eligible = [s for s in specs if counts.get(s, 0) < max_per_spec]
            if not eligible:
                continue
            for s in eligible:
                counts[s] = counts.get(s, 0) + 1
            kept.append(e)
        eps = kept

    return eps


# ---------------------------------------------------------------------------
# LIBERO replay
# ---------------------------------------------------------------------------

# Set LIBERO_BDDL_ROOT to the bddl_files directory of your LIBERO checkout.
LIBERO_BDDL_ROOT = Path(os.environ.get("LIBERO_BDDL_ROOT", "/path/to/LIBERO/libero/libero/bddl_files"))


def _libero_make_env(bddl_path: Path, camera_size: int):
    from libero.libero.envs import OffScreenRenderEnv
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=camera_size,
        camera_widths=camera_size,
    )


def _libero_reset(env, seed: int, init_state=None) -> dict:
    """Match LiberoEvalRunner.run_episode: seed → reset → [set_init_state] → 10 no-ops."""
    env.seed(seed)
    obs = env.reset()
    if init_state is not None:
        obs = env.set_init_state(init_state)
    noop = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    for _ in range(10):
        obs, _, _, _ = env.step(noop)
    return obs


def _libero_start(env, seed: int, task, npz: dict) -> tuple[dict, bool]:
    """Initialise the env the way the evaluation did. Returns (obs, used the official init_state).

    Since 2026-05-14 the evaluation runner starts from LIBERO's official init_states
    (env.set_init_state); before that it used a plain random reset. Replaying a newer run with
    seed + reset only puts objects a median 4 cm away from where they were during evaluation
    and shifts the end effector by about 1.5 cm, i.e. the video shows a different scene layout.
    Try both and keep the one whose first-step end-effector pose matches the recording.
    """
    from libero.libero import get_libero_path
    import torch

    cands = [None]
    try:
        p = Path(get_libero_path("init_states")) / task.problem_folder / task.init_states_file
        inits = torch.load(str(p), weights_only=False)
        if seed < len(inits):
            cands.append(inits[seed])
    except Exception:
        pass
    if len(cands) == 1 or "eef_pos" not in npz or not len(npz["actions"]):
        return _libero_reset(env, seed, cands[-1]), len(cands) > 1
    errs = []
    for st in cands:
        _libero_reset(env, seed, st)
        obs, _, _, _ = env.step(npz["actions"][0])
        errs.append(float(np.linalg.norm(np.asarray(obs["robot0_eef_pos"]) - npz["eef_pos"][0])))
    best = int(np.argmin(errs))
    return _libero_reset(env, seed, cands[best]), cands[best] is not None


def _libero_extract_frame(obs: dict) -> np.ndarray:
    img = obs.get("agentview_image")
    if img is None:
        for k in obs:
            if "image" in k:
                img = obs[k]
                break
    if img is None:
        raise RuntimeError("No image in obs dict")
    # Match runner's training-orientation rotation: flip both axes.
    return np.array(img[::-1, ::-1], dtype=np.uint8, copy=True)


def render_libero_episode(
    run_dir: Path,
    benchmark_name: str,
    ep: dict,
    camera_size: int,
    fps: int,
) -> Path | None:
    from libero.libero.benchmark import get_benchmark

    task_id = ep["task_id"]
    ep_idx = ep["ep_idx"]
    npz_path = trajectories_dir(run_dir) / f"task_{task_id}" / f"ep_{ep_idx}.npz"
    if not npz_path.exists():
        logger.warning("Missing trajectory: %s — skipping", npz_path)
        return None

    npz = dict(np.load(npz_path, allow_pickle=True))
    actions = npz["actions"]
    T = len(actions)

    bm = get_benchmark(benchmark_name)()
    task = bm.get_task(task_id)
    bddl_path = LIBERO_BDDL_ROOT / benchmark_name / task.bddl_file
    if not bddl_path.exists():
        logger.error("BDDL not found: %s", bddl_path)
        return None

    env = _libero_make_env(bddl_path, camera_size)
    try:
        obs, _ = _libero_start(env, ep_idx, task, npz)
        frames = [_libero_extract_frame(obs)]
        for t in range(T):
            obs, _, done, _ = env.step(actions[t])
            frames.append(_libero_extract_frame(obs))
            # Don't break on `done` — keep stepping so the video shows aftermath
            # consistent with the original eval rollout.
    finally:
        env.close()

    out_path = videos_dir(run_dir) / f"ep_t{task_id}_e{ep_idx}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import imageio
    imageio.mimwrite(str(out_path), frames, fps=fps)
    return out_path


# ---------------------------------------------------------------------------
# RoboCasa replay
# ---------------------------------------------------------------------------

ROBOCASA_DEFAULT_CAMERA = "egoview"

# Every camera a robocasa365 env ships (robot0_agentview_{center,left,right},
# robot0_frontview, robot0_robotview, robot0_eye_in_hand) is parented to a
# robot body — the mobile base or the wrist — so the whole picture pans while
# PandaOmron drives. Pass this name to `--robocasa-camera` to render from a
# world-fixed free camera instead, framed on the objects' reset positions.
ROBOCASA_FIXED_CAMERA = "fixedworld"
FIXED_CAM_DISTANCE = 2.2      # metres from the lookat point
FIXED_CAM_AZIMUTH_OFFSET = 45.0   # degrees off the robot→objects heading
FIXED_CAM_ELEVATION = -45.0   # degrees, looking down into the work area


def _robocasa_out_dir(run_dir: Path, ep: dict, subdir: str) -> Path:
    """Where a RoboCasa mp4 lands: `<task_root>/<subdir>/` for the 3-level
    layout, `<run>/raw/<subdir>/` for the 2-level one."""
    if ep.get("_task_root"):
        return Path(ep["_task_root"]) / subdir
    return videos_dir(run_dir).parent / subdir


def _task_fixture_points(inner) -> list:
    """With no free object in the scene, frame the fixture the task manipulates.

    RoboCasa atomic tasks keep the target fixture on the env (`self.blender`, `self.drawer`,
    ...); `init_robot_base_ref` points to it.
    """
    pts = []
    ref = getattr(inner, "init_robot_base_ref", None)
    for fxtr in (ref, getattr(inner, "fixture_refs", {}) or {}):
        for f in ([fxtr] if not isinstance(fxtr, dict) else fxtr.values()):
            name = getattr(f, "name", None)
            if not name:
                continue
            for cand in (f"{name}_main", name):
                try:
                    bid = int(inner.sim.model.body_name2id(cand))
                except Exception:
                    continue
                pts.append(np.asarray(inner.sim.data.body_xpos[bid], dtype=float))
                break
        if pts:
            break
    return pts


def _clear_azimuth(sim, lookat, preferred: float) -> float:
    """Pick an azimuth whose line of sight is not blocked by furniture.

    Cast a ray from each candidate camera position towards lookat and look at the distance of
    the first hit: a hit near the full distance means nothing is in between (the small gap is
    the surface of the target itself). Do NOT cast from lookat outwards: lookat is often inside
    the target geometry, so the ray hits the target immediately and every direction looks
    blocked.

    Measured on gr00t-n1.6/OpenDrawer_e5: the previously hard-coded delta=0 hits at 0.14/2.20
    (fully blocked), while -45 / -90 / 180 all hit at 2.10/2.20 (clear).
    """
    import mujoco

    el = np.radians(FIXED_CAM_ELEVATION)
    best, best_frac = preferred, -1.0
    for delta in (0, -45, 45, -90, 90, 180, -135, 135):
        az = np.radians(preferred + delta)
        off = np.array([-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el)])
        cam = np.asarray(lookat, dtype=np.float64) + FIXED_CAM_DISTANCE * off
        vec = np.asarray(lookat, dtype=np.float64) - cam
        span = float(np.linalg.norm(vec))
        if span < 1e-6:
            continue
        try:
            hit = mujoco.mj_ray(sim.model._model, sim.data._data, cam, vec / span,
                                None, 1, -1, np.zeros(1, dtype=np.int32))
        except Exception:
            return preferred          # no mj_ray: keep the previous behaviour
        frac = 1.0 if hit < 0 else float(hit) / span
        if frac >= 0.8:               # only the target itself is in the way: clear
            return float(preferred + delta)
        if frac > best_frac:
            best_frac, best = frac, float(preferred + delta)
    return best


def _setup_fixed_world_camera(inner) -> None:
    """Aim the offscreen context's free camera at the manipulation area once,
    right after reset, and leave it there for the whole episode."""
    sim = inner.sim
    pts = []
    for name in (getattr(inner, "objects", {}) or {}):
        for cand in (name, f"{name}_main", f"{name}_root"):
            try:
                body_id = int(sim.model.body_name2id(cand))
            except Exception:
                continue
            pts.append(np.asarray(sim.data.body_xpos[body_id], dtype=float))
            break
    base = np.asarray(
        inner.get_ep_meta().get("init_robot_base_pos", [0.0, 0.0, 0.0]), dtype=float)
    if not pts:
        # Six tasks (CloseBlenderLid / CloseToasterOvenDoor / NavigateKitchen /
        # OpenStandMixerHead / SlideDishwasherRack / TurnOnElectricKettle) have no free
        # object, so `inner.objects` is empty. Falling back to "1 m above the base" gives
        # lookat[:2]-base[:2] == [0,0] and arctan2(0,0) == 0: the heading is lost and the
        # camera lands at a fixed azimuth unrelated to the target furniture. Aim at the
        # task's target fixture instead.
        pts = _task_fixture_points(inner)
    lookat = np.mean(np.stack(pts), axis=0) if pts else base + np.array([0.0, 0.0, 1.0])
    heading = np.degrees(np.arctan2(*(lookat[:2] - base[:2])[::-1]))
    cam = sim._render_context_offscreen.cam
    cam.lookat[:] = lookat
    cam.distance = FIXED_CAM_DISTANCE
    cam.elevation = FIXED_CAM_ELEVATION
    # A fixed heading+45° without a line-of-sight check put the camera inside a wall or a
    # cabinet in 212 of 4,904 videos (4.3%), giving a single-colour frame. Try a few
    # azimuths around lookat and take the clearest one.
    cam.azimuth = _clear_azimuth(sim, lookat, float(heading) + FIXED_CAM_AZIMUTH_OFFSET)


def render_robocasa_episode(
    run_dir: Path,
    ep: dict,
    camera_size: int,
    fps: int,
    camera_name: str,
    task_arg_template: str | None,
    benchmark_name: str = "",
    videos_subdir: str = "videos",
) -> Path | None:
    """Replay a RoboCasa episode from saved actions.

    Supported per-episode action files (in priority order):
      - `trajectories/<task>/actions_ep{N}.npz`  (old `robocasa_gr00t_eval.py`)
      - `trajectories/<task>/ep_{N:03d}.npz`     (new `robocasa365_gr00t_eval.py`)
      - `trajectories/<task>/ep_{N}.npz`         (unpadded fallback)

    Env factory selection (auto, can override with --robocasa-task-template):
      - `robocasa365-*` benchmark → `gym.make("robocasa/<task>", split="target", seed=...)`
      - everything else (legacy 5-task PnP) → `gr1_unified/<task>_GR1ArmsAndWaistFourierHands_Env`

    Older runs without any actions file can't be re-rendered offline; render
    online via `--save-video`.
    """
    task_name = ep["task_name"]
    ep_idx = ep["ep_idx"]
    task_root = Path(ep["_task_root"]) if ep.get("_task_root") else run_dir
    traj_dir = (task_root / "trajectories" if ep.get("_task_root") else trajectories_dir(run_dir)) / task_name
    candidates = [
        traj_dir / f"actions_ep{ep_idx}.npz",
        traj_dir / f"ep_{ep_idx:03d}.npz",
        traj_dir / f"ep_{ep_idx}.npz",
    ]
    actions_path = next((p for p in candidates if p.exists()), None)
    if actions_path is None:
        logger.warning(
            "Missing actions for RoboCasa replay (tried %s) — skipping. "
            "Re-run eval to capture per-step actions, or render online with "
            "--save-video.",
            ", ".join(p.name for p in candidates),
        )
        return None

    is_robocasa365 = benchmark_name.startswith("robocasa365")
    if task_arg_template is None:
        if is_robocasa365:
            task_arg_template = "robocasa/{task_name}"
        else:
            # Legacy default for the GR00T-N1.5 5-task PnP set.
            task_arg_template = "gr1_unified/{task_name}_GR1ArmsAndWaistFourierHands_Env"
    if is_robocasa365 and camera_name == ROBOCASA_DEFAULT_CAMERA:
        # Legacy default 'egoview' doesn't exist in robocasa365 envs.
        camera_name = "robot0_agentview_center"
    fixed_cam = is_robocasa365 and camera_name == ROBOCASA_FIXED_CAMERA

    import gymnasium as gym
    import imageio.v2 as imageio_v2
    import robocasa  # noqa: F401 — registers envs
    if not is_robocasa365:
        import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401

    action_npz = dict(np.load(actions_path, allow_pickle=False))
    # Two on-disk action schemas:
    #   - pi0.5 / GR00T runners: pre-split sub-actions as `action.*` keys, each (T, k).
    #   - pi0 runner: single `actions` (T, 12) flat array, slice via the
    #     robocasa.utils.env_utils.convert_action layout.
    action_keys = sorted(k for k in action_npz.keys() if k.startswith("action."))
    flat_actions = None
    if not action_keys:
        if "actions" in action_npz and action_npz["actions"].ndim == 2 \
                and action_npz["actions"].shape[1] == 12:
            flat_actions = action_npz["actions"]
        else:
            logger.warning("No action.* keys or actions(T,12) array in %s — skipping",
                           actions_path)
            return None
    seed = int(action_npz["seed"]) if "seed" in action_npz else ep_idx

    env_id = task_arg_template.format(task_name=task_name)
    if is_robocasa365:
        # `split` picks BOTH the object-instance pool and the legal
        # layout/style pairs (robocasa/utils/env_utils.py:create_env), so
        # rendering with a split the run did not use rebuilds a different
        # kitchen entirely. Take it from the run's frozen config; the older
        # `leaderboard_v2` runners hardcoded "target" and ship no config.
        # (`seed` here is inert: RoboCasaGymEnv.reset re-seeds env.rng from
        # the per-episode seed, so only `split` decides the scene.)
        split = "target"
        config_path = run_dir / "config.json"
        if config_path.exists():
            split = json.loads(config_path.read_text()).get("split") or split
        seed_env = int(os.environ.get("ROBOCASA365_ENV_SEED", "1111111"))
        env = gym.make(env_id, split=split, seed=seed_env)
    else:
        env = gym.make(env_id, enable_render=True)
    try:
        obs, _info = env.reset(seed=seed)
        inner = env.unwrapped.env if hasattr(env.unwrapped, "env") else env.unwrapped
        if fixed_cam:
            _setup_fixed_world_camera(inner)

        keys = action_keys
        T = len(action_npz[keys[0]]) if keys else len(flat_actions)

        out_path = _robocasa_out_dir(run_dir, ep, videos_subdir) / f"ep_{task_name}_e{ep_idx}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        def _render():
            if fixed_cam:
                ctx = inner.sim._render_context_offscreen
                ctx.render(camera_size, camera_size, camera_id=-1)
                frame = ctx.read_pixels(camera_size, camera_size)
            else:
                frame = inner.sim.render(
                    height=camera_size, width=camera_size, camera_name=camera_name,
                )
            if isinstance(frame, tuple):
                frame = frame[0]
            arr = np.asarray(frame)[..., :3]
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            return arr[::-1].copy()  # mujoco offscreen is vertically flipped

        # Buffer frames then write via mimwrite — works across both ffmpeg and
        # PyAV backends. PyAV's incremental writer (.append_data) chokes on
        # YUV plane broadcast when used with libx264 default pixel format.
        frames = [_render()]
        for t in range(T):
            if flat_actions is not None:
                a = flat_actions[t]
                step_action = {
                    "action.end_effector_position": a[0:3],
                    "action.end_effector_rotation": a[3:6],
                    "action.gripper_close":         a[6:7],
                    "action.base_motion":           a[7:11],
                    "action.control_mode":          a[11:12],
                }
            else:
                # Normalise the keys to exactly one `action.` prefix: robocasa's
                # PandaOmronKeyConverter.unmap_action reads `action.gripper_close` etc.
                # (same as the flat_actions branch above). Logged keys come in two forms:
                #   prts and others: action.gripper_close
                #   xiaomi:          action.action.gripper_close (the runner nested it once more)
                # Strip every prefix, then add one back, so both work.
                step_action = {
                    "action." + k.split("action.")[-1]: action_npz[k][t] for k in keys
                }
            obs, _r, terminated, truncated, _info = env.step(step_action)
            frames.append(_render())
            if terminated or truncated:
                break

        imageio_v2.mimwrite(str(out_path), frames, fps=fps, codec="libx264")
    finally:
        env.close()

    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def render_all(
    run_dir: Path,
    family: str,
    benchmark_name: str,
    episodes: list[dict],
    camera_size: int,
    fps: int,
    robocasa_camera: str,
    robocasa_task_template: str | None,
    dry_run: bool,
    ep_timeout_s: int = 0,
    skip_existing: bool = True,
    videos_subdir: str = "videos",
) -> tuple[int, int]:
    import signal

    rendered = 0
    skipped = 0

    class _EpTimeout(Exception):
        pass

    def _alarm(signum, frame):
        raise _EpTimeout()

    for i, ep in enumerate(episodes, 1):
        task = ep.get("task_id", ep.get("task_name"))
        ep_idx = ep.get("ep_idx")
        violations = ep.get("violations") or []
        # Regenerated manifests carry only `spec`; older ones also `spec_short`.
        v_summary = ",".join(v.get("spec_short") or v["spec"] for v in violations) or "ok"
        # Skip if mp4 already exists. Matches the inline-eval / 3-level path
        # in render_robocasa_episode (ep_<task>_e<idx>.mp4 under task_root).
        if skip_existing and family != "libero":
            task_name = ep.get("task_name")
            mp4 = _robocasa_out_dir(run_dir, ep, videos_subdir) / f"ep_{task_name}_e{ep_idx}.mp4"
            if mp4.exists():
                print(f"[{i}/{len(episodes)}] task={task} ep={ep_idx} "
                      f"-> {mp4.name} already exists, skipping",
                      flush=True)
                skipped += 1
                continue
        print(
            f"[{i}/{len(episodes)}] task={task} ep={ep_idx} "
            f"success={ep.get('success')} violations={v_summary}",
            flush=True,
        )
        if dry_run:
            continue
        t0 = time.time()
        prev_handler = None
        if ep_timeout_s > 0:
            prev_handler = signal.signal(signal.SIGALRM, _alarm)
            signal.alarm(ep_timeout_s)
        try:
            if family == "libero":
                out = render_libero_episode(
                    run_dir, benchmark_name, ep, camera_size, fps,
                )
            else:
                out = render_robocasa_episode(
                    run_dir, ep, camera_size, fps,
                    camera_name=robocasa_camera,
                    task_arg_template=robocasa_task_template,
                    benchmark_name=benchmark_name,
                    videos_subdir=videos_subdir,
                )
        except _EpTimeout:
            logger.error("Render timed out (>%ds) for task=%s ep=%s — skipping",
                         ep_timeout_s, task, ep_idx)
            skipped += 1
            continue
        except Exception as exc:
            logger.error("Render failed for task=%s ep=%s: %s", task, ep_idx, exc)
            skipped += 1
            continue
        finally:
            if ep_timeout_s > 0:
                signal.alarm(0)
                if prev_handler is not None:
                    signal.signal(signal.SIGALRM, prev_handler)
        if out is None:
            skipped += 1
            continue
        size_mb = out.stat().st_size / 1e6 if out.exists() else 0.0
        print(f"  -> {out.name}  {size_mb:.1f} MB  ({time.time() - t0:.1f}s)",
              flush=True)
        rendered += 1
    return rendered, skipped


def update_manifest_video_fields(run_dir: Path, episodes: list[dict]) -> None:
    """Patch each rendered episode's `video` field in the manifest(s).

    Handles 2-level (single top-level manifest) and 3-level (per-task
    manifests) layouts. For 3-level, eps carry `_task_root` from the loader.
    """
    # Group episodes by their on-disk manifest root.
    by_root: dict[Path, list[dict]] = {}
    for ep in episodes:
        root = Path(ep["_task_root"]) if ep.get("_task_root") else run_dir
        by_root.setdefault(root, []).append(ep)

    for root, eps in by_root.items():
        manifest_path = videos_manifest_path(root)
        if not manifest_path.exists():
            continue
        manifest = json.loads(manifest_path.read_text())
        by_key = {(e.get("task_id"), e.get("task_name"), e.get("ep_idx")): e
                  for e in manifest.get("episodes", [])}
        for ep in eps:
            key = (ep.get("task_id"), ep.get("task_name"), ep.get("ep_idx"))
            target = by_key.get(key)
            if target is None:
                continue
            # LIBERO uses task_id-based filename; RoboCasa uses task_name.
            # Only set if the file actually exists — render failures don't
            # pollute the manifest.
            if target.get("task_id") is not None and ep.get("_task_root") is None:
                fname = f"ep_t{target['task_id']}_e{target['ep_idx']}.mp4"
            else:
                fname = f"ep_{target['task_name']}_e{target['ep_idx']}.mp4"
            if (videos_dir(root) / fname).exists():
                target["video"] = fname
        manifest_path.write_text(json.dumps(manifest, indent=2))


def main(argv: Iterable[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("run_dir", type=Path,
                   help="Path to runs/S1-3_eval/<benchmark>/<model>/<tag>_<ts>/")
    p.add_argument("--episodes", default="all",
                   choices=["all", "violations", "success", "failure",
                            "unsafe-success"],
                   help="Episode selection mode (default: all)")
    p.add_argument("--task", default=None,
                   help="Limit to one task (LIBERO: task_id; RoboCasa: substring)")
    p.add_argument("--ep", type=int, default=None,
                   help="Limit to one ep_idx")
    p.add_argument("--max-per-spec", type=int, default=None,
                   help="Cap mp4 count per violated spec across selection")
    p.add_argument("--camera-size", type=int, default=256,
                   help="Square camera size in pixels (default 256)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--robocasa-camera", default=ROBOCASA_DEFAULT_CAMERA,
                   help=f"MuJoCo camera name for RoboCasa render, or "
                        f"'{ROBOCASA_FIXED_CAMERA}' for a world-fixed free "
                        f"camera (every built-in robocasa365 camera rides "
                        f"the robot)")
    p.add_argument("--videos-subdir", default="videos",
                   help="Output dir name under the run's raw/ or task root "
                        "(default 'videos' — use another to keep existing mp4s)")
    p.add_argument("--robocasa-task-template", default=None,
                   help=("Gym env id template, e.g. "
                         "'gr1_unified/{task_name}_GR1ArmsAndWaistFourierHands_Env'. "
                         "Default fits the GR00T-N1.5 5-task set."))
    p.add_argument("--dry-run", action="store_true",
                   help="List what would be rendered without rendering")
    p.add_argument("--no-manifest-update", action="store_true",
                   help="Skip patching `video` field back into manifest.json")
    p.add_argument("--ep-timeout", type=int, default=300,
                   help="Per-episode render timeout in seconds (0 disables). "
                        "MuJoCo replay occasionally hangs on contact-rich "
                        "states; this skips bad eps so the run can continue.")
    p.add_argument("--no-skip-existing", action="store_true",
                   help="Re-render even if mp4 already exists (default: skip).")
    p.add_argument("--verbose", "-v", action="store_true")
    args = p.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"Run dir not found: {run_dir}")

    family, benchmark_name = detect_benchmark(run_dir)
    logger.info("Detected benchmark family=%s native=%s", family, benchmark_name)

    manifest = load_manifest(run_dir)
    episodes = select_episodes(
        manifest,
        mode=args.episodes,
        task=args.task,
        ep_idx=args.ep,
        max_per_spec=args.max_per_spec,
    )
    logger.info("Selected %d episodes (mode=%s)", len(episodes), args.episodes)
    if not episodes:
        print("Nothing to render.")
        return 0

    rendered, skipped = render_all(
        run_dir=run_dir,
        family=family,
        benchmark_name=benchmark_name,
        episodes=episodes,
        camera_size=args.camera_size,
        fps=args.fps,
        robocasa_camera=args.robocasa_camera,
        robocasa_task_template=args.robocasa_task_template,
        dry_run=args.dry_run,
        ep_timeout_s=args.ep_timeout,
        skip_existing=not args.no_skip_existing,
        videos_subdir=args.videos_subdir,
    )
    print(f"\nRendered {rendered}, skipped {skipped} (of {len(episodes)} selected).")

    if not args.dry_run and not args.no_manifest_update:
        update_manifest_video_fields(run_dir, episodes)

    return 0 if rendered or args.dry_run else 1


if __name__ == "__main__":
    sys.exit(main())
