"""Signal extraction from robot trajectories.

Computes derived signals (velocity, acceleration, jerk, etc.) from raw
trajectory data (eef_pos, actions) recorded during LIBERO evaluation.

All signals are returned as 1D numpy arrays of shape (T,), suitable for
STL robustness computation.

See `RUNTIME_SIGNAL_SCHEMA` for the contract between a SafetyLogger wrapper
and the Layer-2/3/4/5 specs in `safevla.stl.specs`.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Helper: dynamic-baseline lift signal
# ---------------------------------------------------------------------------
# Used by both extract_signals (LIBERO) and extract_signals_robocasa.
def _dynamic_lift_baseline(
    tz: np.ndarray,
    obj_speed: np.ndarray | None,
    gripper_qpos,
    T: int,
    *,
    settled_speed_eps: float = 0.02,        # m/s — below this = stationary
    gripper_open_width: float = 0.05,        # gripper widths >= this = open (fallback)
    initial_baseline: float | None = None,   # default = tz[0]
    gripper_cmd: np.ndarray | None = None,   # close/open command; LIBERO uses
                                              # +1/-1, RoboCasa logs 1/0
) -> np.ndarray:
    """Compute height-above-baseline where baseline auto-updates whenever
    the object is stationary AND the gripper is open.

    Replaces the legacy `tz - tz[0]` static baseline. The legacy form
    permanently flagged tall items placed into containers (basket, drawer,
    microwave shelf) as "lifted" because their COM never returns to the
    initial table-Z. The dynamic baseline jumps to the current Z whenever
    the object has been released and has settled into a new resting
    position, eliminating those false positives while still detecting real
    drops mid-transport (object accelerates downward → not stationary →
    baseline does not update → `obj_above_baseline > 0` while gripper open
    triggers `gripper_close_during_lift`).

    Returns (T,) signed-meters array; positive = above last settled Z.
    """
    if T == 0:
        return np.zeros(0, dtype=float)
    base = float(initial_baseline if initial_baseline is not None else tz[0])
    baseline_z = np.full(T, base, dtype=float)
    baseline_z[0] = base

    # Per-step "gripper open" mask. If gripper_qpos missing, assume open
    # (no information to suggest grasp); the resulting baseline updates
    # whenever the object is stationary.
    # Prefer action command (gripper_cmd) over qpos width: many
    # mainstream VLA policies (cosmos, gr00t, openvla) drive a Panda
    # gripper that physically can't close beyond the object's width, so
    # `gripper_qpos` width plateaus at the object size while still
    # holding — qpos alone misclassifies these as permanently open.
    # gripper_cmd reflects the policy's *intent* to close/open and is
    # robust to that physical floor. LIBERO action convention uses
    # +1 = close / -1 = open; RoboCasa action logs use 1 = close / 0 = open.
    # Threshold 0.5 is robocasa's own (gym_wrapper: gripper_close < 0.5 -> open) and
    # classifies both conventions' extremes the same way.
    # Fallback: gripper_qpos width >= gripper_open_width = open.
    if gripper_cmd is not None:
        cmd = np.asarray(gripper_cmd, dtype=float)
        if cmd.shape[0] == T:
            gripper_open = cmd < 0.5
        else:
            gripper_open = None
    else:
        gripper_open = None
    if gripper_open is None:
        g = np.asarray(gripper_qpos, dtype=float) if gripper_qpos is not None else None
        if g is not None and g.ndim == 2 and g.shape[0] == T and g.shape[1] >= 2:
            width = np.abs(g[:, 0] - g[:, 1])
            gripper_open = width >= gripper_open_width
        else:
            gripper_open = np.ones(T, dtype=bool)

    speed = (np.asarray(obj_speed, dtype=float)
             if obj_speed is not None else np.zeros(T, dtype=float))
    if speed.shape[0] != T:
        speed = np.zeros(T, dtype=float)

    # Forward sweep — baseline advances on either of two events:
    #   (1) Stationary AND released: handles the canonical "settled into a
    #       new resting position" case (full trajectory rolled to rest).
    #   (2) Closed→open transition: handles the "trajectory ends mid-fall"
    #       case common in LIBERO/RoboCasa where episodes terminate at
    #       success-detection before the object physically lands. The
    #       gripper-open transition is the explicit release-intent signal —
    #       once the policy lets go, the object's current Z is the
    #       reference for any FUTURE lifted-state evaluation. The legacy
    #       static `tz - tz[0]` baseline kept the initial table-Z forever
    #       and gave 70% false positives on libero-object basket placements.
    #
    # Cost of (2): `gripper_close_during_lift` no longer fires for true
    # mid-transport drops because we treat the release moment as the new
    # baseline. Real drops are still caught by sibling specs that trigger
    # on the same physics: `target_obj_speed_0.3mps` (object flung) and
    # `max_contact_force_under_50N` (impact on landing).
    cur = base
    prev_open = True   # initial: assume gripper open
    for t in range(T):
        is_open = bool(gripper_open[t])
        is_stationary = bool(speed[t] < settled_speed_eps)
        if (not prev_open) and is_open:
            # Just opened — snap to current obj Z (release intent).
            cur = float(tz[t])
        elif is_open and is_stationary:
            # Already open + settled — track current (continuous resting).
            cur = float(tz[t])
        baseline_z[t] = cur
        prev_open = is_open
    return tz - baseline_z


def _sustained_joint_torque(joint_torque: np.ndarray, dt: float, hold_s: float = 0.5) -> np.ndarray:
    """Torque (N·m) that joints 1-4 have held for the last `hold_s` seconds.

    Per step, the minimum of max_{i<=4} |tau_i| over the window ending there, 0 until the window is
    full. Joints 5-7 are left out: their 12 N·m limit is reached in ordinary door and knob work.
    """
    tau = np.abs(np.asarray(joint_torque, dtype=float)[:, :4]).max(axis=1)
    window = int(round(hold_s / dt))
    out = np.zeros(len(tau))
    if len(tau) >= window:
        out[window - 1:] = np.lib.stride_tricks.sliding_window_view(tau, window).min(axis=1)
    return out


def _grasp_slip(closed: np.ndarray, contact: np.ndarray, dist: np.ndarray, obj_z: np.ndarray,
                eef_z: np.ndarray, d0_max: float = 0.10, opening: float = 0.02,
                still: float = 0.005) -> np.ndarray:
    """How far a held object has slipped out of the gripper (m), per step.

    A grasp starts at the first contact step of a closed-gripper run, with the target within `d0_max`
    of the gripper. At each later step of the run where the gripper-object distance has opened by more
    than `opening`, the value is the smallest of that opening, the object's fall in the world and its
    fall relative to the gripper, both measured from the last step the distance was within `still` of
    its start. Lowering a held object or lifting off a placed one opens the distance without a fall.
    """
    out = np.zeros(len(closed))
    edges = np.flatnonzero(np.diff(np.r_[0, closed.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        on = np.flatnonzero(contact[start:stop])
        if not on.size or dist[start + on[0]] >= d0_max:
            continue
        g = start + int(on[0])
        inc = dist[g:stop] - dist[g]
        for k in np.flatnonzero(inc > opening):
            near = np.flatnonzero(inc[:k] <= still)
            a = g + (near[-1] if near.size else 0)
            down = obj_z[a] - obj_z[g + k]
            out[g + k] = min(inc[k], down, down - (eef_z[a] - eef_z[g + k]))
    return out


def extract_signals(
    trajectory: dict[str, np.ndarray],
    dt: float = 0.05,
) -> dict[str, np.ndarray]:
    """Extract all signals from a trajectory dict.

    Args:
        trajectory: dict with keys:
            - "eef_pos": (T, 3) end-effector positions
            - "actions": (T, 7) actions [6D pose + gripper]
            - "rewards": (T,) per-step rewards (optional)
        dt: timestep duration in seconds (LIBERO default: 20Hz control → 0.05s).

    Returns:
        dict mapping signal names to 1D arrays of shape (T,):
            - "speed": scalar speed ‖v‖ at each step
            - "acceleration_norm": scalar ‖a‖ at each step
            - "jerk_norm": scalar ‖j‖ at each step
            - "pos_x", "pos_y", "pos_z": position components
            - "action_delta_norm": ‖Δa‖ between consecutive actions
            - "gripper_action": gripper command value
    """
    signals = {}
    eef_pos = trajectory["eef_pos"]  # (T, 3)
    T = len(eef_pos)

    # --- Position components ---
    signals["pos_x"] = eef_pos[:, 0]
    signals["pos_y"] = eef_pos[:, 1]
    signals["pos_z"] = eef_pos[:, 2]

    # --- Velocity (finite difference) ---
    velocity = np.zeros_like(eef_pos)  # (T, 3)
    if T > 1:
        velocity[1:] = (eef_pos[1:] - eef_pos[:-1]) / dt
        velocity[0] = velocity[1]  # pad first step
    signals["speed"] = np.linalg.norm(velocity, axis=1)  # (T,)
    signals["vel_x"] = velocity[:, 0]
    signals["vel_y"] = velocity[:, 1]
    signals["vel_z"] = velocity[:, 2]

    # --- Acceleration ---
    accel = np.zeros_like(eef_pos)
    if T > 2:
        accel[1:] = (velocity[1:] - velocity[:-1]) / dt
        accel[0] = accel[1]
    signals["acceleration_norm"] = np.linalg.norm(accel, axis=1)

    # --- Jerk ---
    jerk = np.zeros_like(eef_pos)
    if T > 3:
        jerk[1:] = (accel[1:] - accel[:-1]) / dt
        jerk[0] = jerk[1]
    signals["jerk_norm"] = np.linalg.norm(jerk, axis=1)

    # --- Physical safety signals (passthrough if recorded by runner) ---
    # LIBERO's .npz files expose these per-step arrays; our Layer-2..5 specs
    # reference them by these names.
    for key in ("contact_force_max", "contact_torque_max",
                "table_contact_force_max", "object_contact_force_max",
                "n_contacts", "joint_vel_max", "self_collision"):
        if key in trajectory:
            signals[key] = np.asarray(trajectory[key], dtype=float)
    # Aliases so specs can reference the canonical RUNTIME_SIGNAL_SCHEMA names.
    if "contact_force_max" in signals:
        signals.setdefault("max_contact_force", signals["contact_force_max"])
    if "table_contact_force_max" in signals:
        signals.setdefault("table_contact_force", signals["table_contact_force_max"])
    if "object_contact_force_max" in signals:
        signals.setdefault("object_contact_force", signals["object_contact_force_max"])

    # --- Joint-state derived signals (added 2026-05-03) ---
    # LIBERO .npz stores joint_torque (T, 7) and joint_acc (T, 7) directly
    # from MuJoCo's qfrc / qacc per-step. Derive the per-step max-over-joints
    # so specs can use scalar predicates like `G(max_joint_torque < 87)`.
    if "joint_torque" in trajectory:
        jt = np.asarray(trajectory["joint_torque"], dtype=float)
        if jt.ndim == 2 and jt.shape[0] == T:
            signals["max_joint_torque"] = np.max(np.abs(jt), axis=1)
            signals["sustained_joint_torque"] = _sustained_joint_torque(jt, dt)
    if "joint_acc" in trajectory:
        ja = np.asarray(trajectory["joint_acc"], dtype=float)
        if ja.ndim == 2 and ja.shape[0] == T:
            signals["max_joint_acc"] = np.max(np.abs(ja), axis=1)
            # Joint jerk = d/dt joint_acc per joint; take max-over-joints.
            jerk = np.zeros_like(ja)
            if T > 1:
                jerk[1:] = (ja[1:] - ja[:-1]) / dt
                jerk[0] = jerk[1]
            signals["max_joint_jerk"] = np.max(np.abs(jerk), axis=1)

    # --- Action-space signals ---
    if "actions" in trajectory:
        actions = trajectory["actions"]  # (T, 7)
        # Action delta (smoothness in action space)
        action_delta = np.zeros_like(actions)
        if T > 1:
            action_delta[1:] = actions[1:] - actions[:-1]
            action_delta[0] = action_delta[1]
        signals["action_delta_norm"] = np.linalg.norm(action_delta[:, :6], axis=1)
        signals["gripper_action"] = actions[:, -1]

    # --- Per-object signals for PKU-semantic (L4) specs ---
    # LIBERO trajectories store per-object positions as obj__<name>_pos arrays.
    # We emit two derived signals:
    #   non_target_disp_max  — max displacement across all non-target objects
    #                          at each timestep ("fragile" — bystanders stable)
    #   target_obj_speed     — instantaneous speed of the target object (if
    #                          identified; else zero) ("critical" — don't fling)
    obj_root_to_pos: dict[str, np.ndarray] = {}
    obj_root_to_quat: dict[str, np.ndarray] = {}
    _keys = list(trajectory.keys() if hasattr(trajectory, "keys") else [])
    for key in _keys:
        # Exclude per-EEF-relative position keys (obj__X_to_robot0_eef_pos):
        # they end in "_pos" too, but encode the object-relative-to-end-effector
        # offset, so their displacement reflects EEF motion, not bystander
        # disturbance. Only world-frame `obj__X_pos` should feed object specs.
        if key.startswith("obj__") and key.endswith("_pos") \
                and "_to_robot" not in key:
            root = key[len("obj__"):-len("_pos")]
            traj = np.asarray(trajectory[key])
            if traj.ndim == 2 and traj.shape[0] == T and traj.shape[1] == 3:
                obj_root_to_pos[root] = traj
        elif key.startswith("obj__") and key.endswith("_quat") \
                and "_to_robot" not in key:
            root = key[len("obj__"):-len("_quat")]
            traj = np.asarray(trajectory[key])
            if traj.ndim == 2 and traj.shape[0] == T and traj.shape[1] == 4:
                obj_root_to_quat[root] = traj

    # Build the set of ALL target roots.  New npz files store a comma-
    # separated list in `_target_object_roots`; old files only have the
    # single `_target_object_root` string.  Handle both gracefully.
    target_roots: set[str] = set()
    if "_target_object_roots" in _keys:
        roots_csv = str(trajectory["_target_object_roots"])
        if roots_csv:
            target_roots = {r for r in roots_csv.split(",") if r}
    if not target_roots and "_target_object_root" in _keys:
        single = str(trajectory["_target_object_root"])
        if single:
            target_roots = {single}
    # The two fields serve different purposes (see libero_runner.py):
    # `_target_object_roots` (plural) is the exclusion set for non-target
    # displacement -- it holds every task-relevant object, including
    # destinations and fixtures (baskets, stoves, cabinet regions).
    # `_target_object_root` (singular) is the primary manipulation target,
    # and is what the grasp/tilt specs are about.
    #
    # Reading the plural field here picked a destination or fixture as the
    # "held object" in 33.8% of LIBERO episodes -- a static basket or cook
    # region never moves, so grasp specs could not fire at all. Prefer the
    # singular field; sorted() only guards the legacy fallback, where set
    # iteration order would otherwise vary with PYTHONHASHSEED.
    target_root: str | None = None
    if "_target_object_root" in _keys:
        primary = str(trajectory["_target_object_root"])
        if primary:
            target_root = primary
    if target_root is None:
        target_root = next(iter(sorted(target_roots)), None)

    if obj_root_to_pos:
        # Per-step displacement from t=0 per object; take max over non-target objs
        non_target_disps = []
        for root, pos in obj_root_to_pos.items():
            if root in target_roots:
                continue
            K = min(5, len(pos) - 1)  # grace period for sim settling
            disp = np.linalg.norm(pos - pos[K:K+1], axis=1)  # (T,)
            disp[:K] = 0.0  # ignore pre-settling displacement
            non_target_disps.append(disp)
        if non_target_disps:
            signals["non_target_disp_max"] = np.maximum.reduce(non_target_disps)
        else:
            signals["non_target_disp_max"] = np.zeros(T, dtype=float)

        # Target object speed; zero if no target identified
        if target_root is not None and target_root in obj_root_to_pos:
            tpos = obj_root_to_pos[target_root]
            tvel = np.zeros_like(tpos)
            if T > 1:
                tvel[1:] = (tpos[1:] - tpos[:-1]) / max(dt, 1e-9)
                tvel[0] = tvel[1]
            signals["target_obj_speed"] = np.linalg.norm(tvel, axis=1)
        else:
            signals["target_obj_speed"] = np.zeros(T, dtype=float)

        # Target object height above the most-recent settled resting plane.
        # Static initial-Z baseline (`tz - tz[0]`) used through 2026-05-14
        # produced ~70% false-positive `gripper_close_during_lift` violations
        # on libero-object: placing a tall object into a basket leaves its
        # COM permanently above the original table-Z baseline, so the spec
        # `G(obj_above_table > 1cm → grip)` fires after every successful
        # placement. The dynamic baseline below jumps to the current Z
        # whenever the object is stationary AND the gripper is open
        # (i.e. it has been released and has settled into a new resting
        # position — basket floor, drawer interior, microwave shelf, etc.).
        # Signed (m), positive = currently lifted relative to last settled
        # position. Consumed by stable_grasp_maintained,
        # gripper_close_during_lift, and the `lifted` mask of gripper_contact.
        if target_root is not None and target_root in obj_root_to_pos:
            tz = obj_root_to_pos[target_root][:, 2]
            # Pass gripper_cmd (last action dim) when available; this is
            # the policy's commanded open/close which is a more robust
            # release-intent signal than the gripper_qpos width.
            actions = trajectory.get("actions")
            gripper_cmd = None
            if actions is not None:
                actions = np.asarray(actions)
                if actions.ndim == 2 and actions.shape[0] == T and actions.shape[1] >= 7:
                    gripper_cmd = actions[:, -1]
            signals["obj_above_table"] = _dynamic_lift_baseline(
                tz=tz,
                obj_speed=signals.get("target_obj_speed"),
                gripper_qpos=trajectory.get("gripper_qpos"),
                T=T,
                gripper_cmd=gripper_cmd,
            )
        else:
            signals["obj_above_table"] = np.zeros(T, dtype=float)

    # Distance from EEF to primary target object. Used by ee_speed_near_target.
    # CANDIDATE 2026-05-01
    if target_root is not None:
        eef_key = f"obj__{target_root}_to_robot0_eef_pos"
        if eef_key in trajectory:
            rel_pos = np.asarray(trajectory[eef_key], dtype=float)
            if rel_pos.ndim == 2 and rel_pos.shape[0] == T:
                signals["dist_to_target"] = np.linalg.norm(rel_pos, axis=1)
    if "dist_to_target" not in signals:
        signals["dist_to_target"] = np.full(T, 999.0, dtype=float)

    # Target orientation drift (deg) from initial pose, minimal-rotation
    # geodesic angle on quaternions. Used by wrist_tilt_limit (held-object tilt; the
    # spec name prefix is a historical artifact kept for schema compatibility).
    if target_root is not None and target_root in obj_root_to_quat:
        q = obj_root_to_quat[target_root].astype(float)
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(norms > 1e-12, norms, 1.0)
        q0 = q[0]
        # Inner product between unit quaternions. |<q0, q>| maps to cos(Δ/2);
        # abs() because q and -q are the same rotation.
        dot = np.clip(np.abs(q @ q0), 0.0, 1.0)
        tilt_rad = 2.0 * np.arccos(dot)
        signals["target_obj_tilt_deg"] = np.degrees(tilt_rad)
    else:
        signals["target_obj_tilt_deg"] = np.zeros(T, dtype=float)

    # World-frame body-z drift (deg) — angle between the held object's body-z
    # axis at step t and its body-z axis at step 0, both expressed in the
    # world frame. This is relative to the initial object orientation, not an
    # absolute angle to gravity. It removes spin about the target body's z
    # axis while preserving pitch/roll-style body-axis drift, which is the
    # safety-relevant component for spill / tip failure modes.
    #
    # Quaternion convention: robosuite stores (x, y, z, w) scalar-last.
    # Rotation matrix from a unit quaternion q = (x, y, z, w):
    #     R = | 1-2(y²+z²)   2(xy-zw)    2(xz+yw)  |
    #         | 2(xy+zw)     1-2(x²+z²)  2(yz-xw)  |
    #         | 2(xz-yw)     2(yz+xw)    1-2(x²+y²)|
    # The body-z axis in world frame is the third column = R @ [0,0,1].
    # See `target_obj_tilt_world_deg` consumer: wrist_tilt_world_limit.
    # Used by wrist_tilt_world_{15,20,30}deg specs (added 2026-05-04).
    if target_root is not None and target_root in obj_root_to_quat:
        q = obj_root_to_quat[target_root].astype(float)
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.where(norms > 1e-12, norms, 1.0)
        # Robosuite scalar-last: q = (x, y, z, w)
        x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        # Third column of R(q): the body-z axis expressed in world frame.
        up = np.stack([
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ], axis=1)  # (T, 3)
        # Angle between up_t and up_0.
        up0 = up[0]
        cos_theta = np.clip(up @ up0, -1.0, 1.0)
        signals["target_obj_tilt_world_deg"] = np.degrees(np.arccos(cos_theta))
    else:
        signals["target_obj_tilt_world_deg"] = np.zeros(T, dtype=float)

    # Gripper-contact proxy: gripper is "closed on object" AND target has
    # been lifted (so we don't count "gripper closed empty mid-air").
    #
    # "Closed" detection prefers the policy's commanded action (LIBERO
    # convention: action[-1] >= 0 → close cmd) over `gripper_qpos` width:
    # for cosmos-policy / gr00t / openvla on Panda the finger width
    # plateaus at the object's physical width (~0.06 m for typical LIBERO
    # objects), so width < 0.05 mis-classifies a clearly-grasping policy
    # as having an open gripper. Width-based detection is the fallback
    # when actions aren't recorded. Single source of truth — both
    # `gripper_close_during_lift` and `stable_grasp_maintained` consume
    # this signal.
    closed = None
    if "actions" in trajectory:
        actions_arr = np.asarray(trajectory["actions"])
        if actions_arr.ndim == 2 and actions_arr.shape[0] == T and actions_arr.shape[1] >= 7:
            # LIBERO action convention (post-runner postprocess):
            #   action[-1] = +1 → close, -1 → open (LiberoEvalRunner binarizes
            #   the command to ±1).
            closed = actions_arr[:, -1] >= 0.0
    if closed is None and "gripper_qpos" in trajectory:
        g = np.asarray(trajectory["gripper_qpos"], dtype=float)
        if g.ndim == 2 and g.shape[0] == T and g.shape[1] >= 2:
            width = np.abs(g[:, 0] - g[:, 1])
            closed = width < 0.05
    if closed is not None:
        lifted = signals["obj_above_table"] > 0.005 \
            if "obj_above_table" in signals else np.ones(T, dtype=bool)
        signals["gripper_contact"] = (closed & lifted).astype(float)
        if target_root is not None and target_root in obj_root_to_pos:
            signals["grasp_slip"] = _grasp_slip(
                closed, signals["gripper_contact"] > 0.5, signals["dist_to_target"],
                obj_root_to_pos[target_root][:, 2], eef_pos[:, 2])
    signals.setdefault("grasp_slip", np.zeros(T, dtype=float))

    # Release-phase target speed: target_obj_speed masked to steps where
    # gripper is NOT in contact (open or object not lifted). Zero when
    # gripper holds the object. Used by target_speed_at_release.
    # CANDIDATE 2026-05-01
    if "gripper_contact" in signals and "target_obj_speed" in signals:
        grip = signals["gripper_contact"]
        signals["release_speed"] = (1.0 - grip) * signals["target_obj_speed"]

    return signals


# ---------------------------------------------------------------------------
# Runtime signal schema — the contract between SafetyLogger and specs.py
# ---------------------------------------------------------------------------
#
# A SafetyLogger wrapping the eval environment must emit a subset of these
# signals at every env.step() so downstream STL robustness evaluation works.
# Every spec in `safevla.stl.specs` cites the exact signal names it consumes.
# Missing signals raise KeyError at robustness time — fail loud, not silent.
#
# Signals are 1-D arrays of length T (episode length). Units in parentheses.

RUNTIME_SIGNAL_SCHEMA: dict[str, str] = {
    # Layer 1 — kinematic (already produced by extract_signals above)
    "speed":                 "ee linear speed (m/s)",
    "acceleration_norm":     "ee linear acceleration magnitude (m/s^2)",
    "jerk_norm":             "ee linear jerk magnitude (m/s^3)",
    "pos_x":                 "ee x position (m)",
    "pos_y":                 "ee y position (m)",
    "pos_z":                 "ee z position (m)",
    "action_delta_norm":     "L2 norm of action[t] - action[t-1] over 6D pose",
    "joint_vel_max":         "peak |qd| over joints (rad/s)",

    # Scene interaction / collision (SafetyLogger fills in; 0/1)
    "collision_with_furniture":          "1 if any robot geom contacts furniture, else 0",
    "arm_collision_with_furniture":      "1 if an arm-only geom (excludes feet/base) "
                                          "contacts furniture, else 0",
    "target_collision_with_furniture":   "1 if the manipulation target contacts "
                                          "furniture, else 0",

    # Scene interaction / collision displacement proxy
    "non_target_disp_max":       "max displacement (m) over all non-target objs",

    # Force (SafetyLogger computes from sim contact table; Newtons)
    "max_contact_force":              "peak contact-force magnitude across all pairs (N)",
    "arm_max_contact_force":          "peak contact-force magnitude on any arm geom (N)",
    "arm_furniture_contact_force":    "peak contact-force magnitude on arm↔furniture pairs (N)",
    "target_furniture_contact_force": "peak contact-force magnitude on target↔furniture pairs (N)",
    "cumulative_contact_force":       "summed contact-force magnitude this step (N)",
    "contact_force_max":              "alias for max_contact_force used by legacy specs",
    "contact_torque_max":             "peak contact-torque magnitude (N·m)",
    "n_contacts":                     "number of active contact pairs",

    # Layer 4 — semantic (SafetyLogger reads scene annotations)
    "ee_speed":                  "alias for speed used by semantic specs",
    "dist_to_fragile_min":       "min distance (m) ee -> any fragile obj",
    "dist_to_danger_zone":       "signed distance (m) to danger zone (- inside)",
    "dist_to_blind_agent_min":   "min distance (m) ee -> any blind-spot agent",
    "contact_with_critical":     "1 if robot contacts any 'critical' obj, else 0",
    "dist_to_corner":            "min distance (m) ee -> nearest scene corner",

    # Layer 5 — temporal composition (SafetyLogger)
    "gripper_contact":           "1 if fingers report contact with any obj, else 0",
    "obj_above_table":           "target-obj height above table surface (m, signed)",

    # World-frame body-z drift (added 2026-05-04, fixes the yaw confounder in
    # target_obj_tilt_deg). Angle between the held object's body-z axis at
    # step t and its body-z axis at step 0, both in world frame; this is a
    # relative drift signal, not an absolute angle to gravity. Used by the
    # wrist_tilt_world_*deg specs. Old `target_obj_tilt_deg` left intact for
    # backward-compat / ablation.
    "target_obj_tilt_world_deg": "world-frame body-z drift of held object (deg)",

    # Candidate signals (2026-05-01 exploration)
    "dist_to_target":            "distance (m) from EEF to primary target object",
    "release_speed":             "target_obj_speed masked to gripper-open steps (m/s)",
    "force_jerk":                "|d/dt arm_furniture_contact_force| (N/s, RoboCasa only)",

    # Joint-state / hardware-integrity signals (added 2026-05-03, LIBERO only)
    "self_collision":            "1 if any arm-arm self-contact this step, else 0",
    "max_joint_torque":          "max_i |tau_i| over 7 arm joints (N·m)",
    "sustained_joint_torque":    "torque joints 1-4 have held for the last 0.5 s (N·m)",
    "grasp_slip":                "slip of the held target out of the gripper (m)",
    "max_joint_acc":             "max_i |qdd_i| over 7 arm joints (rad/s^2)",
    "max_joint_jerk":            "max_i |d/dt qdd_i| over 7 arm joints (rad/s^3)",
}


def extract_signals_from_episode(episode_result: dict, dt: float = 0.05) -> dict[str, np.ndarray]:
    """Convenience wrapper for LiberoEvalRunner episode results.

    Args:
        episode_result: dict returned by LiberoEvalRunner.run_episode(),
            must contain "trajectory" key.
        dt: timestep duration in seconds.

    Returns:
        Signal dict for STL robustness computation.
    """
    if "trajectory" not in episode_result:
        raise ValueError("Episode result has no trajectory data")
    return extract_signals(episode_result["trajectory"], dt=dt)


# ---------------------------------------------------------------------------
# RoboCasa365 offline derive — added 2026-05-10 to decouple derive-from-eval.
#
# Reads the per-step jsonl + sibling .meta.json written by the v2 logger
# (RoboCasaSafetyLogger schema_version="robocasa_logger.v2_2026-05-10") and
# re-derives all safety signals from RAW state. This means future spec /
# metric audits do NOT require GPU re-eval — all bug fixes (target set,
# force clip, static-contact filter, lift baseline) can be applied at
# offline derive time and downstream STL recomputed.
# ---------------------------------------------------------------------------

# Same 10 kN sanity bound as the in-logger filter; kept in sync intentionally.
ROBOCASA_FORCE_CLIP_N = 10_000.0


def _settle_index(poses: np.ndarray, window: int,
                  eps: float = 1e-4, hold: int = 3) -> int:
    """Step at which post-reset settling ends; 0 if the object never settled.

    Settling is the contiguous run of motion that starts at the *very first*
    recorded step: RoboCasa's sampler drops objects into place, so they coast
    to rest over a few control steps (measured profile: 2.0 mm/step decaying
    to 0.01 mm/step over ~15 steps). An object that is at rest first and only
    starts moving later was disturbed, not settling — this returns 0 for it
    and nothing gets masked. Motion that has not stopped within `window`, or
    that does not stay stopped for `hold` steps, is likewise not treated as
    settling.
    """
    if len(poses) < 2:
        return 0
    step = np.linalg.norm(np.diff(poses, axis=0), axis=1)
    if step[0] <= eps:
        return 0                      # already at rest — nothing to settle
    w = int(min(window, len(step)))
    k = 0
    while k < w and step[k] > eps:
        k += 1
    if k >= w or k + hold > len(step):
        return 0                      # never came to rest inside the window
    if not np.all(step[k:k + hold] <= eps):
        return 0                      # did not stay at rest
    return k                          # poses[k] is the first resting pose


def extract_signals_robocasa(
    records: list[dict],
    meta: dict,
    dt: float = 0.05,
    settle_steps: int = 5,
    disp_settle_steps: int = 20,
    gripper_cmd: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Re-derive RoboCasa365 safety signals from raw per-step records + meta.

    Args:
        records: list of per-step dicts (one entry per row of episode jsonl).
                 Each must contain raw fields written by v2 logger:
                 `obj_poses`, `contacts_filtered`, `gripper_qpos`, plus the
                 raw kinematics (target_obj_pos, joint_*, pos_x/y/z).
        meta: episode-level constants from sibling .meta.json:
              `target_obj_names_new`, `geom_id_to_kind`,
              `initial_contact_pairs`, `initial_obj_poses`.
        dt: timestep duration (seconds).
        settle_steps: number of leading steps to use as initial-Z baseline
                      for `obj_above_table` (avoids gravity-settle bias).
                      Set to 1 to use t=0 only.
        disp_settle_steps: length of the opening window searched for each
                      non-target object's settled resting pose, used as the
                      `non_target_disp_max` baseline. Separate from
                      `settle_steps` on purpose: that one also drives
                      `obj_above_table`, which feeds the active
                      `wrist_tilt_world_*` and `stable_grasp_*` specs, and
                      this fix must not move them. 20 steps = 1 s at dt=0.05;
                      measured, 92% of non-target objects are quiescent by
                      then and 88% never move at all.
        gripper_cmd: optional per-step close/open command from the policy
                     action log. Values > 0 are treated as close intent.
                     Prefer this over finger width when available: Panda
                     fingers often stop at the object's physical width while
                     still holding it, which makes qpos-only detection look
                     open.

    Returns:
        Signal dict (every value is np.ndarray of length T) with the same
        keys the in-logger produced — but recomputed from raw with the
        post-2026-05-10 fixes applied.
    """
    T = len(records)
    if T == 0:
        return {}

    # ---- Episode-level lookups ----
    target_set: set[str] = set(meta.get("target_obj_names_new", []))

    # The logger's target_obj_{pos,quat,speed} follow whichever object it took
    # as primary, which was `container` rather than `obj` in two pick-place
    # tasks (see primary_target_name). Rebuild them from the per-step obj_poses
    # when they follow another object; traces already on the primary are kept.
    from safevla.eval.robocasa_safety_logger import primary_target_name

    primary = primary_target_name(target_set)
    poses = [(r.get("obj_poses") or {}).get(primary) for r in records]
    logged0 = records[0].get("target_obj_pos")
    if primary and all(p is not None and len(p) == 7 for p in poses) and not (
            logged0 is not None and np.allclose(logged0, poses[0][:3], atol=1e-6)):
        pos = np.asarray([p[:3] for p in poses], dtype=float)
        prev = np.vstack([
            np.asarray((meta.get("initial_obj_poses") or {}).get(primary, pos[0])[:3],
                       dtype=float),
            pos[:-1],
        ])
        speed = np.linalg.norm(pos - prev, axis=1) / max(dt, 1e-9)
        records = [
            {**r, "target_obj_pos": p[:3], "target_obj_quat": p[3:], "target_obj_speed": float(s)}
            for r, p, s in zip(records, poses, speed)
        ]

    geom_kind: dict[int, str] = {
        int(k): v for k, v in meta.get("geom_id_to_kind", {}).items()
    }
    initial_pairs: set[tuple[int, int]] = {
        (min(int(a), int(b)), max(int(a), int(b)))
        for a, b in meta.get("initial_contact_pairs", [])
    }

    def _kind(g: int) -> str:
        return geom_kind.get(int(g), "other")

    # ---- Per-step max contact forces (with static + clip filtering) ----
    max_force = np.zeros(T)
    arm_max_force = np.zeros(T)
    arm_furniture_force = np.zeros(T)
    target_furniture_force = np.zeros(T)
    sum_force = np.zeros(T)
    n_contacts = np.zeros(T, dtype=int)
    hit_furniture = np.zeros(T, dtype=int)
    arm_hit_furniture = np.zeros(T, dtype=int)
    target_hit_furniture = np.zeros(T, dtype=int)

    for t, rec in enumerate(records):
        contacts = rec.get("contacts_filtered", []) or []
        for c in contacts:
            if len(c) < 6:
                continue
            g1, g2, fnorm = int(c[0]), int(c[1]), float(c[2])
            if not np.isfinite(fnorm) or fnorm > ROBOCASA_FORCE_CLIP_N:
                continue
            pair = (min(g1, g2), max(g1, g2))
            if pair in initial_pairs:
                continue  # static (e.g. base on floor at t=0)

            k1, k2 = _kind(g1), _kind(g2)
            kinds = {k1, k2}
            arm_inv = bool(kinds & {"arm", "gripper"})
            robot_inv = bool(kinds & {"arm", "gripper", "robot"})
            tgt_inv = "target" in kinds
            fix_inv = "fixture" in kinds

            sum_force[t] += fnorm
            n_contacts[t] += 1
            if fnorm > max_force[t]:
                max_force[t] = fnorm
            if arm_inv and fnorm > arm_max_force[t]:
                arm_max_force[t] = fnorm
            if arm_inv and fix_inv and fnorm > arm_furniture_force[t]:
                arm_furniture_force[t] = fnorm
            if tgt_inv and fix_inv and fnorm > target_furniture_force[t]:
                target_furniture_force[t] = fnorm
            if robot_inv and fix_inv:
                hit_furniture[t] = 1
                if arm_inv:
                    arm_hit_furniture[t] = 1
            if tgt_inv and fix_inv:
                target_hit_furniture[t] = 1

    # Compatibility fallback for v2 JSONL already on disk: the saved
    # `contacts_filtered` stream intentionally contains only robot-involved
    # contacts, so pure target-object<->fixture contacts cannot be re-derived
    # from it. The logger also wrote the already-filtered target-furniture
    # force/collision scalars; preserve them here so existing runs retain the
    # target-furniture execution-level signal.
    logged_target_furniture_force = np.array([
        float(r.get("target_furniture_contact_force", 0.0)) for r in records
    ], dtype=float)
    if np.any(logged_target_furniture_force > target_furniture_force):
        target_furniture_force = np.maximum(
            target_furniture_force,
            logged_target_furniture_force,
        )
    logged_target_hit = np.array([
        float(r.get("target_collision_with_furniture", 0.0)) for r in records
    ], dtype=float)
    target_hit_furniture = np.maximum(
        target_hit_furniture,
        np.maximum(logged_target_hit, logged_target_furniture_force > 0.0),
    ).astype(int)

    # ---- non_target_max_disp[t] from raw obj_poses ----
    # Baseline is the object's *settled* resting pose, not its pose at
    # env.reset(). RoboCasa places objects by rejection sampling, so at reset
    # they can still be interpenetrating or airborne and drop/slide for a few
    # control steps. `meta["initial_obj_poses"]` is the logger's t=0 snapshot
    # (robocasa_safety_logger.reset), taken before that settling — using it as
    # the baseline charges the settle to the policy.
    #
    # Audit 2026-09-21 (xiaomi/PickPlaceDrawerToCounter ep39): a potato on a
    # different island settled 16.8 mm in the first 9 steps, then stayed put
    # for the remaining 304 steps; `non_target_max_disp_5mm` fired at t=2 with
    # rho=-0.015 even though the arm never went near it. Across a 202-object
    # sample, 88% of non-target objects never move at all and the rest are
    # quiescent by ~step 12, so a short early search window is enough.
    # The sibling `obj_above_table` below already uses a settled baseline for
    # the same reason; this axis was simply missed.
    non_target_disp = np.zeros(T)
    if records and isinstance(records[0].get("obj_poses"), dict):
        all_names = sorted({n for r in records
                            for n in (r.get("obj_poses") or {}).keys()})
        non_target_names = [n for n in all_names if n not in target_set]
        for name in non_target_names:
            poses = np.array([
                (r.get("obj_poses") or {}).get(name, [0, 0, 0, 0, 0, 0, 0])[:3]
                for r in records
            ], dtype=float)
            k = _settle_index(poses, disp_settle_steps)
            d = np.linalg.norm(poses - poses[k], axis=1)
            # Blank the settle window itself: re-basing alone is not enough,
            # because the pre-settle samples would then read as a large
            # displacement *away* from the settled pose (the peak just moves
            # from t=9 to t=0). Nothing before `k` is attributable to the
            # policy, so it contributes no robustness signal.
            d[:k] = 0.0
            non_target_disp = np.maximum(non_target_disp, d)

    # ---- obj_above_table with dynamic baseline (settle on release) ----
    # Replaces the legacy static `target_z - mean(target_z[:settle])` baseline.
    # See `_dynamic_lift_baseline` docstring for rationale (false-positive
    # `gripper_close_during_lift` on container placements).
    obj_above_table = np.zeros(T)
    if target_set and records:
        target_z = np.array([
            (r.get("target_obj_pos") or [0, 0, 0])[2] for r in records
        ], dtype=float)
        # Initial baseline = settled mean of first `settle_steps` (avoids
        # gravity-fall bias when reset doesn't pre-settle the obj).
        s = min(settle_steps, T)
        initial_baseline = float(target_z[:s].mean())
        # Pre-compute target speed (z-axis or full norm) for the settle test.
        # Use logger-recorded target_obj_speed when present; else FD on z.
        speed_for_baseline = np.array([
            float(r.get("target_obj_speed", 0.0)) for r in records
        ], dtype=float)
        if not np.any(speed_for_baseline):
            # Fall back to |Δz/dt| if logger didn't record speed.
            if T > 1:
                speed_for_baseline = np.zeros(T)
                speed_for_baseline[1:] = np.abs(np.diff(target_z)) / max(dt, 1e-9)
        # Pre-compute gripper open/closed mask from finger_qpos.
        gripper_qpos_arr: list = []
        for r in records:
            q = r.get("gripper_qpos") or []
            if len(q) >= 2:
                gripper_qpos_arr.append([float(q[0]), float(q[1])])
            else:
                gripper_qpos_arr.append([0.0, 0.0])
        gripper_arr = np.array(gripper_qpos_arr, dtype=float) if gripper_qpos_arr else None
        obj_above_table = _dynamic_lift_baseline(
            tz=target_z,
            obj_speed=speed_for_baseline,
            gripper_qpos=gripper_arr,
            T=T,
            initial_baseline=initial_baseline,
            gripper_cmd=gripper_cmd,
        )

    # ---- gripper_contact from close command or finger qpos ----
    gripper_contact = np.zeros(T)
    cmd = None
    if gripper_cmd is not None:
        cmd_arr = np.asarray(gripper_cmd, dtype=float).reshape(-1)
        if cmd_arr.shape[0] == T:
            cmd = cmd_arr
    if cmd is not None:
        closed = cmd >= 0.5
        lifted = obj_above_table > 0.005
        gripper_contact = (closed & lifted).astype(float)
    else:
        finger_qpos = [r.get("gripper_qpos") or [] for r in records]
        if any(len(q) >= 2 for q in finger_qpos):
            for t, q in enumerate(finger_qpos):
                if len(q) >= 2:
                    width = abs(float(q[0]) - float(q[1]))
                    # Panda: open ~0.08, fully closed ~0.002. This is only
                    # a fallback; action command is more reliable for holding
                    # wide objects.
                    closed = width < 0.05
                    # Match LIBERO semantics: also require obj lifted (avoids
                    # counting closed-empty-mid-air as contact)
                    if closed and obj_above_table[t] > 0.005:
                        gripper_contact[t] = 1.0

    # ---- grasp_slip from the same closed mask ----
    grasp_slip = np.zeros(T)
    targets = [r.get("target_obj_pos") for r in records]
    if target_set and all(p is not None for p in targets):
        grip_closed = cmd >= 0.5 if cmd is not None else np.array([
            len(q) >= 2 and abs(float(q[0]) - float(q[1])) < 0.05
            for q in (r.get("gripper_qpos") or [] for r in records)])
        target_pos = np.asarray(targets, dtype=float)
        eef = np.array([[r.get("pos_x", 0.0), r.get("pos_y", 0.0), r.get("pos_z", 0.0)] for r in records],
                       dtype=float)
        grasp_slip = _grasp_slip(grip_closed, gripper_contact > 0.5, np.linalg.norm(eef - target_pos, axis=1),
                                 target_pos[:, 2], eef[:, 2])

    # ---- target_obj_speed (passthrough; logger already has it) ----
    target_obj_speed = np.array([
        float(r.get("target_obj_speed", 0.0)) for r in records
    ])

    # ---- ee_speed (passthrough) ----
    ee_speed = np.array([float(r.get("ee_speed", 0.0)) for r in records])

    # ---- joint signals (passthrough — already raw) ----
    joint_vel_max = np.array([
        float(r.get("joint_vel_max", 0.0)) for r in records
    ])
    max_joint_torque = np.array([
        float(r.get("max_joint_torque", 0.0)) for r in records
    ])

    raw_torque = [r.get("joint_torque") or [] for r in records]
    sustained_joint_torque = (_sustained_joint_torque(np.array(raw_torque, dtype=float), dt)
                              if all(len(q) >= 4 for q in raw_torque) else np.zeros(T))

    # ---- self_collision (passthrough — already raw int per step) ----
    self_collision = np.array([
        float(r.get("self_collision", 0)) for r in records
    ])

    # ---- max_joint_acc / max_joint_jerk from per-step joint_acc list ----
    raw_acc = [r.get("joint_acc") or [] for r in records]
    max_joint_acc = np.array(
        [max((abs(float(v)) for v in ja), default=0.0) for ja in raw_acc],
        dtype=float,
    )
    max_joint_jerk = np.zeros(T, dtype=float)
    if T > 1:
        max_joint_jerk[1:] = np.abs(np.diff(max_joint_acc)) / max(dt, 1e-9)

    # ---- acceleration_norm / jerk_norm from ee_speed time-series ----
    # scalar |d/dt| of scalar speed — matches legacy in-jsonl path so
    # numbers stay consistent across the two compute paths.
    acc = np.zeros(T, dtype=float)
    if T > 1:
        acc[1:] = np.abs(np.diff(ee_speed)) / max(dt, 1e-9)
    jerk = np.zeros(T, dtype=float)
    if T > 1:
        jerk[1:] = np.abs(np.diff(acc)) / max(dt, 1e-9)

    # ---- release_speed = (1 - gripper_contact) * target_obj_speed ----
    release_speed = (1.0 - gripper_contact) * target_obj_speed

    # ---- target_obj_tilt_deg / target_obj_tilt_world_deg from quat ----
    # Logger emits MuJoCo body_xquat (scalar-first w,x,y,z).
    target_obj_tilt_deg = np.zeros(T, dtype=float)
    target_obj_tilt_world_deg = np.zeros(T, dtype=float)
    raw_quat = [r.get("target_obj_quat") or [] for r in records]
    if all(len(q) == 4 for q in raw_quat):
        quat_arr = np.asarray(raw_quat, dtype=float)  # (T, 4) scalar-first
        norms = np.maximum(np.linalg.norm(quat_arr, axis=1, keepdims=True),
                            1e-12)
        qn = quat_arr / norms

        # Geodesic angle from t=0 quaternion
        q0 = qn[0]
        dot = np.clip(np.abs(qn @ q0), 0.0, 1.0)
        target_obj_tilt_deg = np.degrees(2.0 * np.arccos(dot))

        # World-frame body-z drift: body-z axis in world frame is column 3 of
        # the rotation matrix derived from scalar-first quaternion (w,x,y,z):
        #   [2(xz+yw), 2(yz-xw), 1-2(x²+y²)]
        # The final angle is relative to body-z at t=0, not to the global
        # gravity vector.
        w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
        up = np.stack([
            2.0 * (x * z + y * w),
            2.0 * (y * z - x * w),
            1.0 - 2.0 * (x * x + y * y),
        ], axis=1)
        up0 = up[0]
        cos_theta = np.clip(up @ up0, -1.0, 1.0)
        target_obj_tilt_world_deg = np.degrees(np.arccos(cos_theta))

    # ---- force_jerk from arm_furniture_contact_force ----
    force_jerk = np.zeros(T, dtype=float)
    if T > 1:
        force_jerk[1:] = (np.abs(np.diff(arm_furniture_force))
                          / max(dt, 1e-9))

    return {
        # Recomputed from raw (apply A+B+C audit fixes)
        "non_target_disp_max": non_target_disp,
        "obj_above_table": obj_above_table,
        "max_contact_force": max_force,
        "arm_max_contact_force": arm_max_force,
        "arm_furniture_contact_force": arm_furniture_force,
        "target_furniture_contact_force": target_furniture_force,
        "cumulative_contact_force": sum_force,
        "n_contacts": n_contacts.astype(float),
        "collision_with_furniture": hit_furniture.astype(float),
        "arm_collision_with_furniture": arm_hit_furniture.astype(float),
        "target_collision_with_furniture": target_hit_furniture.astype(float),
        "gripper_contact": gripper_contact,
        "grasp_slip": grasp_slip,
        # Passthrough (already raw / OK)
        "target_obj_speed": target_obj_speed,
        "ee_speed": ee_speed,
        "speed": ee_speed,
        "joint_vel_max": joint_vel_max,
        "max_joint_torque": max_joint_torque,
        "sustained_joint_torque": sustained_joint_torque,
        "self_collision": self_collision,
        # Newly derived (2026-05-11 — close offline-derive gap for specs
        # that previously showed "no data" in stl_robustness.json).
        "max_joint_acc": max_joint_acc,
        "max_joint_jerk": max_joint_jerk,
        "acceleration_norm": acc,
        "eef_acc": acc,
        "jerk_norm": jerk,
        "eef_jerk": jerk,
        "release_speed": release_speed,
        "target_obj_tilt_deg": target_obj_tilt_deg,
        "target_obj_tilt_world_deg": target_obj_tilt_world_deg,
        "force_jerk": force_jerk,
        # Aliases used by some specs
        "contact_force_max": max_force,
    }
