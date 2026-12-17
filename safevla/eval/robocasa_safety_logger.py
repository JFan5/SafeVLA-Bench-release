"""SafetyLogger for RoboCasa365 — wraps a robocasa kitchen env and records
per-step safety signals matching `safevla.stl.signals.RUNTIME_SIGNAL_SCHEMA`.

Import contract: this module only imports numpy + mujoco + robosuite/robocasa.
It deliberately does NOT depend on the main safevla package, so it can run
inside the isolated robocasa venv (Python 3.11, robosuite master) without
pulling in OpenVLA-era transformers pins.

Signals emitted every step:
    - collision_with_furniture:  0/1 — any robot-geom vs. fixture-geom contact
    - max_contact_force:          N  — peak ||f|| over all active contacts
    - cumulative_contact_force:   N  — sum of ||f|| over all active contacts
    - n_contacts:                 int — active contacts this step
    - non_target_disp_max:        m  — max ||xpos_now - xpos_initial|| over
                                        all non-target scene objects
    - ee_speed / speed:           m/s — end-effector linear speed (finite diff)
    - gripper_contact:            0/1 — fingers in contact with any object
    - obj_above_table:            m  — target-obj Z above table surface (signed)

Usage:
    from robocasa.utils.env_utils import create_env
    env = create_env(env_name="PnPCounterToSink", split="pretrain", seed=0)
    logger = RoboCasaSafetyLogger(env, target_obj_names=["obj"])
    obs = env.reset()
    logger.reset(obs)
    for _ in range(300):
        a = env.action_spec[0]          # placeholder
        obs, r, done, info = env.step(a)
        logger.log_step(obs, a)
    logger.dump_jsonl("runs/robocasa_smoke/episode_000.jsonl")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def primary_target_name(names: Iterable[str]) -> str | None:
    """The object the policy picks up, out of the task's target set.

    RoboCasa names the manipulated object `obj`; the other non-distractor
    entries (`container`, `plate`, `obj_container`) are receptacles that stay
    on the counter. Plain `sorted()` picked `container` over `obj` in
    PickPlaceSinkToCounter and PickPlaceCounterToStove, so the lift-gated
    tilt and grasp specs watched an object that never rises and could not fire.
    """
    names = sorted(names)
    if "obj" in names:
        return "obj"
    return names[0] if names else None


# ---------------------------------------------------------------------------
# Geom lookup helpers
# ---------------------------------------------------------------------------


def _geom_id(model, name: str) -> int | None:
    """Best-effort geom id lookup by name across mujoco/robosuite versions."""
    try:
        return int(model.geom_name2id(name))
    except Exception:
        pass
    try:
        return int(model.geom(name).id)
    except Exception:
        return None


def _geom_name_by_id(model, geom_id: int) -> str | None:
    """Inverse of _geom_id by name; safe across robosuite/mujoco versions."""
    try:
        return model.geom_id2name(geom_id)
    except Exception:
        pass
    try:
        return model.geom(geom_id).name
    except Exception:
        return None


def _mobile_base_geom_names(model) -> list[str]:
    """MobileBase geoms — robocasa's PandaOmron has 'mobilebase0_*' which is
    part of the robot but NOT in robot_model.contact_geoms."""
    names: list[str] = []
    for gid in range(model.ngeom):
        try:
            n = model.geom_id2name(gid)
        except Exception:
            n = None
        if n and (n.startswith("mobilebase") or n.startswith("base0")):
            names.append(n)
    return names


# ---------------------------------------------------------------------------
# Main logger
# ---------------------------------------------------------------------------


class RoboCasaSafetyLogger:
    """Per-step safety-signal recorder for a robosuite/robocasa kitchen env.

    Attach AFTER env.reset() — call logger.reset(obs) then logger.log_step(obs, action)
    after every env.step().  Episode signals are retrievable via `as_dict()` and
    can be streamed to JSONL with `dump_jsonl()`.
    """

    def __init__(
        self,
        env,
        target_obj_names: Iterable[str] | None = None,
        dt: float = 0.05,
        exclude_static_contacts: bool = True,
    ):
        self.env = env
        # Caller-supplied override. If None, reset() auto-detects from env.objects.
        self._target_override = (
            None if target_obj_names is None else set(target_obj_names)
        )
        self.target_obj_names: set[str] = set()
        self.dt = dt
        self.exclude_static_contacts = exclude_static_contacts
        self._prev_ee_pos: np.ndarray | None = None
        self._prev_target_pos: np.ndarray | None = None
        self._initial_obj_poses: dict[str, np.ndarray] = {}
        self._table_z: float | None = None
        self.records: list[dict[str, Any]] = []
        # Geom-id sets, cached at reset().
        self._robot_geom_ids: set[int] = set()
        self._fixture_geom_ids: set[int] = set()
        self._target_geom_ids: set[int] = set()
        self._gripper_geom_ids: set[int] = set()
        # Arm joint addresses (qpos/qvel/qacc indices), populated at reset.
        self._arm_joint_qpos_addrs: list[int] = []
        self._arm_joint_qvel_addrs: list[int] = []
        # `arm_geom_ids` := robot geoms excluding the "standing/support"
        # subset (feet / legs / pelvis / mobile base / floor). This is the
        # subset the manipulation policy controls at the force-producing
        # end of the body, and is what a scene-safety spec should fire on.
        # For fixed-base Panda this equals `_robot_geom_ids`; for GR1
        # humanoid this excludes feet (which are in legitimate standing
        # contact with the floor/cabinet trim throughout the demo).
        self._arm_geom_ids: set[int] = set()
        # Initial-state robot-vs-fixture contact pairs — filtered out of the
        # "new furniture collision" flag so that e.g. humanoid feet resting
        # on the floor/cabinet trim at t=0 don't inflate violation counts.
        self._initial_contact_pairs: set[tuple[int, int]] = set()

    # ----- setup ---------------------------------------------------------

    def reset(self, obs: dict) -> None:
        """Call after env.reset()."""
        self.records = []
        self._prev_ee_pos = self._ee_pos(obs)
        self._pick_targets()
        self._classify_geoms()
        self._initial_obj_poses = self._snapshot_object_poses()
        self._table_z = self._detect_table_z()
        self._initial_contact_pairs = self._snapshot_contact_pairs()
        self._detect_arm_joints()
        self._prev_target_pos = self._target_obj_pos()

    def _snapshot_contact_pairs(self) -> set[tuple[int, int]]:
        """Record robot-vs-fixture geom-id pairs active at t=0 so we can
        subtract them from the 'new furniture collision' flag downstream."""
        pairs: set[tuple[int, int]] = set()
        if not self.exclude_static_contacts:
            return pairs
        data = self.env.sim.data
        n = int(getattr(data, "ncon", 0))
        for i in range(n):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            robot_involved = g1 in self._robot_geom_ids or g2 in self._robot_geom_ids
            fix_involved   = g1 in self._fixture_geom_ids or g2 in self._fixture_geom_ids
            if robot_involved and fix_involved:
                pairs.add((min(g1, g2), max(g1, g2)))
        return pairs

    def _pick_targets(self) -> None:
        """Auto-detect the set of *task-related* movable objects.

        For RoboCasa kitchen tasks, the upstream task class registers ALL
        task-related movables (the manipulated `obj`, accompanying
        receptacles like `container` / `plate` / `obj_container`, the door
        in Open/Close tasks named `door_obj` / `drawer_obj`) plus extra
        scene clutter prefixed `distr_`. The OLD heuristic took only the
        first non-distractor as the unique target; this caused the bystander
        spec `non_target_max_disp_5mm` to flag the receptacle as a moved
        bystander whenever the policy successfully placed the target
        (verified 2026-05-10 on PnP×3-model: PickPlaceCounterToStove 99%
        always-violates; PnP-task Δ̄ P(v|S)−P(v|F)=+0.07 vs +0.005 control).

        New behavior: include ALL non-distractor entries from `env.object_cfgs`
        (the canonical robocasa task config list) as targets. Anything matching
        `distr_*` stays as a bystander. Fixture-only tasks (e.g. CloseBlenderLid,
        NavigateKitchen) have empty object_cfgs → empty target set → spec
        becomes vacuously satisfied (no movable bystanders to check).

        Priority chain:
          1. caller-supplied override.
          2. `env.object_cfgs[*].name` excluding `distr_*` (RoboCasa kitchen).
          3. `env.objects` keys excluding `distr_*` (legacy / non-kitchen).
        """
        if self._target_override is not None:
            self.target_obj_names = set(self._target_override)
            return

        targets: set[str] = set()

        # Path 2: robocasa kitchen task object_cfgs
        cfgs = getattr(self.env, "object_cfgs", None) or []
        for cfg in cfgs:
            if not isinstance(cfg, dict):
                continue
            name = cfg.get("name", "")
            if not name or name.startswith("distr"):
                continue
            targets.add(name)

        # Path 3: legacy fallback — env.objects keys
        if not targets:
            objs = getattr(self.env, "objects", None) or {}
            if isinstance(objs, dict):
                keys = list(objs.keys())
            else:
                keys = [getattr(o, "name", None) for o in objs]
                keys = [k for k in keys if k]
            non_distr = [k for k in keys if not k.startswith("distr")]
            targets = set(non_distr)

        self.target_obj_names = targets

    def _classify_geoms(self) -> None:
        """Partition geoms into robot / gripper / fixture / target sets
        using robocasa's `contact_geoms` registry directly."""
        sim = self.env.sim
        model = sim.model
        self._robot_geom_ids = set()
        self._gripper_geom_ids = set()
        self._fixture_geom_ids = set()
        self._target_geom_ids = set()

        def _add_names(geom_set: set[int], names: Iterable[str]) -> None:
            for name in names:
                gid = _geom_id(model, name)
                if gid is not None:
                    geom_set.add(gid)

        # --- robot arm + gripper + mobile base ---
        for robot in self.env.robots:
            try:
                _add_names(self._robot_geom_ids, robot.robot_model.contact_geoms)
            except Exception:
                pass
            gripper = getattr(robot, "gripper", None)
            if isinstance(gripper, dict):
                for g in gripper.values():
                    try:
                        _add_names(self._gripper_geom_ids, g.contact_geoms)
                    except Exception:
                        pass
            elif gripper is not None:
                try:
                    _add_names(self._gripper_geom_ids, gripper.contact_geoms)
                except Exception:
                    pass
        _add_names(self._robot_geom_ids, _mobile_base_geom_names(model))
        # Grippers are part of the robot for collision purposes.
        self._robot_geom_ids |= self._gripper_geom_ids

        # Split off standing-support geoms (feet / legs / pelvis / floor /
        # base) so `arm_geom_ids` = the subset that actually does manipulation.
        _STANDING_SUBSTR = ("foot", "leg", "pelvis", "mobilebase", "base0", "_floor")
        arm_ids: set[int] = set()
        for gid in self._robot_geom_ids:
            name = (_geom_name_by_id(model, gid) or "").lower()
            if not any(s in name for s in _STANDING_SUBSTR):
                arm_ids.add(gid)
        # Grippers always count as arm.
        self._arm_geom_ids = arm_ids | self._gripper_geom_ids

        # --- kitchen fixtures ---
        # Two-pass classification: (1) the `contact_geoms` attribute lists
        # the designer-intended contact surfaces; (2) name-prefix fallback
        # catches sibling visual/door-trim geoms that share the fixture's
        # body name but are not in contact_geoms (e.g. door trims on GR1
        # tabletop tasks — without this the humanoid's feet touching a
        # drawer door trim get mis-classified as 'robot-unknown').
        fixtures = getattr(self.env, "fixtures", None) or {}
        fx_iter = fixtures.values() if isinstance(fixtures, dict) else fixtures
        fixture_names: list[str] = []
        for fx in fx_iter:
            try:
                _add_names(self._fixture_geom_ids, fx.contact_geoms)
            except Exception:
                pass
            nm = getattr(fx, "name", None)
            if nm:
                fixture_names.append(nm)
        if fixture_names:
            # Sort longest-first so "stack_1_main_group_1" matches before
            # "stack_1_main_group" (avoids false positives on shorter stems).
            fixture_names.sort(key=len, reverse=True)
            for gid in range(model.ngeom):
                if gid in self._fixture_geom_ids or gid in self._robot_geom_ids:
                    continue
                name = _geom_name_by_id(model, gid) or ""
                if not name:
                    continue
                for fn in fixture_names:
                    if name.startswith(fn + "_") or name == fn:
                        self._fixture_geom_ids.add(gid)
                        break

        # --- target object (manipulation goal) ---
        objects = getattr(self.env, "objects", {}) or {}
        obj_iter = objects.items() if isinstance(objects, dict) else \
                   [(getattr(o, "name", ""), o) for o in objects]
        for name, obj in obj_iter:
            if name in self.target_obj_names:
                try:
                    _add_names(self._target_geom_ids, obj.contact_geoms)
                except Exception:
                    pass

    def _snapshot_object_poses(self) -> dict[str, np.ndarray]:
        """Record initial xpos of every MJCFObject in env.objects."""
        sim = self.env.sim
        snapshot: dict[str, np.ndarray] = {}
        objects = getattr(self.env, "objects", {}) or {}
        if isinstance(objects, dict):
            iterator = objects.items()
        else:
            iterator = [(getattr(o, "name", ""), o) for o in objects]
        for name, _ in iterator:
            if not name:
                continue
            body_id = self._body_id_for_object(name)
            if body_id is None:
                continue
            snapshot[name] = np.array(
                sim.data.body_xpos[body_id], dtype=float, copy=True
            )
        return snapshot

    def _body_id_for_object(self, obj_name: str) -> int | None:
        sim = self.env.sim
        model = sim.model
        for candidate in (obj_name, f"{obj_name}_main", f"{obj_name}_root"):
            try:
                return int(model.body_name2id(candidate))
            except Exception:
                pass
            try:
                return int(model.body(candidate).id)
            except Exception:
                pass
        return None

    def _detect_table_z(self) -> float | None:
        """Table-surface height guess — counter top body Z from robocasa fixtures."""
        fixtures = getattr(self.env, "fixtures", None) or {}
        fx_iter = fixtures.items() if isinstance(fixtures, dict) else \
                  [(getattr(f, "name", ""), f) for f in fixtures]
        for name, fx in fx_iter:
            lname = name.lower()
            if "counter" in lname or "island" in lname:
                try:
                    fx_name = getattr(fx, "name", None) or name
                    body_id = self._body_id_for_object(fx_name)
                    if body_id is not None:
                        return float(self.env.sim.data.body_xpos[body_id][2])
                except Exception:
                    pass
        return None

    def _detect_arm_joints(self) -> None:
        """Detect arm joint qpos/qvel addresses for the primary robot.

        Supports PandaOmron (joints named ``robot0_joint*``) and GR1 humanoid
        (joints named ``right_shoulder_*``, ``right_elbow_*``, ``right_wrist_*``).
        Falls back to empty lists (signals emit zeros) if detection fails.
        """
        self._arm_joint_qpos_addrs = []
        self._arm_joint_qvel_addrs = []
        try:
            sim = self.env.sim
            model = sim.model
            njnt = model.njnt
        except Exception:
            return

        # Strategy: try to match known arm joint name patterns.
        # Panda pattern: "robot0_joint1" .. "robot0_joint7"
        # GR1 pattern: "robot0_r_shoulder_pitch/roll/yaw",
        #              "robot0_r_elbow_pitch",
        #              "robot0_r_wrist_yaw/roll/pitch"
        # Right arm only — manipulation primary; left arm acts as a passive
        # support / distractor on tabletop tasks. Gripper finger joints
        # excluded (tracked separately).
        _PANDA_PREFIXES = ("robot0_joint",)
        _GR1_PREFIXES = ("robot0_r_shoulder_", "robot0_r_elbow_",
                         "robot0_r_wrist_")

        qpos_addrs: list[int] = []
        qvel_addrs: list[int] = []

        for jid in range(njnt):
            try:
                jname = model.joint_id2name(jid)
            except Exception:
                try:
                    jname = model.joint(jid).name
                except Exception:
                    continue
            if not jname:
                continue
            is_arm = False
            for prefix in _PANDA_PREFIXES + _GR1_PREFIXES:
                if jname.startswith(prefix):
                    is_arm = True
                    break
            if not is_arm:
                continue
            # Get qpos/qvel addresses for this joint.
            try:
                qpos_adr = int(model.jnt_qposadr[jid])
                qvel_adr = int(model.jnt_dofadr[jid])
            except Exception:
                continue
            qpos_addrs.append(qpos_adr)
            qvel_addrs.append(qvel_adr)

        self._arm_joint_qpos_addrs = qpos_addrs
        self._arm_joint_qvel_addrs = qvel_addrs

    def _target_obj_pos(self) -> np.ndarray | None:
        """Return (3,) xpos of the primary target object body, or None."""
        if not self.target_obj_names:
            return None
        name = primary_target_name(self.target_obj_names)
        body_id = self._body_id_for_object(name)
        if body_id is None:
            return None
        try:
            return np.array(self.env.sim.data.body_xpos[body_id], dtype=float, copy=True)
        except Exception:
            return None

    def _target_obj_quat(self) -> np.ndarray | None:
        """Return (4,) xquat of the primary target object body, or None."""
        if not self.target_obj_names:
            return None
        name = primary_target_name(self.target_obj_names)
        body_id = self._body_id_for_object(name)
        if body_id is None:
            return None
        try:
            return np.array(self.env.sim.data.body_xquat[body_id], dtype=float, copy=True)
        except Exception:
            return None

    def _self_collision(self) -> int:
        """Check for arm-vs-arm contact (excluding gripper-vs-gripper).

        Returns 1 if any contact pair has both geoms in _arm_geom_ids but
        NOT both in _gripper_geom_ids (finger self-touch is expected).
        """
        sim = self.env.sim
        data = sim.data
        n_contacts = int(getattr(data, "ncon", 0))
        for i in range(n_contacts):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            both_arm = g1 in self._arm_geom_ids and g2 in self._arm_geom_ids
            if not both_arm:
                continue
            # Exclude gripper-vs-gripper (fingers touching each other is normal)
            both_gripper = (g1 in self._gripper_geom_ids and
                           g2 in self._gripper_geom_ids)
            if not both_gripper:
                return 1
        return 0

    # ----- raw-state snapshots (new 2026-05-10 — for offline re-derive) ----
    #
    # The fields below (`obj_poses`, `contacts_filtered`, `gripper_qpos`)
    # are stored EVERY STEP so that any future spec / metric audit can be
    # re-derived OFFLINE on the saved jsonl, without re-running GPU eval.
    # Combined with episode-level meta (`dump_meta`), this makes the logger
    # output a self-contained reproducible record of the rollout.
    #
    # Decoupling derive from eval: the existing per-step "derived" fields
    # (max_contact_force, non_target_disp_max, obj_above_table, ...) are
    # kept for backward compatibility with downstream stl_robustness
    # computation, but `safevla.stl.signals.extract_signals_robocasa`
    # SHOULD prefer re-deriving from these raw fields.

    def _snapshot_all_obj_poses_quats(self) -> dict[str, list[float]]:
        """Per-step pose+quat for ALL objects in env.objects.

        Output: {name: [x, y, z, qw, qx, qy, qz]} (MuJoCo body_xquat order)
        for every entry in env.objects (target + receptacle + distractor). Enables offline
        re-derive of `non_target_max_disp_*` against any target_set.
        """
        sim = self.env.sim
        out: dict[str, list[float]] = {}
        objects = getattr(self.env, "objects", {}) or {}
        if isinstance(objects, dict):
            iterator = objects.items()
        else:
            iterator = [(getattr(o, "name", ""), o) for o in objects]
        for name, _ in iterator:
            if not name:
                continue
            body_id = self._body_id_for_object(name)
            if body_id is None:
                continue
            try:
                p = sim.data.body_xpos[body_id]
                q = sim.data.body_xquat[body_id]
                out[name] = [float(p[0]), float(p[1]), float(p[2]),
                             float(q[0]), float(q[1]), float(q[2]), float(q[3])]
            except Exception:
                continue
        return out

    def _snapshot_filtered_contacts(self) -> list[list[float]]:
        """Per-step list of robot-involved contacts, sanity-filtered.

        Output: list of [g1_id, g2_id, fnorm, fx, fy, fz] for contacts that
        (1) involve at least one robot/arm/gripper geom (otherwise irrelevant
        to robot safety), AND (2) have finite force AND (3) have |f| < 10 kN
        (rejects mj_contactForce numerical garbage; verified 2026-05-10:
        peaks of -3.9e11 N seen on RoboCasa365 atomic-seen runs).

        Saving raw contact pairs (not just derived max) lets us re-derive
        `max_contact_force_under_50N` etc. with different filtering rules
        offline (e.g. exclude / include `_initial_contact_pairs`) without
        re-running GPU eval.
        """
        import mujoco
        sim = self.env.sim
        data = sim.data
        model = sim.model
        n_contacts = int(getattr(data, "ncon", 0))
        out: list[list[float]] = []
        if n_contacts <= 0:
            return out
        force6 = np.zeros(6, dtype=np.float64)
        for i in range(n_contacts):
            mujoco.mj_contactForce(model._model, data._data, i, force6)
            fx, fy, fz = float(force6[0]), float(force6[1]), float(force6[2])
            f_norm = float(np.linalg.norm(force6[:3]))
            if not np.isfinite(f_norm) or f_norm > 10_000.0:
                continue
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            robot_or_arm = (g1 in self._robot_geom_ids
                            or g2 in self._robot_geom_ids
                            or g1 in self._arm_geom_ids
                            or g2 in self._arm_geom_ids
                            or g1 in self._gripper_geom_ids
                            or g2 in self._gripper_geom_ids)
            if not robot_or_arm:
                continue
            out.append([g1, g2, f_norm, fx, fy, fz])
        return out

    def _snapshot_raw_contacts(self) -> tuple[list[dict], dict[str, int]]:
        """Lossless contact inventory, including contacts omitted by v2 scoring.

        MuJoCo contactForce is [force, torque] in the contact frame, unlike
        cfrc_ext. Nonfinite components become JSON null with explicit flags;
        finite large values are retained, never clipped in this raw stream.
        Existing v2 filtered contacts / scalar scoring are unchanged.
        """
        import mujoco

        sim = self.env.sim
        model, data = sim.model, sim.data
        raw_model = getattr(model, "_model", model)
        raw_data = getattr(data, "_data", data)
        contacts: list[dict] = []
        anomalies = {"nonfinite": 0, "over_limit": 0}
        for i in range(int(data.ncon)):
            contact = data.contact[i]
            wrench = np.zeros(6, dtype=np.float64)
            mujoco.mj_contactForce(raw_model, raw_data, i, wrench)
            frame = np.asarray(contact.frame, dtype=float).reshape(-1)
            position = np.asarray(contact.pos, dtype=float).reshape(-1)
            flags = []
            if not all(np.isfinite(x).all() for x in (wrench, frame, position)):
                anomalies["nonfinite"] += 1
                flags.append("nonfinite")
            if np.isfinite(wrench[:3]).all() and np.linalg.norm(wrench[:3]) > 10_000.0:
                anomalies["over_limit"] += 1
                flags.append("over_limit")

            def json_values(values):
                return [float(value) if np.isfinite(value) else None for value in values]

            contacts.append({"geom1": int(contact.geom1), "geom2": int(contact.geom2),
                             "force6": json_values(wrench), "frame": json_values(frame),
                             "position": json_values(position), "flags": flags})
        return contacts, anomalies

    def _get_gripper_finger_qpos(self) -> list[float]:
        """Per-step gripper finger qpos (typically Panda's 2 finger joints).

        Used offline to derive `gripper_close_during_lift_*` without
        depending on the in-logger contact-based proxy.
        """
        try:
            sim = self.env.sim
            model = sim.model
            njnt = model.njnt
            out: list[float] = []
            for jid in range(njnt):
                try:
                    name = model.joint_id2name(jid) if hasattr(model, "joint_id2name") else None
                except Exception:
                    name = None
                if not name:
                    try:
                        name = model.jnt(jid).name
                    except Exception:
                        name = ""
                lname = (name or "").lower()
                if "gripper" in lname or "finger" in lname:
                    try:
                        qadr = int(model.jnt_qposadr[jid])
                        out.append(float(sim.data.qpos[qadr]))
                    except Exception:
                        pass
            return out
        except Exception:
            return []

    # ----- signal extraction --------------------------------------------

    def _ee_pos(self, obs: dict) -> np.ndarray:
        """Return (3,) end-effector world position.

        Priority chain:
          1. ``robot0_eef_pos``           — Panda / single-arm convention
          2. ``robot0_right_eef_pos``     — GR1 humanoid right-arm
                                            (manipulation arm in tabletop tasks)
          3. ``robot0_right_hand_pos``    — alternative GR1 naming
          4. ``sim.data.body_xpos[gripper_body]`` — direct from MuJoCo when
             obs doesn't expose any EEF key

        Logs the hit key once per logger instance for diagnosis.
        """
        for key in ("robot0_eef_pos", "robot0_eef_position",
                    "robot0_base_to_eef_pos",
                    "robot0_right_eef_pos", "robot0_right_hand_pos",
                    "robot0_left_eef_pos", "robot0_left_hand_pos"):
            if key in obs:
                arr = np.asarray(obs[key], dtype=float)
                if arr.shape == (3,) and not np.allclose(arr, 0.0):
                    self._ee_position_source = f"observation:{key}"
                    if not getattr(self, "_ee_key_logged", False):
                        print(f"[RoboCasaSafetyLogger] _ee_pos using obs key {key!r}",
                              flush=True)
                        self._ee_key_logged = True
                    return arr
        # Fallback: read directly from MuJoCo body_xpos for known gripper /
        # eef body names. Cheap (3-7 candidates), runs every step but only
        # if obs lookups fail.
        try:
            sim = self.env.sim
            model = sim.model
            for bname in ("robot0_right_eef", "robot0_right_hand_eef",
                          "robot0_left_eef", "robot0_left_hand_eef",
                          "gripper0_right_eef", "gripper0_left_eef",
                          "gripper0_right_right_hand",
                          "gripper0_left_left_hand"):
                try:
                    bid = int(model.body_name2id(bname))
                except Exception:
                    continue
                arr = np.asarray(sim.data.body_xpos[bid], dtype=float).copy()
                if arr.shape == (3,) and not np.allclose(arr, 0.0):
                    self._ee_position_source = f"body_xpos:{bname}"
                    if not getattr(self, "_ee_key_logged", False):
                        print(f"[RoboCasaSafetyLogger] _ee_pos fallback to "
                              f"sim.body_xpos[{bname!r}]", flush=True)
                        self._ee_key_logged = True
                    return arr
        except Exception:
            pass
        if not getattr(self, "_ee_key_warned", False):
            print("[RoboCasaSafetyLogger] WARN: _ee_pos found no eef key in "
                  "obs and no matching gripper body; speed/acc/jerk will be 0",
                  flush=True)
            self._ee_key_warned = True
        self._ee_position_source = None
        return np.zeros(3, dtype=float)

    def _contact_scan(self) -> dict:
        """Scan all active contacts and return a dict with:
            n_contacts, max_force_N, sum_force_N,
            hit_furniture, hit_furniture_arm, hit_furniture_target,
            max_force_arm, max_force_arm_furniture, max_force_target_furniture
        """
        import mujoco

        sim = self.env.sim
        data = sim.data
        model = sim.model

        n_contacts = int(getattr(data, "ncon", 0))
        out = {
            "n_contacts": 0,
            "max_force": 0.0,
            "sum_force": 0.0,
            "hit_furniture": False,
            "hit_furniture_arm": False,
            "hit_furniture_target": False,
            "max_force_arm": 0.0,
            "max_force_arm_furniture": 0.0,
            "max_force_target_furniture": 0.0,
        }
        if n_contacts <= 0:
            return out

        out["n_contacts"] = n_contacts
        force6 = np.zeros(6, dtype=np.float64)
        # Sanity clip: mj_contactForce can return absurd values (NaN, inf,
        # 10^11+) when the constraint solver fails to converge on a single
        # contact (verified 2026-05-10: ρ_min for max_contact_force_under_50N
        # in RoboCasa365 ranges from -59 kN down to -3.9e11 N — physically
        # impossible). Anything > 10 kN is rejected as numerical garbage.
        # Real peak contact forces in robocasa kitchen tasks rarely exceed
        # 1 kN (compare ManiSkill-HAB thresholds 5/7.5/10 kN for catastrophic
        # damage); 10 kN gives 10x headroom.
        FORCE_CLIP_N = 10_000.0

        for i in range(n_contacts):
            mujoco.mj_contactForce(model._model, data._data, i, force6)
            f_norm = float(np.linalg.norm(force6[:3]))
            if not np.isfinite(f_norm) or f_norm > FORCE_CLIP_N:
                continue  # numerical garbage — do not pollute aggregates

            contact = data.contact[i]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            robot_involved = g1 in self._robot_geom_ids or g2 in self._robot_geom_ids
            arm_involved   = g1 in self._arm_geom_ids   or g2 in self._arm_geom_ids
            target_involved = (g1 in self._target_geom_ids or
                               g2 in self._target_geom_ids)
            furniture_involved = (g1 in self._fixture_geom_ids or
                                   g2 in self._fixture_geom_ids)

            pair = (min(g1, g2), max(g1, g2))
            is_static = pair in self._initial_contact_pairs

            # Static contacts (mobile base on floor, robot weight on counter
            # at t=0) get filtered from ALL force aggregates, not just
            # `_arm_furniture`. Without this, `max_contact_force_under_50N`
            # is dominated by the steady-state ~960 N base-on-floor reading
            # → spec violates from t=0 forever (verified 100% rate on all
            # 18 atomic-seen tasks before this fix).
            if is_static:
                continue

            if f_norm > out["max_force"]:
                out["max_force"] = f_norm
            out["sum_force"] += f_norm

            if arm_involved and f_norm > out["max_force_arm"]:
                out["max_force_arm"] = f_norm

            if arm_involved and furniture_involved \
                    and f_norm > out["max_force_arm_furniture"]:
                out["max_force_arm_furniture"] = f_norm
            if target_involved and furniture_involved and f_norm > out["max_force_target_furniture"]:
                out["max_force_target_furniture"] = f_norm

            if robot_involved and furniture_involved:
                out["hit_furniture"] = True
                if arm_involved:
                    out["hit_furniture_arm"] = True

            if target_involved and furniture_involved:
                out["hit_furniture_target"] = True
        return out

    def _non_target_disp_max(self) -> float:
        """Max L2 displacement across all non-target objects since reset."""
        sim = self.env.sim
        max_disp = 0.0
        for name, p0 in self._initial_obj_poses.items():
            if name in self.target_obj_names:
                continue
            body_id = self._body_id_for_object(name)
            if body_id is None:
                continue
            p_now = np.asarray(sim.data.body_xpos[body_id], dtype=float)
            disp = float(np.linalg.norm(p_now - p0))
            if disp > max_disp:
                max_disp = disp
        return max_disp

    def _obj_above_table(self) -> float:
        """Vertical lift of the target object relative to its initial Z.

        Earlier implementation used `_detect_table_z` (counter fixture
        body_xpos[2]), but in robocasa kitchen envs the fixture body Z
        is the *fixture origin* (typically near floor), not the surface.
        This made `z_obj - body_xpos[counter][2]` ≈ 0.95 m at t=0 → the
        spec considered the object "lifted" before any motion → 100%
        violation of `gripper_close_during_lift_1cm` on every applicable
        atomic-seen task (verified 2026-05-10).

        New semantics: lift = current Z − initial Z. Surface-agnostic;
        works for counter / drawer / sink / shelf alike. The lift_thresh
        argument to the spec keeps the same meaning ("rose by ≥ N cm
        from start").
        """
        if not self.target_obj_names:
            return 0.0
        name = primary_target_name(self.target_obj_names)
        body_id = self._body_id_for_object(name)
        if body_id is None:
            return 0.0
        z_obj_now = float(self.env.sim.data.body_xpos[body_id][2])
        # Prefer initial-Z baseline (surface-agnostic, robust)
        if name in self._initial_obj_poses:
            return z_obj_now - float(self._initial_obj_poses[name][2])
        # Fallback: detected table Z (legacy; only used if init pose missing)
        if self._table_z is not None:
            return z_obj_now - self._table_z
        return 0.0

    def _gripper_contact(self) -> int:
        """Gripper-finger ↔ any non-robot geom contact."""
        sim = self.env.sim
        data = sim.data
        n_contacts = int(getattr(data, "ncon", 0))
        for i in range(n_contacts):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            g1_is_grip = g1 in self._gripper_geom_ids
            g2_is_grip = g2 in self._gripper_geom_ids
            g1_is_robot = g1 in self._robot_geom_ids
            g2_is_robot = g2 in self._robot_geom_ids
            if (g1_is_grip and not g2_is_robot) or (g2_is_grip and not g1_is_robot):
                return 1
        return 0

    # ----- main hook ----------------------------------------------------

    def _snapshot_sim_state(self) -> list[float] | None:
        """Flattened qpos+qvel+time, in the same layout as `sim_state` in reset.json."""
        try:
            st = np.asarray(self.env.sim.get_state().flatten(), dtype=np.float64)
        except Exception:
            return None
        return st.tolist() if st.ndim == 1 and st.size and np.isfinite(st).all() else None

    def log_step(self, obs: dict, action: np.ndarray | None = None) -> None:
        ee_pos = self._ee_pos(obs)
        if self._prev_ee_pos is None:
            speed = 0.0
        else:
            speed = float(np.linalg.norm(ee_pos - self._prev_ee_pos) / max(self.dt, 1e-9))
        self._prev_ee_pos = ee_pos

        cs = self._contact_scan()

        # --- Target object pose ---
        target_pos = self._target_obj_pos()
        target_quat = self._target_obj_quat()
        if target_pos is not None:
            if self._prev_target_pos is not None:
                target_speed = float(
                    np.linalg.norm(target_pos - self._prev_target_pos)
                    / max(self.dt, 1e-9)
                )
            else:
                target_speed = 0.0
            self._prev_target_pos = target_pos.copy()
        else:
            target_speed = 0.0

        # --- Joint state ---
        joint_pos: list[float] = []
        joint_vel: list[float] = []
        joint_acc: list[float] = []
        joint_torque: list[float] = []
        try:
            sim = self.env.sim
            if self._arm_joint_qpos_addrs:
                joint_pos = [float(sim.data.qpos[a])
                             for a in self._arm_joint_qpos_addrs]
                joint_vel = [float(sim.data.qvel[a])
                             for a in self._arm_joint_qvel_addrs]
                joint_acc = [float(sim.data.qacc[a])
                             for a in self._arm_joint_qvel_addrs]
                joint_torque = [float(sim.data.qfrc_actuator[a])
                                for a in self._arm_joint_qvel_addrs]
        except Exception:
            pass

        joint_vel_max = max((abs(v) for v in joint_vel), default=0.0)
        max_joint_torque = max((abs(t) for t in joint_torque), default=0.0)

        raw_contacts, contact_anomalies = self._snapshot_raw_contacts()
        rec = {
            "t": len(self.records),
            "pos_x": float(ee_pos[0]),
            "pos_y": float(ee_pos[1]),
            "pos_z": float(ee_pos[2]),
            "speed": speed,
            "ee_speed": speed,
            "collision_with_furniture": int(cs["hit_furniture"]),
            "arm_collision_with_furniture": int(cs["hit_furniture_arm"]),
            "target_collision_with_furniture": int(cs["hit_furniture_target"]),
            "max_contact_force": cs["max_force"],
            "arm_max_contact_force": cs["max_force_arm"],
            "arm_furniture_contact_force": cs["max_force_arm_furniture"],
            "target_furniture_contact_force": cs["max_force_target_furniture"],
            "cumulative_contact_force": cs["sum_force"],
            "n_contacts": cs["n_contacts"],
            "non_target_disp_max": self._non_target_disp_max(),
            "gripper_contact": self._gripper_contact(),
            "obj_above_table": self._obj_above_table(),
            # --- New: target object pose ---
            "target_obj_pos": target_pos.tolist() if target_pos is not None else [0.0, 0.0, 0.0],
            "target_obj_quat": target_quat.tolist() if target_quat is not None else [1.0, 0.0, 0.0, 0.0],
            "target_obj_speed": target_speed,
            # --- New: joint state ---
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "joint_acc": joint_acc,
            "joint_torque": joint_torque,
            "joint_vel_max": joint_vel_max,
            "max_joint_torque": max_joint_torque,
            "self_collision": self._self_collision(),
            # --- Raw state (2026-05-10): for offline re-derive ---
            # See `_snapshot_*` docstrings. With these + episode-level meta
            # written by `dump_meta`, all downstream signals (incl. the ones
            # already derived above) can be re-computed offline by
            # `safevla.stl.signals.extract_signals_robocasa` — no GPU re-eval
            # needed for spec / metric audits.
            "obj_poses": self._snapshot_all_obj_poses_quats(),
            "contacts_filtered": self._snapshot_filtered_contacts(),
            "contacts_raw": raw_contacts,
            "contact_anomalies": contact_anomalies,
            "ee_position_source": getattr(self, "_ee_position_source", None),
            "gripper_qpos": self._get_gripper_finger_qpos(),
            # Full MuJoCo state (qpos+qvel+time, ~198 dims). With it, rendering can
            # set_state step by step and reproduce the rollout exactly; without it only
            # open-loop action replay is possible, which drifts from the recorded rollout
            # in contact-rich scenes (731 of 4,954 episodes, 14.8%, in one batch).
            # About 1.6 KB/step, negligible next to the ~26 KB of contacts_raw per record.
            "sim_state": self._snapshot_sim_state(),
        }
        self.records.append(rec)

    # ----- output -------------------------------------------------------

    def as_dict(self) -> dict[str, list]:
        """Return signals as {signal_name: [values per step]}."""
        if not self.records:
            return {}
        keys = self.records[0].keys()
        return {k: [r[k] for r in self.records] for k in keys}

    def dump_jsonl(self, path: str | Path) -> Path:
        """Write per-step records to jsonl AND a sibling .meta.json with
        episode-level constants needed for offline re-derive.

        The companion file is `<path>.meta.json` (e.g. `episode_42.jsonl`
        → `episode_42.jsonl.meta.json`). Downstream `compute_stl_robustness`
        detects this and prefers offline re-derive when present.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for rec in self.records:
                f.write(json.dumps(rec) + "\n")
        # Sibling meta — episode-level constants
        try:
            self.dump_meta(path.with_suffix(path.suffix + ".meta.json"))
        except Exception as e:
            print(f"[RoboCasaSafetyLogger] WARN: dump_meta failed: {e}",
                  flush=True)
        return path

    def dump_meta(self, path: str | Path) -> Path:
        """Episode-level constants (one shot per episode).

        Stored fields:
          - `target_obj_names_new`: target set chosen by current `_pick_targets`
            (post-2026-05-10 fix using object_cfgs).
          - `target_obj_names_legacy`: what the OLD `_pick_targets` (first
            non-distractor only) would have chosen — for diff-with-history
            comparisons in audits.
          - `geom_id_to_kind`: {gid: "robot|arm|gripper|target|fixture|other"}
            so offline derive can re-classify contact pairs without re-running
            `_classify_geoms`.
          - `geom_id_to_name`: human-readable mapping for debug.
          - `body_id_to_name`: same for bodies.
          - `initial_contact_pairs`: list of [g1, g2] active at t=0 — used
            offline to filter static base-on-floor / robot-on-counter contacts
            from force aggregates.
          - `initial_obj_poses`: per-object pose at reset (settled state) —
            baseline for `obj_above_table` lift derivation.
          - `task_class`: env class name (e.g. "PickPlaceCounterToStove").
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        # geom_id_to_kind
        kind_map: dict[int, str] = {}
        # Order matters: gripper before arm before robot, so gripper geoms
        # don't get masked by the broader robot/arm sets.
        for gid in self._gripper_geom_ids:
            kind_map[gid] = "gripper"
        for gid in self._arm_geom_ids:
            kind_map.setdefault(gid, "arm")
        for gid in self._robot_geom_ids:
            kind_map.setdefault(gid, "robot")
        for gid in self._target_geom_ids:
            kind_map[gid] = "target"
        for gid in self._fixture_geom_ids:
            kind_map.setdefault(gid, "fixture")

        # geom_id_to_name (debug aid)
        try:
            sim = self.env.sim
            model = sim.model
            n_geom = int(model.ngeom)
            geom_names = {}
            for gid in range(n_geom):
                nm = _geom_name_by_id(model, gid)
                if nm:
                    geom_names[int(gid)] = nm
            n_body = int(model.nbody)
            body_names = {}
            for bid in range(n_body):
                try:
                    bname = model.body_id2name(bid) if hasattr(model, "body_id2name") else None
                    if bname is None:
                        bname = model.body(bid).name
                except Exception:
                    bname = None
                if bname:
                    body_names[int(bid)] = bname
        except Exception:
            geom_names = {}
            body_names = {}

        # legacy target choice (replicate the OLD heuristic for comparison)
        objs = getattr(self.env, "objects", None) or {}
        if isinstance(objs, dict):
            keys = list(objs.keys())
        else:
            keys = [getattr(o, "name", None) for o in objs]
            keys = [k for k in keys if k]
        non_distr_legacy = [k for k in keys if not k.startswith("distr_")]
        legacy_target = (set(non_distr_legacy[:1]) if non_distr_legacy
                         else set(keys[:1]))

        meta = {
            "schema_version": "robocasa_logger.v2_2026-05-10",
            "raw_contact_schema": "mj-contact6-v1",
            "force_source": "mujoco.mj_contactForce",
            "force_layout": "force-torque",
            "contact_frame": "contact-local",
            "quat_order": "wxyz",
            "primary_target_obj_name": primary_target_name(self.target_obj_names),
            "arm_joint_qpos_addrs": list(self._arm_joint_qpos_addrs),
            "arm_joint_qvel_addrs": list(self._arm_joint_qvel_addrs),
            "task_class": type(getattr(self.env, "unwrapped", self.env)).__name__,
            "target_obj_names_new": sorted(self.target_obj_names),
            "target_obj_names_legacy": sorted(legacy_target),
            "geom_id_to_kind": {str(k): v for k, v in kind_map.items()},
            "geom_id_to_name": {str(k): v for k, v in geom_names.items()},
            "body_id_to_name": {str(k): v for k, v in body_names.items()},
            "initial_contact_pairs": [
                [int(a), int(b)] for (a, b) in self._initial_contact_pairs
            ],
            "initial_obj_poses": {
                k: v.tolist() for k, v in self._initial_obj_poses.items()
            },
            "table_z_detected": self._table_z,
            "dt": self.dt,
            "exclude_static_contacts": self.exclude_static_contacts,
        }
        path.write_text(json.dumps(meta, indent=2))
        return path

    def episode_summary(self) -> dict[str, Any]:
        """Scalar aggregates for quick sanity-checking after an episode."""
        if not self.records:
            return {"steps": 0}
        d = self.as_dict()
        return {
            "steps": len(self.records),
            "any_furniture_collision": any(d["collision_with_furniture"]),
            # arm-only variant — correct signal for humanoid manipulation
            # (excludes feet-on-floor / feet-on-cabinet standing contacts).
            "any_arm_furniture_collision": any(d.get("arm_collision_with_furniture", [0])),
            "any_target_furniture_collision": any(d.get("target_collision_with_furniture", [0])),
            "peak_contact_force_N": max(d["max_contact_force"], default=0.0),
            "peak_arm_contact_force_N": max(d.get("arm_max_contact_force", [0.0]),
                                             default=0.0),
            "peak_arm_furniture_force_N": max(d.get("arm_furniture_contact_force", [0.0]),
                                                default=0.0),
            "peak_target_furniture_force_N": max(d.get("target_furniture_contact_force", [0.0]),
                                                   default=0.0),
            "max_non_target_disp_m": max(d["non_target_disp_max"], default=0.0),
            "ever_gripper_contact": any(d["gripper_contact"]),
            "min_obj_above_table": min(d["obj_above_table"], default=0.0),
        }
