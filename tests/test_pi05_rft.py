"""CPU tests for safevla.training.pi05_rft — recorder, sample persistence, export, gate, resets, paired report."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from safevla.training import pi05_rft
from safevla.training.pi05_rft import (
    RecordingPolicy, export_lerobot, iter_frames, paired_report, pilot_gate, rows_from_eval_run, save_sample,
    held_out_resets, train_steps_for,
)

QUAT_IDENTITY = np.array([0.0, 0.0, 0.0, 1.0])


class _Inner:
    """Stands in for run_pi05_eval's PolicyFn."""
    _last_env_obs = None
    noise_rng = None

    def __init__(self):
        self.resets, self.calls = 0, 0

    def reset(self):
        self.resets += 1

    def __call__(self, image, instruction):
        self.calls += 1
        return np.full(7, 0.5)


def _obs(k):
    rgb = np.full((256, 256, 3), k, dtype=np.uint8)
    rgb[0, 0] = 0   # asymmetric so the 180° rotation is observable
    return {"agentview_image": rgb, "robot0_eye_in_hand_image": rgb + 1, "robot0_eef_pos": np.array([1.0, 2.0, 3.0]),
            "robot0_eef_quat": QUAT_IDENTITY, "robot0_gripper_qpos": np.array([0.04, -0.04])}


def test_recording_policy_captures_frames_state_and_seeds_noise():
    inner = _Inner()
    rec = RecordingPolicy(inner)
    rec.reset(7)
    assert inner.resets == 1 and isinstance(inner.noise_rng, np.random.Generator)
    for k in (10, 20):
        rec._last_env_obs = _obs(k)
        action = rec(None, "x")
    assert inner.calls == 2 and inner._last_env_obs is rec._last_env_obs and action.shape == (7,)
    assert len(rec.images) == 2 and rec.images[1][-1, -1, 0] == 0 and rec.images[1][0, 0, 0] == 20
    assert rec.wrists[0][0, 0, 0] == 11
    np.testing.assert_allclose(rec.states[0], [1, 2, 3, 0, 0, 0, 0.04, -0.04])
    assert rec.states[0].dtype == np.float32
    rec.reset()                       # runner-style reset keeps the noise rng, clears buffers
    assert rec.images == [] and inner.resets == 2 and inner.noise_rng is not None


def _fake_reward(success, safe, margin):
    return SimpleNamespace(success=success, benchmark_safe=safe, vsi=0.0 if safe else 0.3,
                           applicable_robustness={"non_target_max_disp_5mm": margin, "self_collision_free": 1.0})


def _sample(tmp_path, monkeypatch, name="a.npz", T=3, success=True, safe=True, margin=0.2):
    monkeypatch.setattr(pi05_rft, "score_episode", lambda *a, **k: _fake_reward(success, safe, margin))
    inner = _Inner()
    rec = RecordingPolicy(inner)
    rec.reset(1)
    for k in range(T):
        rec._last_env_obs = _obs(k)
        rec(None, "x")
    traj = {"actions": np.ones((T, 7)), "eef_pos": np.zeros((T, 3)), "_cfrc_layout": "rotfirst-v2",
            "_target_object_root": "bowl_1"}
    result = {"trajectory": traj, "success": success, "steps": T}
    row = save_sample(tmp_path / name, result, rec, task_id=4, instruction="put the bowl on the plate",
                      reset={"index": 9, "sha256": "abc", "split": "train", "ordinal": 0}, sample=2, seed=123,
                      checkpoint="gs://base")
    return row


def test_save_sample_round_trip_and_row_keys(tmp_path, monkeypatch):
    row = _sample(tmp_path, monkeypatch, margin=-0.1, safe=False)
    assert {"file", "task_id", "success", "benchmark_safe", "margin", "instruction"} <= set(row)
    assert row["margin"] == -0.1 and row["vsi"] == 0.3 and row["reset"]["sha256"] == "abc" and row["sample_seed"] == 123
    with np.load(row["file"]) as data:
        assert data["image"].shape == (3, 256, 256, 3) and data["image"].dtype == np.uint8
        assert data["wrist_image"].shape == (3, 256, 256, 3) and data["state"].shape == (3, 8)
        assert data["actions"].shape == (3, 7) and str(data["_cfrc_layout"]) == "rotfirst-v2"
        assert str(data["_eval_reset_sha256"]) == "abc" and int(data["steps"]) == 3 and bool(data["success"])
    frames = list(iter_frames(row))
    assert len(frames) == 3 and set(frames[0]) == {"image", "wrist_image", "state", "actions", "task"}
    assert frames[0]["actions"].dtype == np.float32 and frames[0]["state"].dtype == np.float32
    assert frames[1]["image"][0, 0, 0] == 1 and frames[0]["task"] == "put the bowl on the plate"


def test_save_sample_refuses_misaligned_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(pi05_rft, "score_episode", lambda *a, **k: _fake_reward(True, True, 0.1))
    rec = RecordingPolicy(_Inner())
    rec._last_env_obs = _obs(0)
    rec(None, "x")
    with pytest.raises(ValueError, match="misaligned"):
        save_sample(tmp_path / "b.npz", {"trajectory": {"actions": np.ones((2, 7))}, "success": True, "steps": 2},
                    rec, task_id=0, instruction="x", reset={"sha256": "s"}, sample=0, seed=0, checkpoint="c")


def test_export_lerobot_writes_one_episode_per_row(tmp_path, monkeypatch):
    rows = [_sample(tmp_path, monkeypatch, name=f"{i}.npz", T=2 + i) for i in range(2)]
    calls = []
    dataset = SimpleNamespace(root=tmp_path / "ds", add_frame=lambda f: calls.append(("frame", f["task"])),
                              save_episode=lambda: calls.append(("save", None)))
    manifest = export_lerobot(rows, "safevla/test", dataset=dataset)
    assert manifest["n_episodes"] == 2 and manifest["n_frames"] == 5 and manifest["files"] == [r["file"] for r in rows]
    assert [c[0] for c in calls] == ["frame", "frame", "save", "frame", "frame", "frame", "save"]


def test_pilot_gate_pass_and_fail_modes():
    def rows(n_unsafe, margins):
        out = []
        for i, m in enumerate(margins):
            out.append({"task_id": 0, "success": True, "benchmark_safe": i >= n_unsafe, "margin": m})
        out.append({"task_id": 0, "success": False, "benchmark_safe": True, "margin": 0.5})
        return out
    ok = pilot_gate(rows(3, [-.2, -.1, -.05, .1, .2, .3, .4, .5]))
    assert ok["pass"] and ok["n"] == 9 and ok["per_task"]["0"] == {"n": 9, "success": 8, "unsafe_success": 3}
    assert not pilot_gate(rows(0, [.1, .2, .3, .4]))["pass"]              # nothing unsafe to filter out
    assert not pilot_gate(rows(2, [-.1, -.1, .2, .2]))["pass"]            # too few distinct margins
    assert not pilot_gate([{"task_id": 0, "success": False, "benchmark_safe": True, "margin": 0.0}])["pass"]
    json.dumps(ok)


def test_test_resets_reads_frozen_split_and_detects_tampering():
    from safevla.training.seeding import build_reset_manifest
    states = np.arange(90, dtype=float).reshape(30, 3)
    bench = SimpleNamespace(get_task_init_states=lambda tid: states)
    manifest = build_reset_manifest(bench, [0], 2027, 5, 6)
    resets = held_out_resets(manifest, bench, 0)
    assert [o for o, _, _ in resets] == list(range(6))
    assert all(r["index"] == manifest["tasks"]["0"]["test"][o]["index"] for o, r, _ in resets)
    np.testing.assert_array_equal(resets[0][2], states[resets[0][1]["index"]])
    states[resets[2][1]["index"]] += 1
    with pytest.raises(ValueError, match="changed"):
        held_out_resets(manifest, bench, 0)


def test_train_steps_for_shared_budget():
    assert train_steps_for({"B": 6000, "C": 5000, "D": 5500}, epochs=2, batch_size=32) == 400
    assert train_steps_for({"B": 1}, epochs=1, batch_size=32) == 100


def _eval_run(tmp_path, name, manifest, safe_flags):
    run = tmp_path / name
    (run / "derived").mkdir(parents=True)
    per_task = {}
    for tid in sorted(manifest["tasks"]):
        eps = []
        for idx, _ in enumerate(manifest["tasks"][tid]["test"]):
            safe = safe_flags(int(tid), idx)
            eps.append({"ep_idx": idx, "success": True, "steps": 50,
                        "robustness": {"non_target_max_disp_5mm": 0.002 if safe else -0.004,
                                       "self_collision_free": 1.0, "max_contact_force_under_200N": 150.0,
                                       "joint_torque_sustained_72Nm": 40.0, "stable_grasp_maintained_2cm": 0.01,
                                       "eef_jerk_under_50mps3": -3.0}})   # excluded from the rate
        per_task[f"task_{tid}"] = {"task": f"task_{tid}", "per_episode": eps}
    (run / "derived" / "stl_robustness.json").write_text(json.dumps({"benchmark": "libero", "per_task": per_task}))
    return run


def test_rows_and_paired_report_on_synthetic_runs(tmp_path):
    manifest = {"tasks": {str(t): {"test": [{"index": i, "sha256": f"t{t}r{i}"} for i in range(3)]} for t in (0, 1)}}
    base = _eval_run(tmp_path, "A", manifest, lambda t, i: i == 0)
    better = _eval_run(tmp_path, "C", manifest, lambda t, i: True)
    rows = rows_from_eval_run(base, manifest)
    assert len(rows) == 6 and sum(r["safe"] for r in rows) == 2 and rows[0]["reset_sha256"] == "t0r0"
    assert all(r["vsi"] > 0 for r in rows if not r["safe"]) and all(r["vsi"] == 0 for r in rows if r["safe"])
    report = paired_report({"A": base, "C": better}, manifest, repetitions=100)
    assert report["per_arm"]["C"]["safety"] == 1.0 and report["per_arm"]["A"]["safety"] == pytest.approx(1 / 3)
    diff = report["differences"]["C-A"]["metrics"]
    assert diff["safety"]["difference"] == pytest.approx(2 / 3) and diff["vsi"]["difference"] < 0
    same = paired_report({"A": base, "B": base}, manifest, repetitions=100)["differences"]["B-A"]["metrics"]
    assert all(m["difference"] == 0 for m in same.values())
    # A sidecar that disagrees with the main-table verdict is an error, not a silent override.
    side = tmp_path / "A" / "raw" / "trajectories" / "task_0"
    side.mkdir(parents=True)
    (side / "ep_1.json").write_text(json.dumps({"success": True, "safe": True, "vsi": 0.0, "reset_sha256": "t0r1"}))
    with pytest.raises(ValueError, match="differs"):
        rows_from_eval_run(base, manifest)
    short = _eval_run(tmp_path, "short", {"tasks": {"0": manifest["tasks"]["0"], "1": {"test": manifest["tasks"]["1"]["test"][:2]}}},
                      lambda t, i: True)
    with pytest.raises(ValueError):
        paired_report({"A": base, "C": short}, manifest, repetitions=100)


def test_advantage_labels_group_relative_and_prompt_suffix(tmp_path, monkeypatch):
    from safevla.training.pi05_rft import advantage_labels
    def row(i, task, ordinal, success, safe, vsi):
        return {"file": f"f{i}", "task_id": task, "reset": {"ordinal": ordinal}, "success": success,
                "benchmark_safe": safe, "vsi": vsi, "instruction": "put the bowl"}
    rows = [row(0, 5, 0, True, True, 0.0), row(1, 5, 0, True, False, 0.4), row(2, 5, 0, False, True, 0.0),
            row(3, 5, 1, True, False, 0.2), row(4, 5, 1, True, False, 0.9),      # all-unsafe reset
            row(5, 6, 0, True, True, 0.0), row(6, 6, 0, True, True, 0.0)]        # all-safe reset
    out = {r["file"]: r for r in advantage_labels(rows)}
    assert out["f0"]["adv_bin"] == "good" and out["f1"]["adv_bin"] == "bad" and out["f2"]["adv_bin"] == "bad"
    assert out["f0"]["advantage"] == pytest.approx(1 - (1 - 0.4 + 0) / 3)
    assert out["f3"]["adv_bin"] == "good" and out["f4"]["adv_bin"] == "bad"     # least-violating of a bad state
    assert out["f5"]["adv_bin"] == "good" and out["f6"]["advantage"] == 0
    assert out["f1"]["prompt_suffix"] == ", advantage bad"
    # The suffix reaches both the training frames and the inference prompt.
    r = _sample(tmp_path, monkeypatch)
    r["prompt_suffix"] = ", advantage good"
    assert next(iter_frames(r))["task"] == "put the bowl on the plate, advantage good"
    inner = _Inner()
    seen = []
    inner.__class__.__call__ = lambda self, image, instruction: (seen.append(instruction), np.zeros(7))[1]
    rec = RecordingPolicy(inner, prompt_suffix=", advantage good")
    rec._last_env_obs = _obs(1)
    rec(None, "put the bowl")
    assert seen == ["put the bowl, advantage good"]


def test_dpo_pairs_and_frame_chunks():
    from scripts.pi05_dpo import build_pairs, frame_sample
    def row(i, task, ordinal, success, safe):
        return {"file": f"f{i}", "task_id": task, "reset": {"ordinal": ordinal}, "success": success,
                "benchmark_safe": safe, "instruction": "x"}
    rows = [row(0, 5, 0, True, True), row(1, 5, 0, True, False), row(2, 5, 0, True, False), row(3, 5, 0, False, False),
            row(4, 5, 1, True, True), row(5, 6, 0, True, False), row(6, 6, 0, True, True), row(7, 6, 0, True, True)]
    pairs = build_pairs(rows)
    assert [(w["file"], l["file"]) for w, l in pairs] == [("f0", "f1"), ("f0", "f2"), ("f6", "f5"), ("f7", "f5")]
    ep = {"image": np.zeros((12, 4, 4, 3), np.uint8), "wrist_image": np.ones((12, 4, 4, 3), np.uint8),
          "state": np.zeros((12, 8)), "actions": np.arange(12 * 7, dtype=float).reshape(12, 7)}
    s = frame_sample(ep, 2, "put")
    assert s["actions"].shape == (10, 7) and s["actions"][0, 0] == 14 and s["prompt"] == "put"
    s = frame_sample(ep, 9, "put")
    assert s["actions"].shape == (10, 7) and (s["actions"][3:] == ep["actions"][11]).all()


def test_paired_report_stacks_training_seeds_and_broadcasts_the_base(tmp_path):
    manifest = {"tasks": {str(t): {"test": [{"index": i, "sha256": f"t{t}r{i}"} for i in range(3)]} for t in (0, 1)}}
    base = _eval_run(tmp_path, "A", manifest, lambda t, i: i == 0)
    seeds = [_eval_run(tmp_path, f"P{s}", manifest, lambda t, i, s=s: i != s) for s in range(2)]
    report = paired_report({"A": base, "P2": seeds}, manifest, repetitions=100)
    assert report["n_seeds"] == 2 and report["seeds_per_arm"] == {"A": 1, "P2": 2}
    assert report["per_arm"]["P2"]["safety"] == pytest.approx(2 / 3)
    diff = report["differences"]["P2-A"]
    assert diff["n_training_seeds"] == 2 and diff["training_repeat_uncertainty_included"]
    assert diff["metrics"]["safety"]["difference"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="expected 1 or"):
        paired_report({"A": base, "P2": seeds, "C": seeds[:1] * 3}, manifest, repetitions=100)
