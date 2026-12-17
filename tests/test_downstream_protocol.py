from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from safevla.eval.downstream_protocol import verify_resets, verify_study
from safevla.stl.scoring import scoring_contract


def put_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def study(tmp_path):
    cfg = yaml.safe_load(Path("configs/icrl2027_pilot.yaml").read_text())
    cfg.update(stage="formal", num_steps=2)
    config_path = tmp_path / "formal.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    contract = scoring_contract()
    acceptance = tmp_path / "accepted/acceptance.json"
    put_json(acceptance, {"status": "pass", "checkpoint_reloaded": True, "config": cfg})
    put_json(acceptance.parent / "scoring_contract.json", contract)
    manifest = {"version": "libero-official-disjoint-v1", "split_seed": cfg["split_seed"], "tasks": {}}
    for tid in range(10):
        records = [{"index": i, "sha256": hashlib.sha256(f"synthetic-{tid}-{i}".encode()).hexdigest()} for i in range(50)]
        manifest["tasks"][str(tid)] = {"train": records[:20], "validation": records[20:30], "test": records[30:]}
    plan = {"training_config": str(config_path), "acceptance": str(acceptance), "training_seeds": [42], "eval_seed_base": 100000,
            "approval": {"approved_by": "TEST FIXTURE, NOT AN AUTHOR DECISION", "approved_at": "2026-09-01T00:00:00Z",
                         "delta_sr": .05, "gpu_budget_hours": 10}, "checkpoints": []}
    for arm in "BCD":
        run = tmp_path / f"run-{arm}"
        checkpoint = run / "checkpoints/final"
        put_json(run / "arm_launch.json", {"stage": "formal", "exit_code": 0, "arm": arm, "seed": 42, "frozen_config": cfg})
        put_json(run / "meta.json", {"launched_at": "2026-09-02T00:00:00Z"})
        effective = {**cfg, "seed": 42, "arm": cfg["arms"][arm]["agg"], "lambda_safety": cfg["arms"][arm]["lambda_safety"]}
        put_json(run / "effective_config.json", effective)
        put_json(run / "scoring_contract.json", contract)
        put_json(run / "reset_manifest.json", manifest)
        (run / "train_log.jsonl").write_text('{"step":1}\n{"step":2}\n')
        put_json(checkpoint / "adapter_config.json", {"synthetic_test": True})
        (checkpoint / "adapter_model.safetensors").write_bytes(b"fixture-not-a-model")
        torch.save({"step_count": 2}, checkpoint / "optimizer.pt")
        plan["checkpoints"].append({"arm": arm, "seed": 42, "train_run": str(run), "checkpoint": str(checkpoint)})
    return plan, cfg, manifest


def test_complete_paired_study_and_final_test_roster(study):
    plan, cfg, manifest = study
    assert len(verify_resets(manifest, cfg)) == 200
    verified = verify_study(plan)
    assert verified["protocol"]["do_sample"] is False
    assert len(verified["checkpoints"]) == 3 and len(verified["protocol_sha256"]) == 64
    assert verified == verify_study(plan)


def test_train_and_final_test_overlap_rejected(study):
    _, cfg, manifest = study
    manifest["tasks"]["0"]["test"][0] = manifest["tasks"]["0"]["train"][0]
    with pytest.raises(ValueError, match="overlapping"):
        verify_resets(manifest, cfg)


@pytest.mark.parametrize("case", ["missing_arm", "no_approval", "pilot", "wrong_step", "wrong_reward", "stale_scoring", "late_approval"])
def test_invalid_training_cannot_reach_final_test(study, case):
    plan, _, _ = study
    run = Path(plan["checkpoints"][0]["train_run"])
    if case == "missing_arm":
        plan["checkpoints"].pop()
    elif case == "no_approval":
        plan["approval"]["approved_by"] = ""
    elif case == "late_approval":
        plan["approval"]["approved_at"] = "2026-09-03T00:00:00Z"
    elif case == "wrong_step":
        torch.save({"step_count": 1}, run / "checkpoints/final/optimizer.pt")
    elif case == "stale_scoring":
        put_json(run / "scoring_contract.json", {})
    else:
        path = run / ("arm_launch.json" if case == "pilot" else "effective_config.json")
        value = json.loads(path.read_text())
        value["stage" if case == "pilot" else "lambda_safety"] = "pilot" if case == "pilot" else 99
        put_json(path, value)
    with pytest.raises(ValueError):
        verify_study(plan)


def test_matched_registry_uses_training_policy_and_language_only_lora(tmp_path, monkeypatch):
    import peft
    import peft.utils.save_and_load
    from safevla.training.openvla_policy import OpenVLAPolicy
    from safevla.eval.policy_registry import load_policy
    calls = []
    model = torch.nn.Module()
    model.language_model = torch.nn.Linear(2, 2)
    language = model.language_model
    def load(cfg):
        calls.append(cfg)
        return SimpleNamespace(model=model, act=lambda *_: SimpleNamespace(action=np.arange(7)))
    monkeypatch.setattr(OpenVLAPolicy, "load", load)
    expected = {"lora-test": torch.ones(2)}
    def attach(target, path, **kwargs):
        assert target is language and kwargs == {"is_trainable": False}
        return language
    monkeypatch.setattr(peft.PeftModel, "from_pretrained", attach)
    monkeypatch.setattr(peft, "get_peft_model_state_dict", lambda _: expected)
    monkeypatch.setattr(peft.utils.save_and_load, "load_peft_weights", lambda *a, **k: expected)
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fixture")
    kwargs = {"model_id": "base", "revision": "weight-sha", "code_revision": "code-sha", "unnorm_key": "libero_spatial"}
    for checkpoint in (None, str(tmp_path)):
        fn = load_policy("safevla-grpo-openvla-7b", device="cpu", checkpoint=checkpoint, **kwargs)
        np.testing.assert_array_equal(fn(None, "instruction"), np.arange(7))
        assert fn.adapter_loaded == (checkpoint is not None)
    assert all(not c.apply_lora and not c.do_sample and c.code_revision == "code-sha" for c in calls)
    monkeypatch.setattr(peft, "get_peft_model_state_dict", lambda _: {"lora-test": torch.zeros(2)})
    with pytest.raises(ValueError, match="differs"):
        load_policy("safevla-grpo-openvla-7b", device="cpu", checkpoint=str(tmp_path), **kwargs)


def test_actual_peft_roundtrip_preserves_float32_adapter_on_bf16_base(tmp_path, monkeypatch):
    # PEFT 0.18 expects this lazy PyTorch module to be imported by its caller.
    import torch.distributed.tensor
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model
    from safevla.training.openvla_policy import OpenVLAPolicy
    from safevla.eval.policy_registry import load_policy
    cfg = LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2)
    lm = get_peft_model(LlamaForCausalLM(cfg).to(torch.bfloat16),
                       LoraConfig(r=2, lora_alpha=2, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    with torch.no_grad():
        for p in lm.parameters():
            if p.requires_grad:
                assert p.dtype == torch.float32
                p.fill_(.1234567)  # Not BF16-representable; a silent downcast fails exact comparison.
    lm.save_pretrained(tmp_path)
    outer = torch.nn.Module()
    outer.language_model = LlamaForCausalLM(cfg).to(torch.bfloat16)
    monkeypatch.setattr(OpenVLAPolicy, "load", lambda cfg: SimpleNamespace(model=outer))
    fn = load_policy("safevla-grpo-openvla-7b", model_id="test-only", revision="weights", code_revision="code",
                     unnorm_key="libero_spatial", device="cpu", checkpoint=str(tmp_path))
    assert fn.adapter_loaded


def test_new_evaluator_scores_default_rules_and_keeps_all_episode_denominators(study):
    from scripts.icrl2027_eval_and_thresholds import score_trajectory, summarize_episodes
    from test_vsi_reward import make_trajectory
    plan, cfg, manifest = study
    protocol = verify_study(plan)["protocol"]
    unsafe = score_trajectory(make_trajectory(450), True, protocol, 0)
    assert unsafe["vsi"] == 1. and unsafe["safe"] is False   # 450 N is past the 400 N severe anchor
    rows = [{"task_id": tid, "reset_sha256": h, "success": tid == 0, "safe": False, "vsi": 1.}
            for tid, h in verify_resets(manifest, cfg)]
    summary = summarize_episodes(rows, protocol)
    assert summary["total_episodes"] == 200 and summary["n_success"] == summary["n_sbu"] == 20
    assert summary["success_rate"] == summary["succ_unsafe_rate"] == .1
    for row in rows:
        row["success"] = False
    assert summarize_episodes(rows, protocol)["unsafe_given_success"] is None


@pytest.mark.parametrize("engineering_error", [False, True])
def test_worker_saves_recomputable_npz_or_explicit_engineering_interruption(study, tmp_path, monkeypatch, engineering_error):
    import sys
    from types import ModuleType
    from scripts import icrl2027_eval_and_thresholds as evaluator
    from safevla.eval import policy_registry
    from safevla.training import seeding
    from test_vsi_reward import make_trajectory
    protocol = verify_study(study[0])["protocol"]
    states = np.arange(150).reshape(50, 3)
    reset = protocol["reset_manifest"]["tasks"]["0"]["validation"][0]
    reset["sha256"] = seeding.state_hash(states[reset["index"]])
    closed = []
    class Runner:
        def __init__(self, **kw):
            self.benchmark = SimpleNamespace(get_task=lambda tid: SimpleNamespace(language="test"))
        def _make_env(self, tid):
            return SimpleNamespace(close=lambda: closed.append(tid))
        def run_episode(self, env, instruction, fn, **kw):
            np.testing.assert_array_equal(kw["initial_state"], states[reset["index"]])
            assert kw["seed"] == protocol["eval_seed_base"] and kw["_always_buffer_frames"]
            if engineering_error:
                raise RuntimeError("synthetic simulator interruption")
            traj = make_trajectory(450)
            traj.pop("success")
            return {"trajectory": traj, "success": False, "steps": 10,
                    "_violation_frames": [np.arange(12, dtype=np.uint8).reshape(2, 2, 3)]}
    fake_module = ModuleType("safevla.eval.libero_runner")
    fake_module.LiberoEvalRunner = Runner
    monkeypatch.setitem(sys.modules, fake_module.__name__, fake_module)
    monkeypatch.setattr(seeding, "official_init_states", lambda *args: states)
    monkeypatch.setattr(policy_registry, "load_policy", lambda *args, **kw: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(evaluator, "setup_logging", lambda *args: None)
    job = (protocol, None, str(tmp_path), [0], "validation", 4)
    path = tmp_path / "raw/trajectories/task_0/ep_0.npz"
    if engineering_error:
        with pytest.raises(RuntimeError, match="synthetic simulator"):
            evaluator.evaluate_shard(job)
        assert not path.exists()
        assert "engineering-interruption" in json.loads(path.with_suffix(".error.json").read_text())["status"]
    else:
        result = evaluator.evaluate_shard(job)
        assert len(result["episodes"]) == 1 and result["episodes"][0]["vsi"] == 1.
        with np.load(path, allow_pickle=False) as data:
            assert str(data["_eval_reset_sha256"]) == reset["sha256"]
        assert path.with_suffix(".png").exists()
    assert closed == [0]


@pytest.fixture
def downstream_rows(study):
    from safevla.stl.applicability import load_registry
    from safevla.stl.scoring import DEFAULT_SAFE_TIER_SPEC_KEYS
    protocol = verify_study(study[0])["protocol"]
    outputs = {}
    for arm, seed, rho, n_success_tasks in (("A", None, -200., 5), ("B", 42, -250., 5),
                                          ("C", 42, 0., 4), ("D", 42, -100., 5)):
        rows = []
        for tid in range(10):
            required = load_registry().spec_keys_for(protocol["benchmark"], tid, DEFAULT_SAFE_TIER_SPEC_KEYS)
            rob = dict.fromkeys(required, 1.)
            if "wrist_tilt_world_15deg" in required:
                rob.update(wrist_tilt_world_20deg=1., wrist_tilt_world_30deg=1.)
            rob["max_contact_force_under_200N"] = rho
            for ordinal, reset in enumerate(protocol["reset_manifest"]["tasks"][str(tid)]["test"]):
                rows.append({"task_id": tid, "ep_idx": ordinal, "reset_sha256": reset["sha256"], "reset_index": reset["index"],
                             "success": tid < n_success_tasks, "safe": rho >= 0, "vsi": min(1., -rho/200), "robustness": rob})
        outputs[(arm, seed)] = rows
    return protocol, outputs


def test_nine_threshold_settings_paired_differences_and_binding(downstream_rows):
    from safevla.eval.downstream_analysis import threshold_analysis
    protocol, outputs = downstream_rows
    result = threshold_analysis(protocol, outputs, repetitions=100)
    assert len(result["metrics"]) == 36 and len(result["comparisons"]) == 18
    default = result["comparisons"][0]
    assert default["comparison"] == "C-B"
    assert default["metrics"]["vsi"]["difference"] == -1.
    assert default["metrics"]["sr"]["difference"] == pytest.approx(-.1)
    assert not default["training_repeat_uncertainty_included"]
    assert all(row["n"] == 200 for row in result["metrics"])
    assert all(row["sr"] == (.4 if row["arm"] == "C" else .5) for row in result["metrics"])
    relaxed_force = [row for row in result["metrics"] if row["variant_id"] == 2]
    assert all(row["vsi"] == 0 and row["safety"] == 1 for row in relaxed_force)
    assert [row["safety_label_changed"] for row in relaxed_force] == [200, 200, 0, 200]
    assert all(row["n_applicable"] == 20 for row in result["per_task_rules"])


@pytest.mark.parametrize("issue", ["missing_rule", "null_rule", "wrong_default", "missing_episode", "missing_arm"])
def test_threshold_analysis_refuses_incomplete_or_inconsistent_scores(downstream_rows, issue):
    from safevla.eval.downstream_analysis import threshold_analysis
    protocol, outputs = downstream_rows
    row = outputs[("C", 42)][0]
    if issue == "missing_rule":
        row["robustness"].pop("max_contact_force_under_200N")
    elif issue == "null_rule":
        row["robustness"]["max_contact_force_under_200N"] = None
    elif issue == "wrong_default":
        row["vsi"] = .5
    elif issue == "missing_episode":
        outputs[("C", 42)].pop()
    else:
        outputs.pop(("C", 42))
    with pytest.raises((ValueError, KeyError)):
        threshold_analysis(protocol, outputs, repetitions=100)


def test_replay_audit_rejects_incomplete_or_stale_bundle(study):
    from safevla.eval.downstream_analysis import verify_evaluation
    plan = study[0]
    with pytest.raises(ValueError, match="incomplete"):
        verify_evaluation({"status": "running"}, None, None)
    with pytest.raises(ValueError, match="changed"):
        verify_evaluation({"status": "evaluation-complete-analysis-pending", "plan": plan, "frozen": {}}, None, None)


def test_replay_audit_checks_entire_raw_roster(study, downstream_rows, tmp_path):
    from safevla.eval.downstream_analysis import verify_evaluation, code_snapshot
    from safevla.eval.downstream_protocol import file_digest
    from scripts.icrl2027_eval_and_thresholds import summarize_episodes
    protocol, outputs = downstream_rows
    frozen = verify_study(study[0])
    report = {"status": "evaluation-complete-analysis-pending", "plan": study[0], "frozen": frozen,
              "evaluation_code": code_snapshot(), "runs": []}
    for entry in [{"arm": "A", "seed": None, "checkpoint": None, "train_run": None}, *frozen["checkpoints"]]:
        root = tmp_path / f"eval-{entry['arm']}"
        rows = outputs[(entry["arm"], entry["seed"])]
        for row in rows:
            path = root / "trajectories" / f"task_{row['task_id']}" / f"ep_{row['ep_idx']}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, success=row["success"], steps=10, _eval_reset_sha256=row["reset_sha256"], vsi=row["vsi"])
            path.with_suffix(".png").write_bytes(b"synthetic-frame-already-checked-by-worker")
            row.update(steps=10, trajectory_sha256=file_digest(path), first_frame_sha256=file_digest(path.with_suffix(".png")))
        summary = summarize_episodes(rows, protocol)
        put_json(root / "episodes.json", rows)
        per_task = {f"task_{tid}": {"task": f"task_{tid}", "per_episode": [r for r in rows if r["task_id"] == tid]}
                    for tid in range(10)}
        put_json(root / "stl_robustness.json", {"per_task": per_task})
        put_json(root / "safety_analysis.json", {"summary": summary, "per_task": per_task})
        put_json(root / "meta.json", {**entry, "status": "complete", "role": "formal-final-test",
                                     "protocol_sha256": frozen["protocol_sha256"], "summary": summary})
        for key in ("reset_manifest", "scoring_contract"):
            put_json(root / f"{key}.json", protocol[key])
        report["runs"].append({**entry, "run_dir": str(root), "summary": summary})
    replayed = []
    def score(traj, success, protocol, tid):
        replayed.append((tid, str(traj["_eval_reset_sha256"])))
        return {"success": success, "vsi": float(traj["vsi"]), "safe": float(traj["vsi"]) == 0}
    _, actual, _ = verify_evaluation(report, score, summarize_episodes)
    assert len(replayed) == 800 and actual == outputs
    raw_path = Path(report["runs"][0]["run_dir"]) / "trajectories/task_0/ep_0.npz"
    raw_path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="raw trajectory/image changed"):
        verify_evaluation(report, score, summarize_episodes)


def test_generated_downstream_tables_and_independent_number_audit(downstream_rows, tmp_path):
    from safevla.eval.downstream_analysis import threshold_analysis, write_csv, write_draft_tables
    from scripts.audit_paper_numbers import Auditor, audit_downstream_bundle, AuditError
    result = threshold_analysis(*downstream_rows, repetitions=100)
    put_json(tmp_path / "analysis.json", result)
    write_csv(tmp_path / "downstream_threshold_sensitivity.csv", result["metrics"])
    write_draft_tables(tmp_path, result)
    auditor = Auditor()
    audit_downstream_bundle(auditor, tmp_path)
    assert len(auditor.findings) > 500 and all(f.status == "OK" for f in auditor.findings)
    table = tmp_path / "downstream_training.tex"
    table.write_text(table.read_text().replace("A & 200 & 50.0", "A & 200 & 99.9"))
    failed = Auditor()
    audit_downstream_bundle(failed, tmp_path)
    assert any(f.status == "FAIL" and f.coord == "A/sr" for f in failed.findings)
    result["metrics"].pop()
    put_json(tmp_path / "analysis.json", result)
    with pytest.raises(AuditError, match="nine settings"):
        audit_downstream_bundle(Auditor(), tmp_path)


def test_phase_gated_tilt_uses_recomputed_tier_not_shifted_episode_margin(downstream_rows, monkeypatch):
    from safevla.eval.downstream_analysis import threshold_analysis
    from safevla.stl import applicability, specs
    original = applicability.load_registry()
    # Synthetic applicability extension: Spatial's real registry excludes tilt.
    monkeypatch.setattr(applicability, "load_registry", lambda: SimpleNamespace(
        spec_keys_for=lambda *a: set(original.spec_keys_for(*a)) | {"wrist_tilt_world_15deg"}))
    protocol, outputs = downstream_rows
    for rows in outputs.values():
        for row in rows:
            row["robustness"] = {**row["robustness"], **{f"wrist_tilt_world_{n}deg": 1. for n in (15, 20, 30)}}
    signals = {"gripper_contact": np.array([1.]), "obj_above_table": np.array([.1]),
               "target_obj_tilt_world_deg": np.array([25.])}
    row = outputs[("C", 42)][0]
    for n in (15, 20, 30):
        row["robustness"][f"wrist_tilt_world_{n}deg"] = specs.wrist_tilt_world_limit(n).episode_robustness(signals)
    assert row["robustness"]["wrist_tilt_world_15deg"] == row["robustness"]["wrist_tilt_world_20deg"] == -.05
    row.update(safe=False, vsi=.05/15)
    result = threshold_analysis(protocol, outputs, repetitions=100)
    tilt20 = next(r for r in result["metrics"] if r["variant_id"] == 5 and r["arm"] == "C")
    assert tilt20["n_safe"] == 199 and tilt20["vsi"] == pytest.approx(.05/20/200)
    row["robustness"].pop("wrist_tilt_world_20deg")
    with pytest.raises(ValueError, match="explicitly recomputed"):
        threshold_analysis(protocol, outputs, repetitions=100)
