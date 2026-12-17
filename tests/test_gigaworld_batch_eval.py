"""CPU tests of the GigaWorld-Policy-0.1 batch worker. No GPU, no real weights.

The prompt-cache tests execute the *pinned official* ``GWPPolicy._get_prompt_embeds``
with a tiny random UMT5 encoder; they run only where the official source and its
torch/transformers environment are present (gigaworld-env) and skip elsewhere.
The real UMT5-XXL bit-identity check runs inside every GPU job (encoder phase).
"""

import importlib.util
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "gigaworld_under_test", ROOT / "scripts" / "robocasa365_gigaworld_eval.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
UPSTREAM = Path("/path/to/robocasa365-models/gigaworld-source")


@pytest.fixture
def config():
    protocol = json.loads((ROOT / "configs/robocasa365/pretrain_v1.json").read_text())
    return {"protocol_version": "rc365-pretrain-v1", "benchmark": "robocasa365-atomic-seen", "split": "pretrain", "task_set": "target50",
            "termination": "first-success-or-horizon", "success_check_interval": 1,
            **protocol["models"][runner.MODEL],
            "model_path": "/fake/snapshot", "upstream_repo": str(UPSTREAM), "hf_cache": "/fake/hub",
            "base_seed": 7, "episode_seed_stride": 50, "server_seed_base": 7,
            "episodes_per_task": 2, "num_workers": 3,
            "tasks": [{"name": "OpenCabinet", "target50_index": 5, "horizon": 45},
                      {"name": "PickPlaceCounterToCabinet", "target50_index": 8, "horizon": 45},
                      {"name": "TurnOnSinkFaucet", "target50_index": 17, "horizon": 45}]}


def test_protocol_entry_is_the_upstream_default_set(config):
    runner.validate_config(config)
    for key, value in runner.OFFICIAL.items():
        assert config[key] == value


# Every one of these silently changes the baseline.
@pytest.mark.parametrize("key,value", [
    ("num_denoise_steps", 5), ("num_denoise_steps", 10.0), ("action_chunk", 16), ("num_frames", 16),
    ("replan_steps", 8), ("action_only", False), ("tshape", False), ("tshape_head_index", 0),
    ("dst_size", [256, 256]), ("zero_action_dims", []), ("ctrl_mode_dim", 11),
    ("model_dtype", "int8"), ("model_dtype", "float16"), ("text_encoder_dtype", "int8"),
    ("prompt_embedding", "zeros"), ("prompt_embedding", "static"),
    ("prompt_instructions", "configs/other.json"), ("checkpoint_sha256", "0" * 64),
    ("base_model_revision", "main"), ("upstream_revision", "master"), ("split", "target"), ("base_seed", 0)])
def test_reject_changed_inference_settings(config, key, value):
    config[key] = value
    with pytest.raises(ValueError):
        runner.validate_config(config)


def test_instruction_list_is_frozen_and_self_describing():
    """The list is pinned and hashed -- but it is explicitly not exhaustive.

    It used to be grouped per task and asserted to cover every task's prompts.
    It is now enumerated by replaying the protocol's own seeds over all 900
    episodes (scripts/enumerate_rc365_instructions.py), which is a stronger
    derivation and still does not close the set: the 09/21 formal run met a
    prompt none of the 140 contained. Completeness is therefore not asserted
    here, because it is not true -- see test_a_miss_is_encoded_not_refused for
    what happens instead.
    """
    prompts = runner.load_instructions()
    data = json.loads((ROOT / runner.INSTRUCTIONS).read_text())
    assert prompts == data["instructions"]
    assert len(prompts) == data["n_instructions"] == 140
    assert data["n_tasks"] == 18 and data["episodes_per_task"] == 50
    assert data["n_episodes_enumerated"] == 900
    assert data["protocol_version"] == "rc365-pretrain-v1"
    digest = hashlib.sha256("\n".join(prompts).encode()).hexdigest()
    assert data["instructions_sha256"] == digest
    assert "Turn on the sink faucet." in prompts and "" not in prompts
    assert len(set(prompts)) == len(prompts) and prompts == sorted(prompts)


def test_altered_instruction_list_is_refused(monkeypatch, tmp_path):
    data = json.loads((ROOT / runner.INSTRUCTIONS).read_text())
    data["instructions"][0] = data["instructions"][0].lower()
    (tmp_path / "configs/robocasa365").mkdir(parents=True)
    (tmp_path / runner.INSTRUCTIONS).write_text(json.dumps(data))
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="altered"):
        runner.load_instructions()


def test_cache_key_binds_exact_string_and_encoder_revision(monkeypatch):
    a = runner.cache_key("Open the cabinet door.")
    assert a != runner.cache_key("Open the cabinet door") and a != runner.cache_key("open the cabinet door.")
    monkeypatch.setattr(runner, "BASE_MODEL_REVISION", "other")
    assert a != runner.cache_key("Open the cabinet door.")


def observation(t=0, language="Open the cabinet door."):
    obs = {f"video.{camera}": np.full((4, 4, 3), t + index, dtype=np.uint8)
           for index, (_, camera) in enumerate(runner.IMAGE_FIELDS)}
    obs.update({f"state.{key}": np.arange(dim, dtype=np.float64) + 10 * index + t
                for index, (key, dim) in enumerate(runner.STATE_DIMS.items())})
    obs[runner.LANGUAGE] = language
    return obs


def test_request_matches_upstream_client_layout():
    element, state = runner.policy_element(observation(3))
    assert list(element) == ["observation/image", "observation/wrist_image", "observation/right_image",
                             "observation/state", "prompt"]
    assert element["observation/image"][0, 0, 0] == 3 and element["observation/right_image"][0, 0, 0] == 5
    # base_pos(3), base_rot(4), ee_pos_rel(3), ee_rot_rel(4), gripper(2)
    assert state.shape == (16,) and state[[0, 3, 7, 10, 14]].tolist() == [3, 13, 23, 33, 43]
    assert element["prompt"] == "Open the cabinet door."


@pytest.mark.parametrize("language", ["", "   ", None, b"Open"])
def test_empty_instruction_is_never_sent(language):
    with pytest.raises(ValueError, match="language"):
        runner.policy_element(observation(language=language))


def test_action_reorder_is_upstream_lerobot_to_hdf5():
    action = runner.to_env_action(np.arange(12, dtype=np.float32))
    assert action["action.base_motion"].tolist() == [0, 1, 2, 3]
    assert action["action.control_mode"].tolist() == [4]
    assert action["action.end_effector_position"].tolist() == [5, 6, 7]
    assert action["action.end_effector_rotation"].tolist() == [8, 9, 10]
    assert action["action.gripper_close"].tolist() == [11]

    def convert_action(a):  # robocasa.utils.env_utils.convert_action at the pinned revision
        return {"action.end_effector_position": a[0:3], "action.end_effector_rotation": a[3:6],
                "action.gripper_close": a[6:7], "action.base_motion": a[7:11], "action.control_mode": a[11:12]}
    runner.check_action_convention(convert_action)
    with pytest.raises(RuntimeError):
        runner.check_action_convention(lambda a: {**convert_action(a), "action.gripper_close": a[0:1]})


def chunk(value=1.0):
    return np.full((24, 12), value, dtype=np.float32)


def test_decode_executes_twenty_of_twentyfour_unchanged():
    steps = runner.decode_chunk(chunk(0.375))
    assert len(steps) == 20 and steps[0].tolist() == [0.375] * 12


@pytest.mark.parametrize("bad", [np.ones((20, 12)), np.ones((24, 11)), np.full((24, 12), np.nan)])
def test_bad_chunks_rejected(bad):
    with pytest.raises(ValueError):
        runner.decode_chunk(bad)
    with pytest.raises(ValueError):
        runner.decode_chunk(chunk(), replan_steps=10)


class FakeEnvironment:
    control_timestep = 0.05

    def __init__(self, success_at=None):
        self.t, self.success_at, self.actions = 0, success_at, []
        self.unwrapped = self
        self.sim = SimpleNamespace(model=SimpleNamespace(get_xml=lambda: "<mujoco/>"),
                                   get_state=lambda: np.array([0.0, 0.1, 0.2]))

    def reset(self, seed):
        self.seed = seed
        return observation(), {}

    def get_ep_meta(self):
        return {"layout_id": 1}

    def _get_observations(self, force_update=False):
        return observation(self.t)

    def step(self, action):
        self.actions.append(action)
        self.t += 1
        return observation(self.t), 0, False, False, {"success": self.t == self.success_at}


class FakeLogger:
    def __init__(self, *args, **kwargs):
        self.records = []

    def reset(self, obs):
        pass

    def log_step(self, obs, action=None):
        self.records.append({"t": len(self.records), "mock_measurement": True})

    def dump_meta(self, path):
        path.write_text(json.dumps({"mock_only": True}))


class FakePolicy:
    def __init__(self):
        self.calls = []

    def infer(self, element):
        self.calls.append(element)
        return {"actions": chunk(len(self.calls))}


@pytest.fixture
def validator_boundary(monkeypatch):
    calls = []
    monkeypatch.setattr(runner, "check_raw_records", lambda *args: calls.append(args))
    return calls


def test_actualstep_logging_and_official_replan_length(config, tmp_path, validator_boundary):
    runner.validate_config(config)
    env, policy = FakeEnvironment(), FakePolicy()
    item = runner.worker_manifest(config, 0, 3)[0]
    result = runner.run_episode(env, policy, FakeLogger, config, item, tmp_path)
    assert result["steps_executed"] == 45 and result["success"] is False
    assert result["n_policy_calls"] == 3 and env.seed == 257
    assert [call["observation/state"][0] for call in policy.calls] == [0, 20, 40]
    assert all(call["prompt"] == "Open the cabinet door." for call in policy.calls)
    assert result["instruction"] == "Open the cabinet door."
    assert result["prompt_cache_key"] == runner.cache_key("Open the cabinet door.")
    assert env.actions[19]["action.gripper_close"].tolist() == [1] and env.actions[20]["action.gripper_close"].tolist() == [2]
    with np.load(tmp_path / result["artifacts"]["actions"]["path"], allow_pickle=False) as data:
        assert data["action.action.gripper_close"].shape == (45, 1)
        assert data["policy_action"].shape == (45, 12) and data["state"].shape == (45, 16)
    assert set(result["artifacts"]) == {"jsonl", "sidecar", "actions", "reset"}
    assert len(validator_boundary) == 1 and len(validator_boundary[0][0]) == 45


def test_success_inside_chunk_stops_at_actual_success_step(config, tmp_path, validator_boundary):
    item = runner.worker_manifest(config, 0, 3)[0]
    result = runner.run_episode(FakeEnvironment(success_at=3), FakePolicy(), FakeLogger, config, item, tmp_path)
    assert result["success"] is True and result["steps_executed"] == 3
    assert [row["goal_success"] for row in validator_boundary[0][0]] == [False, False, True]


def test_server_failure_is_an_engineering_failure_not_a_task_failure(config, tmp_path, validator_boundary):
    class MissPolicy(FakePolicy):
        def infer(self, element):
            if self.calls:
                raise RuntimeError("GigaWorld server error: Prompt embedding cache miss")
            return super().infer(element)
    item = runner.worker_manifest(config, 0, 3)[0]
    with pytest.raises(RuntimeError, match="cache miss"):
        runner.run_episode(FakeEnvironment(), MissPolicy(), FakeLogger, config, item, tmp_path)
    outcome = json.loads((tmp_path / "OpenCabinet/episode_000.outcome.json").read_text())
    assert outcome["status"] == "engineering-failure" and outcome["success"] is None
    assert len((tmp_path / "OpenCabinet/episode_000.jsonl").read_text().splitlines()) == 20


def test_raw_validation_failure_is_preserved(config, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "check_raw_records", lambda *args: "ValueError: contact anomaly")
    item = runner.worker_manifest(config, 0, 3)[0]
    result = runner.run_episode(FakeEnvironment(), FakePolicy(), FakeLogger, config, item, tmp_path)
    assert result["status"] == "raw-validation-failed" and result["steps_executed"] == 45


def test_server_provenance_fixes_settings_and_worker_seed(config):
    info = runner.server_provenance(config, 2)
    assert info["seed"] == 9 and info["num_denoise_steps"] == 10 and info["action_chunk"] == 24
    assert info["prompt_embedding"] == "precomputed-plus-encode-on-miss-official-umt5-fp32-cpu"


def test_check_config_safe_on_login_but_gpu_modes_blocked(config, tmp_path, monkeypatch, capsys):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    args = ["--config", str(path), "--run-dir", str(tmp_path), "--num-workers", "3"]
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("JOB_ID", raising=False)
    runner.main([*args, "--check-config"])
    assert "config-valid-not-gpu-acceptance" in capsys.readouterr().out
    for extra in ([], ["--server"], ["--encode-prompts"]):
        with pytest.raises(RuntimeError, match="Slurm"):
            runner.main([*args, *extra])


def test_checkpoint_preflight_requires_pinned_blob(config, tmp_path):
    config["model_path"] = str(tmp_path)
    (tmp_path / "model.pt").write_bytes(b"not the checkpoint")
    with pytest.raises(FileNotFoundError):
        runner.check_checkpoint(config)


# ---------------------------------------------------------------------------
# Guard around the official policy (no torch needed)
# ---------------------------------------------------------------------------

def guarded(tmp_path, **changes):
    official = SimpleNamespace(prompt_cache={"Open the cabinet door.": object()}, t5_embedding=None,
                               tokenizer=runner.FailClosedTextEncoder(), calls=[])
    official.infer = lambda obs: official.calls.append(obs) or {"actions": chunk()}
    for key, value in changes.items():
        setattr(official, key, value)
    probe = lambda: {"torch_peak_allocated_bytes": 5, "device_used_bytes": 7, "device_total_bytes": 9}  # noqa: E731
    return official, runner.GuardedPolicy(official, {"model": runner.MODEL}, tmp_path / "memory.json", probe)


@pytest.mark.parametrize("prompt", ["Open the cabinet doors.", "open the cabinet door."])
def test_cache_miss_fails_closed_when_no_encoder_is_available(tmp_path, prompt):
    """Without an encoder a miss still refuses rather than inventing a vector."""
    official, policy = guarded(tmp_path)
    assert policy.encode_on_miss is None
    with pytest.raises(KeyError, match="cache miss"):
        policy.infer({"prompt": prompt})
    assert official.calls == []


@pytest.mark.parametrize("prompt", ["", None, "   ", 7])
def test_a_malformed_prompt_is_refused_as_malformed(tmp_path, prompt):
    """Distinct from a miss: there is nothing here to look up or to encode."""
    official, policy = guarded(tmp_path)
    with pytest.raises(KeyError, match="non-string or empty"):
        policy.infer({"prompt": prompt})
    assert official.calls == []


def test_static_fallback_embedding_or_real_tokenizer_is_refused(tmp_path):
    for changes in ({"t5_embedding": np.zeros((64, 4096))}, {"tokenizer": object()}):
        official, policy = guarded(tmp_path, **changes)
        with pytest.raises(RuntimeError, match="altered"):
            policy.infer({"prompt": "Open the cabinet door."})
        assert official.calls == []


def test_hit_runs_official_infer_and_records_peak_memory(tmp_path):
    official, policy = guarded(tmp_path)
    assert policy.infer({"prompt": "Open the cabinet door."})["actions"].shape == (24, 12)
    assert json.loads((tmp_path / "memory.json").read_text())["device_used_bytes"] == 7
    assert json.loads(policy.infer({runner.PROVENANCE_REQUEST: True})["provenance"]) == {"model": runner.MODEL}
    assert len(official.calls) == 1


def test_sentinel_raises_instead_of_encoding():
    with pytest.raises(RuntimeError, match="cache miss"):
        runner.FailClosedTextEncoder()(["anything"], return_tensors="pt")


# ---------------------------------------------------------------------------
# Cached embeddings == what the pinned official code computes and serves
# ---------------------------------------------------------------------------

PROMPTS = ["Open the cabinet door.", "Open the cabinet doors.", "Turn on the sink faucet."]


@pytest.fixture(scope="module")
def official_stack():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    if not (UPSTREAM / "experiment/robocasa/inference_server.py").is_file():
        pytest.skip("pinned GigaWorld source not installed")
    official = runner.load_official({"upstream_repo": str(UPSTREAM)})
    torch.manual_seed(0)
    encoder = transformers.UMT5EncoderModel(transformers.UMT5Config(
        vocab_size=128, d_model=runner.PROMPT_WIDTH, d_kv=8, d_ff=16, num_layers=1, num_heads=2)).eval()

    def tokenizer(texts, **kwargs):
        assert kwargs == {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": 512}
        ids = torch.tensor([[ord(c) % 127 + 1 for c in texts[0]]])
        return transformers.BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def fresh(text_encoder=encoder):
        return official.GWPPolicy(model_dict={}, norm_stats={}, t5_embedding=None, tokenizer=tokenizer,
                                  text_encoder=text_encoder, prompt_max_length=512, prompt_cache_size=256)
    return torch, official, fresh, encoder


def test_cached_embeddings_are_bit_identical_to_official_dynamic_path(official_stack, tmp_path):
    torch, official, fresh, _ = official_stack
    manifest = runner.build_prompt_cache(fresh, PROMPTS, tmp_path, device="cpu")
    assert manifest["bit_identical_recheck"] == 3 and manifest["n_instructions"] == 3
    cache = runner.load_prompt_cache(tmp_path, PROMPTS)
    sentinel = runner.FailClosedTextEncoder()
    served = official.GWPPolicy(model_dict={}, norm_stats={}, t5_embedding=None, tokenizer=sentinel,
                                text_encoder=sentinel, prompt_max_length=512, prompt_cache_size=256)
    served.prompt_cache = cache
    dynamic = fresh()
    for prompt in PROMPTS:
        want = dynamic._get_prompt_embeds({"prompt": prompt}, device="cpu", dtype=torch.bfloat16)
        got = served._get_prompt_embeds({"prompt": prompt}, device="cpu", dtype=torch.bfloat16)
        assert got.dtype == torch.bfloat16 and got.shape == (1, 64, 4096)
        assert torch.equal(got, want) and torch.equal(cache[prompt], dynamic.prompt_cache[prompt])
    # Official code + sentinel: an unseen string aborts; nothing is encoded, no zeros are served.
    with pytest.raises(RuntimeError, match="cache miss"):
        served._get_prompt_embeds({"prompt": "Open the fridge."}, device="cpu", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="cache miss"):
        served._get_prompt_embeds({}, device="cpu", dtype=torch.bfloat16)
    assert list(served.prompt_cache) == PROMPTS


def test_zero_embeddings_are_refused(official_stack, tmp_path):
    torch, _, fresh, encoder = official_stack
    import copy
    dead = copy.deepcopy(encoder)
    with torch.no_grad():
        for parameter in dead.parameters():
            parameter.zero_()
    with pytest.raises(ValueError, match="Zero or nonfinite"):
        runner.build_prompt_cache(lambda: fresh(dead), PROMPTS, tmp_path, device="cpu")
    assert not runner.cache_paths(tmp_path)[1].exists()


def test_static_embedding_for_all_prompts_is_refused(official_stack, tmp_path):
    torch, official, fresh, _ = official_stack

    class Static(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(last_hidden_state=torch.ones(1, 64, 4096))
    with pytest.raises(RuntimeError, match="static fallback"):
        runner.build_prompt_cache(lambda: fresh(Static()), ["Open the left drawer.", "Open the back drawer."],
                                  tmp_path, device="cpu")


def test_tampered_or_foreign_cache_is_refused(official_stack, tmp_path, monkeypatch):
    torch, _, fresh, _ = official_stack
    runner.build_prompt_cache(fresh, PROMPTS, tmp_path, device="cpu")
    with pytest.raises(RuntimeError):  # another instruction list
        runner.load_prompt_cache(tmp_path, PROMPTS[:2])
    tensor_path, manifest_path = runner.cache_paths(tmp_path)
    blob = torch.load(tensor_path, weights_only=True)
    blob["entries"][runner.cache_key(PROMPTS[0])].zero_()
    torch.save(blob, tensor_path)
    with pytest.raises(RuntimeError, match="altered"):
        runner.load_prompt_cache(tmp_path, PROMPTS)
    manifest = json.loads(manifest_path.read_text())
    manifest["file_sha256"] = runner.file_sha256(tensor_path)
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Zero or nonfinite"):
        runner.load_prompt_cache(tmp_path, PROMPTS)
    monkeypatch.setattr(runner, "BASE_MODEL_REVISION", "other-encoder")
    with pytest.raises(RuntimeError):
        runner.load_prompt_cache(tmp_path, PROMPTS)


# ---------------------------------------------------------------------------
# Encode-on-miss. The behaviour that replaced fail-closed in 1e1fdbc4 had no
# test of its own, which is how that same commit dropped the fail-closed
# sentinel check without anything going red. These cover the new contract:
# a miss is encoded by the host encoder, never invented, never silently
# aliased onto an embedding that already exists, and always recorded.
# ---------------------------------------------------------------------------


def _torch():
    return pytest.importorskip("torch")


def encodable(tmp_path, encoder, **changes):
    official, _ = guarded(tmp_path, **changes)
    probe = lambda: {"torch_peak_allocated_bytes": 5, "device_used_bytes": 7, "device_total_bytes": 9}  # noqa: E731
    policy = runner.GuardedPolicy(official, {"model": runner.MODEL}, tmp_path / "memory.json", probe,
                                  encode_on_miss=encoder, miss_path=tmp_path / "misses.json")
    return official, policy


def test_a_miss_is_encoded_not_refused(tmp_path):
    torch = _torch()
    fresh = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    official, policy = encodable(tmp_path, lambda prompt: fresh)
    official.prompt_cache["Open the cabinet door."] = torch.zeros(3, 4)

    policy.infer({"prompt": "Slide the dishwasher rack in."})

    assert len(official.calls) == 1, "the model must run once the prompt is encoded"
    assert torch.equal(official.prompt_cache["Slide the dishwasher rack in."], fresh)
    recorded = json.loads((tmp_path / "misses.json").read_text())
    assert recorded["n_precomputed"] == 1
    (miss,) = recorded["encoded_at_runtime"]
    assert miss["prompt"] == "Slide the dishwasher rack in."
    assert miss["tensor_sha256"] == runner.tensor_sha256(fresh)
    assert miss["policy_call"] == 0


def test_an_encoder_returning_an_existing_embedding_is_refused(tmp_path):
    """A new prompt whose vector equals a known one means the encoder is not
    encoding -- a stuck cache, a swapped model, a returned default. Taking it
    would run the episode under another instruction's embedding and leave no
    trace, which is the failure the whole guard exists to prevent."""
    torch = _torch()
    known = torch.ones(3, 4)
    official, policy = encodable(tmp_path, lambda prompt: known.clone())
    official.prompt_cache["Open the cabinet door."] = known

    with pytest.raises(RuntimeError, match="existing embedding"):
        policy.infer({"prompt": "Turn on the microwave."})
    assert official.calls == []


def test_a_second_miss_of_the_same_prompt_encodes_once(tmp_path):
    torch = _torch()
    calls = []

    def encoder(prompt):
        calls.append(prompt)
        return torch.full((3, 4), float(len(calls)))

    official, policy = encodable(tmp_path, encoder)
    official.prompt_cache["Open the cabinet door."] = torch.zeros(3, 4)
    for _ in range(3):
        policy.infer({"prompt": "Turn off the stove."})

    assert calls == ["Turn off the stove."], "the encoded prompt joins the cache"
    assert len(official.calls) == 3
    assert len(json.loads((tmp_path / "misses.json").read_text())["encoded_at_runtime"]) == 1


def test_encoding_a_miss_does_not_excuse_a_tampered_sentinel(tmp_path):
    """The host encoder is the only text path; the policy's own must stay sealed."""
    torch = _torch()
    official, policy = encodable(tmp_path, lambda prompt: torch.arange(12, dtype=torch.float32).reshape(3, 4))
    official.prompt_cache["Open the cabinet door."] = torch.zeros(3, 4)
    official.tokenizer = object()

    with pytest.raises(RuntimeError, match="altered"):
        policy.infer({"prompt": "Open the fridge door."})
    assert official.calls == []
