"""run_hf_policy_eval.py is the entry of every queued C5 LIBERO job, so a slip in its
policy table or dispatch fails jobs hours later on a GPU node. These checks run on CPU
with none of the policy stacks installed."""
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from safevla.paths import canonicalize_model  # noqa: E402


@pytest.fixture(scope="module")
def ev():
    spec = importlib.util.spec_from_file_location("run_hf_policy_eval", ROOT / "scripts" / "run_hf_policy_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_policy_has_a_loader_with_the_right_arity(ev):
    for key in ev.POLICY_SPECS:
        loader, per_suite = ev.loader_for(key)
        params = list(inspect.signature(loader).parameters)
        assert params[0] == "policy_key"
        assert ("suite" in params) == per_suite, key


def test_model_names_are_registered_canonical_names(ev):
    for key, spec in ev.POLICY_SPECS.items():
        assert canonicalize_model(spec["model"]) == spec["model"], key
        assert spec["control_mode"] in ("relative", "absolute"), key


def test_per_suite_checkpoint_tables_cover_the_four_suites(ev):
    suites = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
    assert set(ev.VLA_ADAPTER_SUITE_DIR) == suites
    assert set(ev.UNIVLA_SUITE_DIR) == suites
    assert set(ev.INTERNVLA_M1_SUITE_DIR) == suites
    assert set(ev.MEMORYVLA_SUITE_CKPT) == suites
    assert set(ev.OPENVLA_OFT_SUITE_DIR) == suites
    assert set(ev.RIPT_VLA_SUITE_NAME) == suites


def test_submit_script_knows_every_model(ev):
    text = (ROOT / "shells" / "submit_libero_hf.sh").read_text()
    for key, spec in ev.POLICY_SPECS.items():
        assert f"    {spec['model']})" in text, spec["model"]
        assert f"--policy {key}" in text, key


def test_preflight_uses_the_same_loader_and_clears_offline_flags(ev, monkeypatch):
    """Preflight must exercise the real loader, or it proves nothing about the GPU job."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    calls = []
    monkeypatch.setattr(ev, "loader_for", lambda key: (lambda *a, **k: calls.append((a, k)), True))
    ev.preflight("vlanext_libero", "libero_goal")
    assert calls == [(("vlanext_libero", "libero_goal"), {"device": "cpu"})]
    assert "HF_HUB_OFFLINE" not in os.environ and "TRANSFORMERS_OFFLINE" not in os.environ
