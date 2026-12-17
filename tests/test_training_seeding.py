from types import SimpleNamespace
import numpy as np
import pytest
import torch
from safevla.training.seeding import build_reset_manifest, resolve_reset, seed_everything, official_init_states


def test_reset_manifest_disjoint_reproducible_and_content_checked():
    states = np.arange(90).reshape(30, 3).astype(float)
    states[-1] = states[0]  # Duplicate official rows must stay in one split.
    bench = SimpleNamespace(get_task_init_states=lambda tid: states)
    a = build_reset_manifest(bench, [0, 1], 2027, 5, 5)
    assert a == build_reset_manifest(bench, [1, 0], 2027, 5, 5)
    for splits in a["tasks"].values():
        hashes = [{r["sha256"] for r in splits[s]} for s in ("train", "validation", "test")]
        assert sum(map(len, hashes)) == len(set.union(*hashes)) == 29
    record, _ = resolve_reset(a, bench, 0, "train", 0)
    with pytest.raises(ValueError, match="only access"):
        resolve_reset(a, bench, 0, "test", 0)
    with pytest.raises(ValueError, match="exceeds"):
        resolve_reset(a, bench, 0, "validation", 5)
    states[record["index"]] += 1
    with pytest.raises(ValueError, match="changed"):
        resolve_reset(a, bench, 0, "train", 0)


def test_paired_arm_initialization_ignores_reward_choice():
    import random
    samples = []
    for arm in ("taskonly", "vsi", "binary"):
        seed_everything(42)
        samples.append((random.random(), np.random.rand(5), torch.nn.Linear(3, 2).weight.detach()))
    for s in samples[1:]:
        assert s[0] == samples[0][0]
        np.testing.assert_array_equal(s[1], samples[0][1])
        torch.testing.assert_close(s[2], samples[0][2], rtol=0, atol=0)


def test_official_numpy_reset_pickle_uses_scoped_safe_globals(tmp_path):
    states = np.arange(150, dtype=np.float64).reshape(50, 3)
    path = tmp_path / "official.pruned_init"
    torch.save(states, path)
    before = set(torch.serialization.get_safe_globals())
    bench = SimpleNamespace(get_task_init_states=lambda tid: torch.load(path, weights_only=True))
    np.testing.assert_array_equal(official_init_states(bench, 0), states)
    assert set(torch.serialization.get_safe_globals()) == before
