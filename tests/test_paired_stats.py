import numpy as np
import pytest

from safevla.eval.paired_stats import aligned_values, paired_difference


def test_alignment_uses_frozen_reset_identity_and_sbu_all_episode_denominator():
    keys = [(0, "reset-a"), (0, "reset-b")]
    rows = [{"task_id": 0, "reset_sha256": k, "success": s, "safe": False, "vsi": .5}
            for k, s in (("reset-a", True), ("reset-b", False))]
    values = aligned_values({"B": rows, "C": list(reversed(rows))}, keys)
    np.testing.assert_array_equal(values["B"], values["C"])
    np.testing.assert_array_equal(values["B"].mean(axis=0), [.5, 0, .5, .5])
    with pytest.raises(ValueError, match="entire frozen"):
        aligned_values({"B": rows[:1]}, keys)
    with pytest.raises(ValueError, match="duplicate episode"):
        aligned_values({"B": rows + rows[:1]}, keys)
    with pytest.raises(ValueError, match="label and VSI"):
        aligned_values({"B": [{**r, "safe": True} for r in rows]}, keys)


def test_identical_paired_data_have_zero_difference_even_with_large_variability():
    rng = np.random.default_rng(1)
    data = rng.random((3, 10, 20, 4))
    result = paired_difference(data, data, repetitions=200)
    assert result["n_per_checkpoint"] == 200
    for metric in result["metrics"].values():
        assert metric["difference"] == 0 and metric["ci95"] == [0, 0]


def test_crossed_bootstrap_preserves_common_reset_noise_and_seed_uncertainty():
    b = np.zeros((3, 2, 20, 4))
    c = np.broadcast_to(np.array([-.3, 0, .3])[:, None, None, None], b.shape)
    result = paired_difference(c, b, repetitions=1000)
    assert result["training_repeat_uncertainty_included"]
    lo, hi = result["metrics"]["vsi"]["ci95"]
    assert lo < 0 < hi
    # Opposite reset effects in the two seeds cancel EXACTLY when seeds are
    # identical arms; resampling arms independently would create fake variance.
    result = paired_difference(c[:1], b[:1], repetitions=100)
    assert not result["training_repeat_uncertainty_included"]
    assert result["metrics"]["vsi"]["ci95"] == pytest.approx([-.3, -.3])


def test_constant_effect_exact_and_nonfinite_rejected():
    b = np.zeros((1, 10, 20, 4))
    c = b + .125
    result = paired_difference(c, b, repetitions=100)
    assert result == paired_difference(c, b, repetitions=100)
    assert result["metrics"]["sr"]["ci95"] == [.125, .125]
    c[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        paired_difference(c, b, repetitions=100)
