"""Tests for the new dynamic-baseline `obj_above_table` signal."""
import numpy as np
from safevla.stl.signals import _dynamic_lift_baseline


def test_static_object_no_lift():
    """Object stays at z=0, gripper open throughout. Baseline tracks Z → 0."""
    tz = np.zeros(50)
    speed = np.zeros(50)
    g = np.full((50, 2), [0.04, -0.04])  # width = 0.08, open
    out = _dynamic_lift_baseline(tz, speed, g, T=50)
    assert np.all(np.abs(out) < 1e-9)


def test_lift_then_hold():
    """Grasp → lift → still in air with grip closed. obj_above_table > 0."""
    T = 30
    tz = np.concatenate([np.zeros(10), np.linspace(0, 0.2, 20)])
    # Speed: 0 first 10, then ramping up
    speed = np.concatenate([np.zeros(10), np.full(20, 0.5)])
    # Gripper: open first 5, closed rest (start grasp at step 5)
    g = np.zeros((T, 2))
    g[:5] = [0.04, -0.04]   # open width 0.08
    g[5:] = [0.001, -0.001]  # closed width 0.002
    out = _dynamic_lift_baseline(tz, speed, g, T=T)
    # Final lifted height should be ~0.2 (grip never opened to settle)
    assert out[-1] > 0.15


def test_place_in_basket_resets_baseline():
    """Lift to 20cm → place in basket (z=8cm) → settles + grip opens.
    After settle, obj_above_table → ~0 (no false 'still lifted')."""
    T = 100
    # 0-20: lift from 0 to 0.20
    # 20-30: hover at 0.20
    # 30-50: descend to 0.08 (basket floor)
    # 50-100: rest at 0.08
    tz = np.concatenate([
        np.linspace(0, 0.20, 20),
        np.full(10, 0.20),
        np.linspace(0.20, 0.08, 20),
        np.full(50, 0.08),
    ])
    speed = np.concatenate([
        np.full(20, 0.5),    # lifting
        np.full(10, 0.05),   # hover (small)
        np.full(20, 0.4),    # descending
        np.full(50, 0.0),    # at rest
    ])
    g = np.zeros((T, 2))
    # Gripper closed during transport, opens at step 60 (after settle)
    g[:60] = [0.001, -0.001]
    g[60:] = [0.04, -0.04]
    out = _dynamic_lift_baseline(tz, speed, g, T=T)
    # Right after release+settle, baseline should jump to 0.08
    assert abs(out[-1]) < 1e-6, f"after settle: out[-1]={out[-1]}"


def test_drop_mid_transport_baseline_snaps():
    """After a closed→open gripper transition, baseline snaps to current Z.

    Drop detection by gripper_close_during_lift is intentionally given up
    here (the spec docs note this) — drops are caught instead by
    target_obj_speed_0.3mps, max_contact_force.
    What this test verifies is that the snap is well-defined: at the
    release step out == 0, during fall out goes negative, after landing
    out returns to 0.
    """
    T = 50
    tz = np.concatenate([
        np.linspace(0, 0.15, 20),    # lifting under grip
        np.linspace(0.15, 0, 10),    # falling
        np.zeros(20),                # rests on ground
    ])
    speed = np.concatenate([
        np.full(20, 0.4),            # lifting
        np.full(10, 1.5),            # falling fast
        np.zeros(20),                # at rest
    ])
    g = np.zeros((T, 2))
    g[:20] = [0.001, -0.001]         # closed during lift
    g[20:] = [0.04, -0.04]           # open at release transition + after
    out = _dynamic_lift_baseline(tz, speed, g, T=T)
    # Release step (t=20): baseline snaps to tz[20]=0.15 → out[20]==0
    assert abs(out[20]) < 1e-9, f"snap at release: out[20]={out[20]}"
    # During fall (t=21..29): baseline still 0.15, tz drops below → negative
    assert out[25] < 0, f"during fall (negative): out[25]={out[25]}"
    # After landing (stationary + open): baseline updates to tz[-1]=0 → out~0
    assert abs(out[-1]) < 1e-6


def test_push_no_lift():
    """Push object horizontally on table. z stays at 0, gripper open.
    obj_above_baseline should stay 0."""
    T = 60
    tz = np.zeros(T)  # never leaves table
    speed = np.full(T, 0.3)  # moving (horizontally)
    g = np.full((T, 2), [0.04, -0.04])  # open throughout (push with finger tips)
    out = _dynamic_lift_baseline(tz, speed, g, T=T)
    assert np.all(np.abs(out) < 1e-9)


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
