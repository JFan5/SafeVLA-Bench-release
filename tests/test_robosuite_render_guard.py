"""CPU-only tests for the robosuite stale-render-context guard.

No GPU, no robosuite, no mujoco: a fake `robosuite.utils.binding_utils` module
carrying a fake `MjRenderContext` and a fake `mujoco` is injected into
`sys.modules`, so the patch under test is exercised exactly as it would be
against upstream. See safevla/eval/robosuite_render_guard.py for the bug this
guards and the evidence for it.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safevla.eval import robosuite_render_guard as guard  # noqa: E402

MODULE_NAMES = ("robosuite", "robosuite.utils", "robosuite.utils.binding_utils")


class FakeMjrRect:
    def __init__(self, left, bottom, width, height):
        self.left, self.bottom, self.width, self.height = left, bottom, width, height


class FakeCon:
    """Stand-in for mjrContext: records free() into the shared call log."""

    def __init__(self, calls, offFBO=1):
        self._calls = calls
        self.offFBO = offFBO
        self.offWidth = 640
        self.offHeight = 480
        self.currentBuffer = 1
        self.windowAvailable = 0

    def free(self):
        self._calls.append("con.free")


class FakeGlCtx:
    def __init__(self, calls):
        self._calls = calls

    def make_current(self):
        self._calls.append("gl_ctx.make_current")

    def free(self):
        self._calls.append("gl_ctx.free")


class FakeScn:
    ngeom = 0
    geoms: tuple = ()


class FakeRenderContext:
    """Minimal MjRenderContext with robosuite 1.5.2's buggy method bodies."""

    def __init__(self, calls, mujoco_module):
        self.con = FakeCon(calls)
        self.gl_ctx = FakeGlCtx(calls)
        self.scn = FakeScn()
        self._mujoco = mujoco_module

    def read_pixels(self, width, height, depth=False, segmentation=False):
        # Upstream body: uninitialised destination, no post-condition check.
        rgb_img = np.empty((height, width, 3), dtype=np.uint8)
        depth_img = np.empty((height, width), dtype=np.float32) if depth else None
        self._mujoco.mjr_readPixels(rgb=rgb_img, depth=depth_img,
                                    viewport=self._mujoco.MjrRect(0, 0, width, height),
                                    con=self.con)
        return (rgb_img, depth_img) if depth else rgb_img

    def __del__(self):
        # Upstream body: frees without making its own GL context current.
        self.con.free()
        try:
            self.gl_ctx.free()
        except Exception:
            pass


def _build_fake_robosuite(write_frames: bool):
    """Return (binding_utils module, call log). `write_frames` fakes a healthy GL."""
    calls: list[str] = []

    def mjr_readPixels(rgb=None, depth=None, viewport=None, con=None):
        # A destroyed offscreen FBO makes the real call a silent no-op; a healthy
        # one fills the whole viewport.
        if write_frames and rgb is not None:
            rgb[...] = np.arange(rgb.size, dtype=np.int64).reshape(rgb.shape).astype(np.uint8)

    mujoco_module = types.SimpleNamespace(MjrRect=FakeMjrRect, mjr_readPixels=mjr_readPixels)
    binding_utils = types.ModuleType("robosuite.utils.binding_utils")
    binding_utils.mujoco = mujoco_module
    binding_utils.MjRenderContext = FakeRenderContext
    binding_utils.__file__ = "<fake>/robosuite/utils/binding_utils.py"
    return binding_utils, calls


@pytest.fixture
def fake_robosuite(monkeypatch, request):
    """Install a fake robosuite package; `write_frames` via indirect parametrisation."""
    write_frames = getattr(request, "param", True)
    binding_utils, calls = _build_fake_robosuite(write_frames)
    package = types.ModuleType("robosuite")
    utils = types.ModuleType("robosuite.utils")
    utils.binding_utils = binding_utils
    package.utils = utils
    for name, module in zip(MODULE_NAMES, (package, utils, binding_utils)):
        monkeypatch.setitem(sys.modules, name, module)
    # robosuite imports the GL backend class by module path inside
    # MjRenderContext.__init__, so the guard patches it there, not on binding_utils.
    egl = types.ModuleType("robosuite.renderers.context.egl_context")
    egl.EGLGLContext = FakeGlCtx
    for name, module in (("robosuite.renderers", types.ModuleType("robosuite.renderers")),
                         ("robosuite.renderers.context", types.ModuleType("robosuite.renderers.context")),
                         ("robosuite.renderers.context.egl_context", egl)):
        monkeypatch.setitem(sys.modules, name, module)
    guard.uninstall()
    yield binding_utils, calls
    guard.uninstall()


def _context(binding_utils, calls):
    return binding_utils.MjRenderContext(calls, binding_utils.mujoco)


def test_destructor_makes_context_current_before_freeing(fake_robosuite):
    binding_utils, calls = fake_robosuite
    guard.install()

    context = _context(binding_utils, calls)
    binding_utils.MjRenderContext.__del__(context)

    # Order is the whole fix: freeing before make_current destroys the LIVE
    # context's framebuffer instead of this stale context's.
    assert calls == ["gl_ctx.make_current", "con.free", "gl_ctx.free"]
    assert calls.index("gl_ctx.make_current") < calls.index("con.free")


def test_unpatched_destructor_frees_without_making_current(fake_robosuite):
    """The fake reproduces the upstream ordering, so the test above means something."""
    binding_utils, calls = fake_robosuite
    context = _context(binding_utils, calls)
    binding_utils.MjRenderContext.__del__(context)
    assert calls == ["con.free", "gl_ctx.free"]


def test_destructor_fix_can_be_disabled_for_the_regression_control(fake_robosuite):
    binding_utils, calls = fake_robosuite
    guard.install(fix_destructor=False)

    context = _context(binding_utils, calls)
    binding_utils.MjRenderContext.__del__(context)

    assert calls == ["con.free", "gl_ctx.free"]
    assert guard.state()["destructor_calls"] == 1  # detection still on
    assert guard.state()["destructor_events"][0]["made_current"] is False


@pytest.mark.parametrize("fake_robosuite", [False], indirect=True)
def test_untouched_buffer_raises(fake_robosuite):
    binding_utils, calls = fake_robosuite
    guard.install()
    context = _context(binding_utils, calls)

    with pytest.raises(guard.UnwrittenRenderBufferError, match="wrote nothing"):
        context.read_pixels(32, 24)

    snapshot = guard.state()
    assert snapshot["unwritten_reads"] == 1
    assert snapshot["first_unwritten_read_call"] == 1
    assert snapshot["unwritten_events"][0]["requested"] == [32, 24]


@pytest.mark.parametrize("fake_robosuite", [False], indirect=True)
def test_untouched_buffer_is_counted_when_raising_is_off(fake_robosuite):
    binding_utils, calls = fake_robosuite
    guard.install(fix_destructor=False, raise_on_unwritten=False)
    context = _context(binding_utils, calls)

    for _ in range(3):
        frame = context.read_pixels(16, 16)
        # A truly unwritten frame comes back holding the retry sentinel (the guard
        # re-reads once before giving up); never uninitialised heap either way.
        assert (frame == guard.SENTINEL_RETRY).all()

    assert guard.state()["unwritten_reads"] == 3
    assert guard.state()["first_unwritten_read_call"] == 1


def test_written_buffer_passes_through_unchanged(fake_robosuite):
    binding_utils, calls = fake_robosuite
    context = _context(binding_utils, calls)
    expected = context.read_pixels(16, 12)  # unpatched reference render

    guard.install()
    observed = context.read_pixels(16, 12)

    assert observed.shape == (12, 16, 3) and observed.dtype == np.uint8
    np.testing.assert_array_equal(observed, expected)
    snapshot = guard.state()
    assert snapshot["read_pixels_calls"] == 1 and snapshot["unwritten_reads"] == 0


def test_depth_request_still_returns_both_planes(fake_robosuite):
    binding_utils, calls = fake_robosuite
    guard.install()
    rgb, depth = _context(binding_utils, calls).read_pixels(8, 4, depth=True)
    assert rgb.shape == (4, 8, 3) and depth.shape == (4, 8)


def test_install_is_idempotent(fake_robosuite):
    binding_utils, calls = fake_robosuite
    first = guard.install()
    patched_read = binding_utils.MjRenderContext.read_pixels
    patched_del = binding_utils.MjRenderContext.__del__

    second = guard.install()

    assert binding_utils.MjRenderContext.read_pixels is patched_read
    assert binding_utils.MjRenderContext.__del__ is patched_del
    assert first["installed"] and second["installed"]
    assert second["install_calls"] == 2

    # Double-wrapping would show up as two destructor records for one free.
    context = _context(binding_utils, calls)
    binding_utils.MjRenderContext.__del__(context)
    assert calls == ["gl_ctx.make_current", "con.free", "gl_ctx.free"]
    assert guard.state()["destructor_calls"] == 1


def test_uninstall_restores_upstream_methods(fake_robosuite):
    binding_utils, calls = fake_robosuite
    original_read = binding_utils.MjRenderContext.read_pixels
    original_del = binding_utils.MjRenderContext.__del__

    guard.install()
    guard.uninstall()

    assert binding_utils.MjRenderContext.read_pixels is original_read
    assert binding_utils.MjRenderContext.__del__ is original_del
    assert guard.state()["installed"] is False


def test_install_is_safe_when_robosuite_is_missing(monkeypatch):
    for name in MODULE_NAMES:
        monkeypatch.setitem(sys.modules, name, None)  # makes the import raise
    guard.uninstall()

    snapshot = guard.install()

    assert snapshot["installed"] is False
    assert snapshot["robosuite_available"] is False
    assert "robosuite" in snapshot["import_error"]
    with pytest.raises(RuntimeError, match="not active"):
        guard.assert_active()
    guard.uninstall()


def test_assert_active_passes_only_for_a_fully_armed_guard(fake_robosuite):
    guard.install(fix_destructor=False)
    with pytest.raises(RuntimeError, match="not active"):
        guard.assert_active()

    guard.uninstall()
    guard.install()
    guard.assert_active()


def test_state_reports_upstream_source_mismatch(fake_robosuite):
    snapshot = guard.install()
    # The fakes are deliberately not byte-identical to robosuite 5ce6643.
    assert snapshot["upstream_sources_recognized"] is False
    assert snapshot["upstream_read_pixels_sha256"] != guard.UPSTREAM_READ_PIXELS_SHA256
    assert snapshot["binding_utils_file"].endswith("binding_utils.py")


def test_the_recognition_flag_tells_the_truth_about_the_installed_robosuite():
    """Whatever robosuite is importable, the guard must classify it correctly.

    This used to assert the pinned hashes outright, which made it fail under
    any environment holding a robosuite other than the vendored RoboCasa-365
    one -- LIBERO ships its own 1.4.0, so the test failed whenever it ran in a
    LIBERO venv. That is a false alarm on the project's most safety-critical
    file, and a test that cries wolf gets ignored precisely when it matters.

    The invariant that actually needs holding is not "the pinned install is the
    one present" but "the guard reports honestly about whichever install is
    present": recognised exactly when both hashes match, and never silently
    patching a version its pins do not describe.
    """
    binding_utils = pytest.importorskip("robosuite.utils.binding_utils")
    context = binding_utils.MjRenderContext
    read_pixels = guard._source_sha256(context.read_pixels)
    destructor = guard._source_sha256(context.__del__)
    pinned = (read_pixels == guard.UPSTREAM_READ_PIXELS_SHA256
              and destructor == guard.UPSTREAM_DEL_SHA256)

    guard.install()
    snapshot = guard.state()
    assert snapshot["upstream_read_pixels_sha256"] == read_pixels
    assert snapshot["upstream_del_sha256"] == destructor
    assert snapshot["upstream_sources_recognized"] is pinned


# --------------------------------------------------------------------------
# Regression tests for the two blocking defects found in adversarial review of
# the first implementation (2026-09-19).
# --------------------------------------------------------------------------


@pytest.mark.parametrize("fake_robosuite", [False], indirect=True)
def test_destructor_skips_free_when_make_current_fails(fake_robosuite):
    """Defect 2: a failing make_current must NOT fall through to con.free().

    Freeing with the wrong context current is the original bug; leaking the
    dying context's objects is the lesser evil. The recorded event must say
    what actually happened, not what was intended.
    """
    binding_utils, calls = fake_robosuite
    guard.install()
    context = _context(binding_utils, calls)

    def boom():
        calls.append("gl_ctx.make_current:FAILED")
        raise RuntimeError("EGL display is gone")

    context.gl_ctx.make_current = boom
    type(context).__del__(context)

    assert "con.free" not in calls, "freed GL objects into someone else's context"
    assert calls == ["gl_ctx.make_current:FAILED"]
    snapshot = guard.state()
    assert snapshot["destructor_make_current_failures"] == 1
    assert snapshot["destructor_frees_skipped"] == 1
    event = snapshot["destructor_events"][-1]
    assert event["made_current"] is False, "the record must not claim a make_current that failed"
    assert event["free_skipped"] is True


@pytest.mark.parametrize("fake_robosuite", [False], indirect=True)
def test_destructor_restores_the_live_context(fake_robosuite):
    """Defect 1: gl_ctx.free() unbinds EGL, so the live context must be put back."""
    binding_utils, calls = fake_robosuite
    guard.install()
    assert guard.state()["tracks_live_context"] is True

    live = _context(binding_utils, calls)
    live.gl_ctx.make_current()          # live context becomes current, as at construction
    stale = _context(binding_utils, calls)
    calls.clear()

    type(stale).__del__(stale)

    # stale is made current, freed, then the LIVE context is re-bound.
    assert calls == ["gl_ctx.make_current", "con.free", "gl_ctx.free", "gl_ctx.make_current"]
    snapshot = guard.state()
    assert snapshot["destructor_restores"] == 1
    assert snapshot["destructor_events"][-1]["restored_live"] is True


@pytest.mark.parametrize("fake_robosuite", [False], indirect=True)
def test_unwritten_read_is_retried_and_recovered(fake_robosuite):
    """Defect 7: one read may legitimately land with no context current.

    It must be retried (after re-binding) rather than killing the run, and a
    genuinely uniform-SENTINEL frame must not be misreported as unwritten.
    """
    binding_utils, calls = fake_robosuite
    guard.install()
    context = _context(binding_utils, calls)

    state = {"n": 0}
    original = binding_utils.mujoco.mjr_readPixels

    def flaky(rgb, depth, viewport, con):
        state["n"] += 1
        if state["n"] == 1:
            return  # first read writes nothing, as when no context is current
        rgb.fill(7)  # the retry succeeds

    binding_utils.mujoco.mjr_readPixels = flaky
    try:
        frame = context.read_pixels(8, 8)
    finally:
        binding_utils.mujoco.mjr_readPixels = original

    assert (frame == 7).all()
    snapshot = guard.state()
    assert snapshot["recovered_reads"] == 1
    assert snapshot["unwritten_reads"] == 0, "a recovered read must not count as unwritten"


@pytest.mark.parametrize("fake_robosuite", [False], indirect=True)
def test_uniform_sentinel_frame_is_not_a_false_alarm(fake_robosuite):
    """A frame that is genuinely uniform SENTINEL must pass, thanks to the second sentinel."""
    binding_utils, calls = fake_robosuite
    guard.install()
    context = _context(binding_utils, calls)

    original = binding_utils.mujoco.mjr_readPixels
    binding_utils.mujoco.mjr_readPixels = lambda rgb, depth, viewport, con: rgb.fill(guard.SENTINEL)
    try:
        frame = context.read_pixels(8, 8)  # must not raise
    finally:
        binding_utils.mujoco.mjr_readPixels = original

    assert (frame == guard.SENTINEL).all()
    assert guard.state()["unwritten_reads"] == 0
