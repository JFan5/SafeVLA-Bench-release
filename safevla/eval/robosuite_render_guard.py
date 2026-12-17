"""Fail-closed guard for the robosuite 1.5.2 stale-render-context bug.

FAILURE MODE
------------
`robosuite.utils.binding_utils.MjRenderContext.__del__` (robosuite 1.5.2,
commit 5ce6643) frees its GL objects without first making its own GL context
current::

    def __del__(self):
        self.con.free()                 # <- runs against whatever ctx is current
        try: self.gl_ctx.free()
        except Exception: pass

When CPython's garbage collector reclaims a *stale* render context (one left
over from a previous env or a hard reset) part-way through a live episode, that
`con.free()` deletes the offscreen framebuffer of the **live** context, because
the offscreen FBO id is 1 in every context. From that moment on
`mujoco.mjr_readPixels` silently writes nothing, and upstream `read_pixels`
allocates its destination with `np.empty`::

    rgb_img = np.empty((height, width, 3), dtype=np.uint8)   # UNINITIALISED
    mujoco.mjr_readPixels(rgb=rgb_img, ...)                  # silent no-op
    return rgb_img                                           # stale heap memory

so the policy is fed uninitialised heap memory -- in practice the previous frame
of a *different* camera, sometimes vertically flipped. No exception is raised
anywhere; success rate simply drops 20-30 pp with a clean log.

EVIDENCE
--------
An internal probe run (14 SGE jobs, per-step
hashes). Decisive rows: sentinel prefill without the safety logger saw 0/741
unwritten reads, with the logger 1611 unwritten reads starting at read #646;
`MjRenderContext.__del__` fires exactly after read #645 (job 1458924); and the
one-line destructor fix -- `make_current()` before `con.free()` -- took unwritten
reads to 0 and the episode succeeded in 244 steps (**job 1458925**, variant
"f2"). The safety logger is read-only w.r.t. the simulator; it only moves GC
timing, so it exposes the bug rather than causing it.

WHAT THIS MODULE DOES
---------------------
`install()` monkey-patches the pinned upstream classes from *our* side (the
project contract forbids editing `/path/to/robocasa365-models/`, and
the fix has to travel with our code):

1. `MjRenderContext.__del__` makes its own GL context current before freeing.
2. `MjRenderContext.read_pixels` prefills the destination buffer with a sentinel
   and raises `UnwrittenRenderBufferError` if the buffer comes back untouched,
   so an unwritten frame can never reach a policy silently.

`install()` is idempotent, is a no-op when robosuite is not importable, and
records what it did in `state()` so a runner can write the guard status into
`meta.json` and a verifier can assert the guard was active.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import textwrap
import threading

import numpy as np

LOG = logging.getLogger("safevla.render_guard")

#: Byte written into every destination pixel before `mjr_readPixels`. Any value
#: works; 123 is the one used by the GPU probe variants (jobs 1458916/1458917).
SENTINEL = 123

#: Second sentinel for the single retry in `read_pixels`. Must differ from
#: SENTINEL so that a frame which is *genuinely* uniform-SENTINEL is not
#: misreported as unwritten.
SENTINEL_RETRY = 213

#: sha256 of `textwrap.dedent(inspect.getsource(...))` for the two upstream
#: methods we replace, as pinned at robosuite 5ce6643. A mismatch means the
#: upstream body moved under us: the guard still installs (failing closed on
#: unwritten frames matters more) but says so in `state()` and in the log, so a
#: robosuite bump cannot silently leave us running a stale re-implementation.
UPSTREAM_READ_PIXELS_SHA256 = "8134a180223b0303fa97df49fcfa889c5849cc3aee0e436e4282b9109b9e64a4"
UPSTREAM_DEL_SHA256 = "3aa4f8cd85d8bd7c12c363d4e9c0035481d79382cb3a21e16f37bff6cd927762"

_MARKER = "_safevla_render_guard"
_MAX_EVENTS = 64
_LOCK = threading.RLock()


class UnwrittenRenderBufferError(RuntimeError):
    """`mjr_readPixels` returned without writing the destination buffer.

    Raised instead of handing uninitialised heap memory to a policy. See the
    module docstring: the usual cause is a stale `MjRenderContext` destructor
    having deleted the live context's offscreen framebuffer.
    """


def _fresh_state() -> dict:
    return {
        "installed": False,
        "robosuite_available": None,
        "already_patched_elsewhere": False,
        "import_error": None,
        "fix_destructor": True,
        "check_read_pixels": True,
        "raise_on_unwritten": True,
        "install_calls": 0,
        "read_pixels_calls": 0,
        "unwritten_reads": 0,
        "first_unwritten_read_call": None,
        "tracks_live_context": False,
        "destructor_calls": 0,
        "destructor_restores": 0,
        "destructor_make_current_failures": 0,
        "destructor_frees_skipped": 0,
        "recovered_reads": 0,
        "destructor_events": [],
        "unwritten_events": [],
        "binding_utils_file": None,
        "upstream_sources_recognized": None,
        "upstream_read_pixels_sha256": None,
        "upstream_del_sha256": None,
    }


_STATE = _fresh_state()
_ORIGINAL: dict = {"read_pixels": None, "__del__": None, "binding_utils": None,
                   "make_current": {}}

#: The GLContext most recently made current, tracked by wrapping
#: ``GLContext.make_current``. ``__del__`` needs it because freeing a context
#: leaves EGL bound to EGL_NO_CONTEXT (egl_context.py:146-152), and neither
#: ``read_pixels`` nor -- on robosuite 1.4.0 -- ``render()`` re-binds one.
_LIVE_GL = None


def _install_make_current_tracker(binding_utils) -> bool:
    """Wrap the GL backend's ``make_current`` so ``_LIVE_GL`` always names the live context.

    robosuite does NOT expose ``GLContext`` on ``binding_utils``: it is imported
    as a local name inside ``MjRenderContext.__init__`` (``binding_utils.py:70-75``),
    chosen from MUJOCO_GL. So we patch the backend classes themselves. All
    importable backends are patched, not just the one MUJOCO_GL currently
    selects, because the selection happens per-context at construction time.
    """
    global _LIVE_GL
    patched_any = False
    for module_name, class_name in (
            ("robosuite.renderers.context.egl_context", "EGLGLContext"),
            ("robosuite.renderers.context.osmesa_context", "OSMesaGLContext"),
            ("robosuite.renderers.context.glfw_context", "GLFWGLContext")):
        try:
            gl_cls = getattr(importlib.import_module(module_name), class_name)
        except Exception as error:  # noqa: BLE001 - a backend whose deps are absent
            LOG.debug("render guard: GL backend %s unavailable (%s)", class_name, error)
            continue
        if getattr(gl_cls.make_current, _MARKER, False):
            patched_any = True
            continue
        original = gl_cls.make_current

        def make_current(self, _original=original):
            global _LIVE_GL
            out = _original(self)
            _LIVE_GL = self
            return out

        setattr(make_current, _MARKER, True)
        _ORIGINAL.setdefault("make_current", {})[gl_cls] = original
        gl_cls.make_current = make_current
        patched_any = True
    if not patched_any:
        LOG.warning("render guard: no GL backend class could be patched; the destructor "
                    "cannot restore the live context after freeing a stale one")
    return patched_any



def _source_sha256(function) -> str | None:
    try:
        return hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def _record_unwritten(context, width, height) -> None:
    _STATE["unwritten_reads"] += 1
    if _STATE["first_unwritten_read_call"] is None:
        _STATE["first_unwritten_read_call"] = _STATE["read_pixels_calls"]
    if len(_STATE["unwritten_events"]) < _MAX_EVENTS:
        event = {"read_pixels_call": _STATE["read_pixels_calls"],
                 "requested": [int(width), int(height)]}
        for name in ("offFBO", "offWidth", "offHeight", "currentBuffer", "windowAvailable"):
            try:
                event[name] = int(getattr(context.con, name))
            except Exception:  # a fake/partial context must not mask the real error
                pass
        _STATE["unwritten_events"].append(event)
    message = (f"mjr_readPixels wrote nothing for a {width}x{height} frame "
               f"(read_pixels call #{_STATE['read_pixels_calls']}, "
               f"{_STATE['unwritten_reads']} unwritten so far). The live GL context lost "
               "its offscreen framebuffer.")
    if _STATE["raise_on_unwritten"]:
        raise UnwrittenRenderBufferError(message)
    LOG.error("%s (raise_on_unwritten=False: counting only)", message)


def _make_read_pixels(binding_utils):
    """Re-implementation of robosuite 1.5.2 `MjRenderContext.read_pixels` + sentinel.

    The body mirrors upstream exactly apart from the two guard lines; `mujoco` is
    resolved through the `binding_utils` module object so the patch follows
    whatever mujoco upstream itself is using.

    Cost of the guard, measured with this repo's numpy on the controller env
    (`/path/to/robocasa365-models/controller-env/bin/python`), per call:

        buffer          fill()    max()/min() check (written frame)    total
        128x128x3       0.70 us   2.28 us                              ~3.0 us
        256x256x3       1.99 us   4.61 us                              ~6.6 us

    Against the measured RoboCasa-365 step cost of 71.8 ms/step (3411 episodes,
    1,686,983 steps, aggregated over runs/eval/robocasa365-atomic-seen/*) and
    three camera reads per step, that is 0.012% (128x128) to 0.028% (256x256) of
    a step. It is NOT material, so the check stays full-coverage rather than
    sampling: a sparse variant (a strided 1/1021 view, ~2.0-2.2 us total) was
    measured and rejected -- it saves ~4 us per frame and would only detect a
    partial write probabilistically.

    Two details that do matter:
      * the check is `max()==SENTINEL and min()==SENTINEL`, not `(buf==SENTINEL).all()`,
        because the latter allocates a full-size bool temporary per frame. GC
        timing is the trigger for the very bug being guarded, so the guard must
        not add per-frame garbage of its own; it also short-circuits after one
        pass on a written frame (4.6 us vs 13.3 us at 256x256).
      * a frame that is genuinely uniform SENTINEL in every channel would be
        reported as unwritten. That is a loud false alarm, never a silent wrong
        observation, which is the trade this guard exists to make.
    """

    def read_pixels(self, width, height, depth=False, segmentation=False):
        mujoco = binding_utils.mujoco
        viewport = mujoco.MjrRect(0, 0, width, height)
        rgb_img = np.empty((height, width, 3), dtype=np.uint8)
        rgb_img.fill(SENTINEL)
        depth_img = np.empty((height, width), dtype=np.float32) if depth else None

        mujoco.mjr_readPixels(rgb=rgb_img, depth=depth_img, viewport=viewport, con=self.con)

        _STATE["read_pixels_calls"] += 1
        if (_STATE["check_read_pixels"] and rgb_img.size
                and rgb_img.max() == SENTINEL and rgb_img.min() == SENTINEL):
            # Re-read once with a DIFFERENT sentinel before declaring failure. This
            # (a) distinguishes a genuinely uniform-SENTINEL frame -- it is rewritten
            # as SENTINEL, which no longer matches -- from a truly unwritten one, and
            # (b) recovers the one read that can legitimately land with no current
            # context, right after a destructor. Only a second failure is fatal.
            rgb_img.fill(SENTINEL_RETRY)
            try:
                self.gl_ctx.make_current()
            except Exception as error:  # noqa: BLE001
                LOG.warning("render guard: make_current() before retry failed: %s", error)
            mujoco.mjr_readPixels(rgb=rgb_img, depth=depth_img, viewport=viewport, con=self.con)
            if rgb_img.max() == SENTINEL_RETRY and rgb_img.min() == SENTINEL_RETRY:
                _record_unwritten(self, width, height)
            else:
                _STATE["recovered_reads"] += 1
                LOG.warning("render guard: read_pixels call #%d came back unwritten and "
                            "succeeded on retry (%d recovered so far)",
                            _STATE["read_pixels_calls"], _STATE["recovered_reads"])

        ret_img = rgb_img
        if segmentation:
            uint32_rgb_img = rgb_img.astype(np.int32)
            seg_img = uint32_rgb_img[:, :, 0] + uint32_rgb_img[:, :, 1] * (2**8) + uint32_rgb_img[:, :, 2] * (2**16)
            seg_img[seg_img >= (self.scn.ngeom + 1)] = 0
            seg_ids = np.full((self.scn.ngeom + 1, 2), fill_value=-1, dtype=np.int32)

            for i in range(self.scn.ngeom):
                geom = self.scn.geoms[i]
                if geom.segid != -1:
                    seg_ids[geom.segid + 1, 0] = geom.objtype
                    seg_ids[geom.segid + 1, 1] = geom.objid
            ret_img = seg_ids[seg_img]

        if depth:
            return (ret_img, depth_img)
        return ret_img

    setattr(read_pixels, _MARKER, True)
    return read_pixels


def _make_del(original_del):
    """`__del__` that frees a context's GL objects against that same context.

    Upstream calls ``self.con.free()`` with whatever context happens to be
    current, so a stale context collected mid-episode deletes the LIVE
    context's framebuffer (offFBO is 1 in every context). GPU-verified as
    variant "f2", SGE job 1458925.

    Two things the naive fix gets wrong, both found in adversarial review:

    * ``gl_ctx.free()`` unbinds the context it destroys
      (``egl_context.py:146-152`` -> ``eglMakeCurrent(..., EGL_NO_CONTEXT)``),
      so after the fixed destructor NO context is current. ``read_pixels``
      never binds one, and on robosuite 1.4.0 neither does ``render()``. We
      therefore restore whichever context was live before (``_LIVE_GL``).
    * if ``make_current()`` on the dying context fails we must NOT fall through
      to ``con.free()`` -- that is exactly the original bug. We leak the dying
      context's GL objects instead (bounded: one per hard reset, in a context
      that is going away) and record it.
    """

    def __del__(self):
        global _LIVE_GL
        dying = getattr(self, "gl_ctx", None)
        prev = _LIVE_GL
        made_current = False
        skipped_free = False
        if _STATE["fix_destructor"] and dying is not None:
            try:
                dying.make_current()
                made_current = True
            except Exception as error:  # noqa: BLE001 - a destructor must not raise
                _STATE["destructor_make_current_failures"] += 1
                LOG.warning("render guard: make_current() on the dying GL context failed "
                            "(%s); skipping con.free() rather than freeing into the live "
                            "context", error)
        try:
            if _STATE["fix_destructor"] and dying is not None and not made_current:
                # Deliberate leak in preference to corrupting the live context.
                skipped_free = True
                _STATE["destructor_frees_skipped"] += 1
            else:
                original_del(self)
        finally:
            # free()/gl_ctx.free() leaves EGL on EGL_NO_CONTEXT; put the live one back.
            if made_current and prev is not None and prev is not dying:
                try:
                    prev.make_current()
                    _STATE["destructor_restores"] += 1
                except Exception as error:  # noqa: BLE001
                    LOG.warning("render guard: could not restore the live GL context: %s", error)
            try:
                _STATE["destructor_calls"] += 1
                if len(_STATE["destructor_events"]) < _MAX_EVENTS:
                    _STATE["destructor_events"].append(
                        {"at_read_pixels_call": _STATE["read_pixels_calls"],
                         "context_id": id(self),
                         "made_current": made_current,       # the ACTUAL outcome
                         "free_skipped": skipped_free,
                         "restored_live": bool(made_current and prev is not None
                                               and prev is not dying)})
            except Exception:  # never let bookkeeping break a destructor
                pass

    setattr(__del__, _MARKER, True)
    return __del__


def install(*, fix_destructor: bool = True, check_read_pixels: bool = True,
            raise_on_unwritten: bool = True) -> dict:
    """Patch robosuite's render context in this process. Idempotent.

    Call once per process before any RoboCasa/robosuite env is created.

    fix_destructor
        Apply the actual fix (`gl_ctx.make_current()` before `con.free()`).
        Set False only to reproduce the bug on purpose in a regression job.
    check_read_pixels
        Prefill each destination buffer with `SENTINEL` and detect frames that
        `mjr_readPixels` never wrote.
    raise_on_unwritten
        Raise `UnwrittenRenderBufferError` on such a frame (default). Set False
        to count them in `state()` instead -- the control arm of the regression.

    Returns `state()`. Safe to call when robosuite is absent (records
    `robosuite_available: False` and patches nothing) or already patched.
    """
    with _LOCK:
        _STATE.update(fix_destructor=bool(fix_destructor),
                      check_read_pixels=bool(check_read_pixels),
                      raise_on_unwritten=bool(raise_on_unwritten))
        _STATE["install_calls"] += 1
        if _STATE["installed"]:
            return state()

        try:
            binding_utils = importlib.import_module("robosuite.utils.binding_utils")
            render_context = binding_utils.MjRenderContext
        except Exception as error:  # ImportError, or the EGL/device assert at import
            _STATE["robosuite_available"] = False
            _STATE["import_error"] = f"{type(error).__name__}: {error}"
            LOG.warning("robosuite render guard not installed: %s", _STATE["import_error"])
            return state()

        _STATE["robosuite_available"] = True
        _STATE["binding_utils_file"] = getattr(binding_utils, "__file__", None)
        _STATE["upstream_read_pixels_sha256"] = _source_sha256(render_context.read_pixels)
        _STATE["upstream_del_sha256"] = _source_sha256(render_context.__del__)
        _STATE["upstream_sources_recognized"] = (
            _STATE["upstream_read_pixels_sha256"] == UPSTREAM_READ_PIXELS_SHA256
            and _STATE["upstream_del_sha256"] == UPSTREAM_DEL_SHA256)

        if getattr(render_context.read_pixels, _MARKER, False) or getattr(render_context.__del__, _MARKER, False):
            # A previous install() in this process (e.g. after a module reload).
            _STATE["already_patched_elsewhere"] = True
            _STATE["installed"] = True
            return state()

        if not _STATE["upstream_sources_recognized"]:
            LOG.warning(
                "robosuite render guard: upstream MjRenderContext source differs from the pinned "
                "5ce6643 bodies (read_pixels=%s, __del__=%s); installing anyway, re-verify the "
                "re-implementation against the new robosuite.",
                _STATE["upstream_read_pixels_sha256"], _STATE["upstream_del_sha256"])

        _ORIGINAL["binding_utils"] = binding_utils
        _STATE["tracks_live_context"] = _install_make_current_tracker(binding_utils)
        _ORIGINAL["read_pixels"] = render_context.read_pixels
        _ORIGINAL["__del__"] = render_context.__del__
        render_context.read_pixels = _make_read_pixels(binding_utils)
        render_context.__del__ = _make_del(_ORIGINAL["__del__"])
        _STATE["installed"] = True
        LOG.info("robosuite render guard installed on %s (fix_destructor=%s, check_read_pixels=%s, "
                 "raise_on_unwritten=%s, upstream_recognized=%s)",
                 _STATE["binding_utils_file"], _STATE["fix_destructor"], _STATE["check_read_pixels"],
                 _STATE["raise_on_unwritten"], _STATE["upstream_sources_recognized"])
        return state()


def uninstall() -> dict:
    """Restore the upstream methods and reset counters. Mainly for tests."""
    global _STATE
    with _LOCK:
        binding_utils = _ORIGINAL.get("binding_utils")
        if binding_utils is not None and _ORIGINAL["read_pixels"] is not None:
            binding_utils.MjRenderContext.read_pixels = _ORIGINAL["read_pixels"]
            binding_utils.MjRenderContext.__del__ = _ORIGINAL["__del__"]
        _ORIGINAL["read_pixels"] = None
        _ORIGINAL["__del__"] = None
        _ORIGINAL["binding_utils"] = None
        for gl_cls, original_make_current in (_ORIGINAL.get("make_current") or {}).items():
            gl_cls.make_current = original_make_current
        _ORIGINAL["make_current"] = {}
        _STATE = _fresh_state()
        return dict(_STATE)



def state() -> dict:
    """JSON-serialisable snapshot of what the guard did; safe to put in meta.json."""
    with _LOCK:
        snapshot = dict(_STATE)
        snapshot["destructor_events"] = list(_STATE["destructor_events"])
        snapshot["unwritten_events"] = [dict(event) for event in _STATE["unwritten_events"]]
        return snapshot


def assert_active() -> None:
    """Fail closed when a run believes the guard is on and it is not."""
    if not (_STATE["installed"] and _STATE["fix_destructor"] and _STATE["check_read_pixels"]):
        raise RuntimeError(f"robosuite render guard is not active: {state()}")


# --- compatibility layer for the LIBERO entry points -------------------------
#
# The LIBERO strand grew its own guard with these names while this module was
# landing from the RoboCasa side. Keeping two implementations of a fix this
# subtle is how they drift, so the names stay and the implementation does not:
# they are thin wrappers over install() / state() above.


def install_render_guard(*, fix: bool = True, detect: bool = True,
                         raise_on_dead: bool = True) -> dict:
    """install() under the LIBERO strand's argument names."""
    return install(fix_destructor=fix, check_read_pixels=detect,
                   raise_on_unwritten=raise_on_dead)


def guard_report() -> dict:
    """state(), plus the LIBERO strand's key names for the counters it logs.

    Both spellings are kept: a run's meta.json stays readable next to the
    RoboCasa runs, and next to the LIBERO runs recorded before this merge.
    """
    snapshot = state()
    snapshot.update(
        fix_installed=snapshot["fix_destructor"],
        detect_installed=snapshot["check_read_pixels"],
        tracking_installed=snapshot["tracks_live_context"],
        raise_on_dead=snapshot["raise_on_unwritten"],
        frames_checked=snapshot["read_pixels_calls"],
        dead_frames=snapshot["unwritten_reads"],
        guarded_frees=snapshot["destructor_calls"],
        stale_frees=snapshot["destructor_make_current_failures"],
        restores=snapshot["destructor_restores"],
    )
    return snapshot


def guard_fired() -> bool:
    """True when the guard saw a frame the simulator never wrote."""
    return state()["unwritten_reads"] > 0
