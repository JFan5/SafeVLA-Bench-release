#!/usr/bin/env python3
"""Fail-closed preflight for the GR00T-N1.6 + LIBERO venv.

Two modes:
  (default)   import / wiring checks only -- safe on the GPU-less CRC front end.
  --render    additionally builds a real LIBERO OffScreenRenderEnv, renders, and
              exercises the robosuite render guard. Requires a GPU + EGL.

Run it as the first step of every GPU job: a broken render path is silent
(see safevla/eval/robosuite_render_guard.py) and must be caught before an
evaluation burns hours producing numbers computed from uninitialised memory.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback

FAILURES: list[str] = []


def check(name: str, fn):
    try:
        detail = fn()
    except Exception:  # noqa: BLE001 - we want the whole traceback in the log
        FAILURES.append(name)
        print(f"[FAIL] {name}")
        traceback.print_exc()
    else:
        print(f"[ ok ] {name}" + (f"  {detail}" if detail else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true",
                    help="also build a LIBERO env and render (needs GPU+EGL)")
    ap.add_argument("--benchmark", default="libero_spatial")
    args = ap.parse_args()

    print(f"python      : {sys.version.split()[0]}  {sys.executable}")
    print(f"MUJOCO_GL   : {os.environ.get('MUJOCO_GL')}")
    print(f"PYOPENGL    : {os.environ.get('PYOPENGL_PLATFORM')}")
    print(f"CUDA_VIS    : {os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print(f"EGL_DEVICE  : {os.environ.get('MUJOCO_EGL_DEVICE_ID')}")
    print(f"LIBERO_CONFIG_PATH: {os.environ.get('LIBERO_CONFIG_PATH')}")

    def _numpy():
        import numpy
        assert numpy.__version__.startswith("1.26"), numpy.__version__
        return numpy.__version__

    def _torch():
        import torch
        return f"{torch.__version__} cuda_available={torch.cuda.is_available()}"

    def _transformers():
        import transformers
        return transformers.__version__

    def _robosuite():
        import robosuite
        assert robosuite.__version__ == "1.4.0", robosuite.__version__
        return robosuite.__version__

    def _mujoco():
        import mujoco
        return mujoco.__version__

    def _libero_config():
        # This is the import that calls input() when config.yaml is missing.
        # If the file is absent this hangs, so assert it exists FIRST.
        cfg_dir = os.environ.get("LIBERO_CONFIG_PATH") or os.path.expanduser("~/.libero")
        cfg = os.path.join(cfg_dir, "config.yaml")
        assert os.path.exists(cfg), f"LIBERO config.yaml missing at {cfg}"
        return cfg

    def _libero():
        from libero.libero.benchmark import get_benchmark  # noqa: F401
        from libero.libero.envs import OffScreenRenderEnv  # noqa: F401
        import libero.libero as _ll
        # `libero` itself is an implicit NAMESPACE package (LIBERO's outer
        # libero/ dir has no __init__.py and we add the repo root via .pth
        # rather than pip install -e, because the clone is shared with the
        # parallel pi0 strand). Namespace packages have __file__ == None, so
        # report the location of libero.libero, which is a real package.
        return os.path.dirname(_ll.__file__)

    def _gr00t():
        from gr00t.data.embodiment_tags import EmbodimentTag
        from gr00t.policy.gr00t_policy import Gr00tPolicy  # noqa: F401
        assert EmbodimentTag.LIBERO_PANDA.value == "libero_panda"
        return "Gr00tPolicy + EmbodimentTag.LIBERO_PANDA"

    def _flash_attn():
        import flash_attn
        return flash_attn.__version__

    def _safevla():
        from safevla.paths import canonicalize_model, eval_run_dir  # noqa: F401
        assert canonicalize_model("gr00t-n1.6") == "gr00t-n1.6"
        from safevla.eval.robosuite_render_guard import install_render_guard  # noqa: F401
        return "paths + render guard importable"

    def _guard_installs():
        from safevla.eval.robosuite_render_guard import install_render_guard
        info = install_render_guard()
        return str(info)

    def _bench_tasks():
        from libero.libero.benchmark import get_benchmark
        suite = get_benchmark(args.benchmark)()
        n = suite.n_tasks
        assert n == 10, f"{args.benchmark} has {n} tasks, expected 10"
        return f"{args.benchmark}: {n} tasks, first={suite.get_task(0).language!r}"

    check("numpy 1.26.x", _numpy)
    check("torch", _torch)
    check("transformers", _transformers)
    check("robosuite 1.4.0", _robosuite)
    check("mujoco", _mujoco)
    check("LIBERO config.yaml pre-seeded", _libero_config)
    check("import libero", _libero)
    check("import gr00t", _gr00t)
    check("import flash_attn", _flash_attn)
    check("import safevla", _safevla)
    check("render guard installs", _guard_installs)
    check("benchmark task list", _bench_tasks)

    if args.render:
        def _render():
            import numpy as np
            from libero.libero import get_libero_path
            from libero.libero.benchmark import get_benchmark
            from libero.libero.envs import OffScreenRenderEnv
            from safevla.eval.robosuite_render_guard import (
                install_render_guard, guard_report,
            )
            install_render_guard()
            suite = get_benchmark(args.benchmark)()
            task = suite.get_task(0)
            bddl = os.path.join(get_libero_path("bddl_files"),
                                task.problem_folder, task.bddl_file)
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256,
                                     camera_widths=256)
            env.seed(0)
            obs = env.reset()
            frames = []
            for _ in range(5):
                obs, _r, _d, _i = env.step(np.zeros(7))
                frames.append(obs["agentview_image"].copy())
            env.close()
            stats = guard_report()
            assert stats["dead_frames"] == 0, stats
            uniq = len({f.tobytes() for f in frames})
            assert uniq > 1, "all rendered frames identical -- render path suspect"
            return (f"{len(frames)} frames, {uniq} distinct, "
                    f"guard={stats}")

        check("offscreen render + guard", _render)

    print()
    if FAILURES:
        print(f"PREFLIGHT FAILED: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("PREFLIGHT OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
