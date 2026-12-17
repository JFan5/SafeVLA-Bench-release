"""Old-entry arm of the P3 LIBERO equivalence check (evalkit vs. the original per-model entry points).

The legacy LIBERO entries ran model and simulator in one process, but no single venv holds both a model
and the pinned sim stack (robosuite 1.4.0 + mujoco 2.3.7). So the old arm is cut at the policy_fn
boundary, the one place where the old entry and evalkit differ:

    serve  (model venv)     the old entry's own PolicyFn, built by its own factory, called once per env step
    run    (libero-bench)   LiberoEvalRunner built and called as the old entry's run_single_suite did, with a
                            policy_fn that only forwards each step's observation and returns the PolicyFn's action

    python -m safevla.evalkit.legacy run --model pi0.5 --suite libero_spatial --task-ids 0 1 --episodes 5 --tag smoke-p3-legacy
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _make_policy_fn(model: str, suite: str):
    """Exactly the factory call of each model's old entry (main() / loader_for)."""
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    if model == "pi0.5":
        import run_pi05_eval
        return run_pi05_eval.make_openpi_policy("pi05_libero", run_pi05_eval.CONFIG_SPECS["pi05_libero"]["checkpoint_uri"],
                                                device="cuda:0")
    if model == "gr00t-n1.6":
        import run_groot_n16_libero_eval as m
        return m.Gr00tN16LiberoPolicy(m.DEFAULT_CKPT_ROOT / suite, "cuda:0", 8)
    if model == "smolvla":
        import run_hf_policy_eval
        return run_hf_policy_eval.make_lerobot_policy("smolvla_libero", device="cuda")
    if model == "openvla-oft-7b":
        import run_hf_policy_eval
        return run_hf_policy_eval.make_openvla_oft_policy("openvla_oft_libero", suite, device="cuda")
    raise ValueError(f"no legacy LIBERO entry for {model!r}")


def serve(args) -> None:
    from safevla.evalkit import tap
    from safevla.evalkit.transports import serve_websocket

    tap.install(args.adapter)
    policy_fn = _make_policy_fn(args.model, args.suite)
    # Stands in for the env in bind_env: the PolicyFn sets controller.use_delta on it (sent back and applied to
    # the real env) and later reads controller.ee_ori_mat from it (sent with every step).
    stub = types.SimpleNamespace(env=types.SimpleNamespace(robots=[]))

    def infer(r: dict) -> dict:
        if r["op"] == "reset":
            policy_fn.reset()
            return {}
        if r["op"] == "bind":
            stub.env.robots = [types.SimpleNamespace(controller=types.SimpleNamespace(use_delta=None, ee_ori_mat=None))
                               for _ in range(r["robots"])]
            policy_fn.bind_env(stub)
            return {"use_delta": [robot.controller.use_delta for robot in stub.env.robots]}
        if "ee_ori_mat" in r:
            stub.env.robots[0].controller.ee_ori_mat = r["ee_ori_mat"]
        policy_fn._last_env_obs = {k: np.array(v) for k, v in r["obs"].items()}  # writable, as in-process
        return {"action": np.asarray(policy_fn(None, r["instruction"]))}

    serve_websocket(infer, args.port, {"bind_env": hasattr(policy_fn, "bind_env"), "reset": hasattr(policy_fn, "reset"),
                                       "absolute_actions": bool(getattr(policy_fn, "absolute_actions", False))})


class _Forward:
    """policy_fn for LiberoEvalRunner that hands every call to the old PolicyFn in the server."""

    _last_env_obs = None

    def __init__(self, transport):
        self.transport, self.env = transport, None
        self.absolute_actions = transport.metadata["absolute_actions"]
        if transport.metadata["bind_env"]:      # the runner probes these with hasattr
            self.bind_env = self._bind_env
        if transport.metadata["reset"]:
            self.reset = lambda: self.transport.infer({"op": "reset"})

    def _bind_env(self, env) -> None:
        self.env = env
        reply = self.transport.infer({"op": "bind", "robots": len(env.env.robots)})
        for robot, use_delta in zip(env.env.robots, reply["use_delta"]):
            if use_delta is not None:
                robot.controller.use_delta = use_delta

    def __call__(self, image, instruction: str) -> np.ndarray:
        request = {"op": "act", "obs": dict(self._last_env_obs), "instruction": instruction}
        if self.env is not None:
            request["ee_ori_mat"] = np.asarray(self.env.env.robots[0].controller.ee_ori_mat)
        return self.transport.infer(request)["action"]


def run(args) -> Path:
    from safevla.eval.robosuite_render_guard import install_render_guard
    from safevla.evalkit.run import _free_port, _yaml, run_dir_for, stop
    from safevla.evalkit.transports import WebsocketClient
    from safevla.paths import canonicalize_benchmark, make_timestamp

    host = _yaml(ROOT / f"configs/hosts/{args.host}.yaml")
    model_cfg = _yaml(ROOT / f"configs/models/{args.model}.yaml")
    section = model_cfg["libero"]
    os.environ.update({k: str(v) for k, v in host["env"].items()})
    ts = args.timestamp or make_timestamp()
    run_dir = run_dir_for(canonicalize_benchmark(args.suite), args.model, args.tag, ts)
    run_dir.mkdir(parents=True)
    port = _free_port()
    path = [str(ROOT)] + ([host["sources"][section["source"]]] if "source" in section else [])
    cmd = [str(Path(host["venvs"][section["venv"]]) / "bin/python"), "-u", "-m", "safevla.evalkit.legacy", "serve",
           "--model", args.model, "--adapter", model_cfg["adapter"], "--suite", args.suite, "--port", str(port)]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(path)}
    (ROOT / "logs").mkdir(exist_ok=True)
    log = ROOT / f"logs/evalkit_legacy_server_{args.model}_{args.suite}_{ts}.log"
    print(f"[legacy] server: {' '.join(cmd)} (log {log})", flush=True)
    server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    started = time.time()
    try:
        install_render_guard(fix=True, detect=True, raise_on_dead=True)   # the old entries: before robosuite loads
        from safevla.eval.libero_runner import LiberoEvalRunner
        transport = WebsocketClient(port, server=server)
        runner = LiberoEvalRunner(benchmark_name=args.suite, task_ids=args.task_ids, camera_height=256,
                                  camera_width=256, camera_name="agentview_image", max_steps=args.max_steps)
        results = runner.evaluate(_Forward(transport), num_episodes=args.episodes, save_dir=str(run_dir),
                                  save_videos=False, save_trajectories=True, verbose=True)
        transport.close()
    finally:
        stop(server)
    (run_dir / "meta.json").write_text(json.dumps({
        "benchmark": canonicalize_benchmark(args.suite), "model": args.model, "tag": args.tag, "timestamp": ts,
        "legacy_entry": True, "server_cmd": cmd, "episodes_per_task": args.episodes, "task_ids": args.task_ids,
        "max_steps": args.max_steps, "wall_seconds": round(time.time() - started, 1),
        "overall_success_rate": results["overall_success_rate"]}, indent=2))
    print(f"[legacy] run: {run_dir}", flush=True)
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--model", required=True)
    s.add_argument("--adapter", required=True)
    s.add_argument("--suite", required=True)
    s.add_argument("--port", type=int, required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--suite", required=True)
    r.add_argument("--task-ids", type=int, nargs="+", required=True)
    r.add_argument("--episodes", type=int, required=True)
    r.add_argument("--max-steps", type=int, default=720)
    r.add_argument("--tag", required=True)
    r.add_argument("--timestamp")
    r.add_argument("--host", default=os.environ.get("SAFEVLA_HOST", "example"))
    args = ap.parse_args()
    serve(args) if args.cmd == "serve" else run(args)


if __name__ == "__main__":
    main()
