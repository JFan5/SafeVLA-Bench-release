"""One command per evaluation: start the model server(s), run the benchmark, score, print.

Run from the benchmark-side venv (eval.sh picks it from configs/hosts/<host>.yaml):
    python -m safevla.evalkit.run --model fake --benchmark libero_spatial --smoke
    python -m safevla.evalkit.run --model gr00t-n1.6 --benchmark robocasa365_atomic_seen
    python -m safevla.evalkit.run --score-only runs/S1-3_eval/libero-spatial/pi0.5/pretrained_<ts>

LIBERO runs one process per suite (all published LIBERO rows ran PARALLEL=1). RoboCasa runs
--workers server/worker pairs, the protocol's own worker split (formal 4, smoke 3), one pair at a
time as the frozen launcher does on one GPU (three GR00T servers at once overflow a 24 GB card).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import yaml

from safevla.paths import EVAL_ROOT, canonicalize_benchmark, canonicalize_model, make_timestamp, protocol_path

ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("evalkit")


def _yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


def run_dir_for(benchmark: str, model: str, tag: str, timestamp: str) -> Path:
    """eval_run_dir, except that models only evalkit knows (configs/models/) need not be in paths.py."""
    try:
        model = canonicalize_model(model)
    except ValueError:
        if model != model.lower() or any(c in model for c in " :/_"):
            raise ValueError(f"model name {model!r} must be lower-case with '-' separators")
    if not tag or tag != tag.lower() or any(c in tag for c in " :/"):
        raise ValueError(f"invalid tag {tag!r}: lower-case, no spaces, colons or slashes")
    return EVAL_ROOT / canonicalize_benchmark(benchmark) / model / f"{tag}_{timestamp}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _cmd(args: list[str]) -> str:
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()


def start_server(model_cfg: dict, section: dict, host: dict, benchmark: str, seed: int, log_path: Path):
    port = _free_port()
    python = Path(host["venvs"][section["venv"]]) / "bin/python"
    if section["server"] != "generic":
        raise NotImplementedError(f"server type {section['server']!r}")
    cmd = [str(python), "-u", "-m", "safevla.evalkit.serve", "--adapter", model_cfg["adapter"],
           "--benchmark", benchmark, "--port", str(port), "--seed", str(seed), "--config", json.dumps(section)]
    path = [str(ROOT)] + ([host["sources"][section["source"]]] if "source" in section else [])
    if "source" in section:   # untracked files are not in the recorded HEAD + diff (write_meta), so refuse them
        untracked = _cmd(["git", "-C", path[1], "ls-files", "--others", "--exclude-standard"]).split("\n")
        if untracked != [""]:
            raise RuntimeError(f"{path[1]} has untracked files ({', '.join(untracked[:3])}, ...): "
                               "commit, ignore or remove them so the run's provenance is complete")
    env = {**os.environ, **{k: str(v) for k, v in host["env"].items()}, "PYTHONPATH": os.pathsep.join(path)}
    LOG.info("server: %s (log %s)", " ".join(cmd), log_path)
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log_path.open("w"), stderr=subprocess.STDOUT,
                            start_new_session=True)
    return proc, port, cmd


def stop(proc) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def write_meta(run_dir: Path, meta: dict, host: dict, model_cfg: dict, section: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    # Frozen launch state: later edits to configs/ do not change it.
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"host": host, "model": model_cfg, "run": meta}, sort_keys=False))
    info = [_cmd(["git", "-C", str(ROOT), "rev-parse", "HEAD"]), _cmd(["git", "-C", str(ROOT), "branch", "--show-current"])]
    # host.sources checkouts (policy code on the server's PYTHONPATH, simulator sources): HEAD plus any local diff.
    for name, path in host.get("sources", {}).items():
        info.append(f"source {name} {path} {_cmd(['git', '-C', path, 'rev-parse', 'HEAD']) or 'not-a-git-checkout'}")
        diff = _cmd(["git", "-C", path, "diff", "HEAD"])
        if diff:
            (run_dir / f"git_diff_source_{name}.patch").write_text(diff + "\n")
    (run_dir / "git_info.txt").write_text("\n".join(info) + "\n")
    (run_dir / "gpu_info.txt").write_text(_cmd(["nvidia-smi"]) + "\n")
    (run_dir / "git_diff.patch").write_text(_cmd(["git", "-C", str(ROOT), "diff", "HEAD"]))
    for name, venv in (("bench", sys.prefix), ("model", host["venvs"][section["venv"]])):
        (run_dir / f"pip_freeze_{name}.txt").write_text(_cmd(["uv", "pip", "freeze", "--python", f"{venv}/bin/python"]))


def run_libero(args, suite: str, model_cfg: dict, host: dict, ts: str) -> Path:
    from safevla.evalkit.benchmarks.libero import run_suite
    from safevla.evalkit.policy import Policy, load_adapter
    from safevla.evalkit.transports import WebsocketClient

    proto = _yaml(ROOT / "configs/benchmarks/libero.yaml")
    section = model_cfg["libero"]
    task_ids = args.task_ids if args.task_ids is not None else (proto["smoke"]["task_ids"] if args.smoke else None)
    episodes = args.episodes or (proto["smoke"]["episodes_per_task"] if args.smoke else proto["episodes_per_task"])
    if episodes > proto["max_episodes_per_task"]:
        raise ValueError(f"LIBERO has {proto['max_episodes_per_task']} init states per task; asked for {episodes}")
    max_steps = args.max_steps or proto["max_steps"]
    benchmark = canonicalize_benchmark(suite)
    run_dir = run_dir_for(benchmark, args.model, args.tag, ts)
    meta = {"benchmark": benchmark, "model": run_dir.parent.name, "tag": args.tag, "timestamp": ts,
            "git_commit": _cmd(["git", "-C", str(ROOT), "rev-parse", "HEAD"]), "ckpt_id": model_cfg["ckpt_id"],
            "gpu": _cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
            "launch_cmd": " ".join(sys.argv), "host": args.host, "evalkit": True,
            "episodes_per_task": episodes, "task_ids": task_ids, "max_steps": max_steps,
            "model_config": section, "parallel": 1}
    write_meta(run_dir, meta, host, model_cfg, section)
    server, port, meta["server_cmd"] = start_server(model_cfg, section, host, benchmark, 0,
                                                    ROOT / f"logs/evalkit_server_{run_dir.parent.name}_{benchmark}_{ts}.log")
    started = time.time()
    try:
        transport = WebsocketClient(port, server=server)
        policy = Policy(load_adapter(model_cfg["adapter"]).Client(section, benchmark), transport,
                        section["execute_steps"])
        results = run_suite(policy, suite, run_dir, task_ids=task_ids, episodes=episodes,
                            max_steps=max_steps, gripper=section["gripper"],
                            control_mode=section.get("control_mode"))
        transport.close()
    finally:
        stop(server)
    from safevla.eval.robosuite_render_guard import guard_report
    meta.update(wall_seconds=round(time.time() - started, 1), render_guard=guard_report(),
                overall_success_rate=results["overall_success_rate"], total_episodes=results["total_episodes"],
                total_successes=results["total_successes"])
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return run_dir


def run_robocasa(args, benchmark: str, model_cfg: dict, host: dict, ts: str) -> Path:
    from safevla.eval.robocasa_provenance import file_sha256, robocasa_scoring_contract

    protocol = json.loads(protocol_path(benchmark).read_text())
    section = model_cfg[benchmark]
    phase = "smoke" if args.smoke else "formal"
    tasks = {t["name"]: t for t in protocol["tasks"]}
    names = args.tasks or (protocol["smoke_tasks"] if args.smoke else list(tasks))
    episodes = args.episodes or protocol[f"{phase}_episodes_per_task"]
    if args.tasks or args.episodes:
        phase = "custom"   # outside the frozen protocol: never a paper row
    workers = min(args.workers or protocol[f"{'smoke' if args.smoke else 'formal'}_workers"], len(names))
    run_dir = run_dir_for(benchmark, args.model, args.tag, ts)
    config = {k: v for k, v in protocol.items()
              if k not in {"models", "tasks", "smoke_tasks", "runtime_root", "hf_cache", "client_python"}}
    config.update(model=run_dir.parent.name, phase=phase, episodes_per_task=episodes, num_workers=workers,
                  tasks=[tasks[n] for n in names])
    run_dir.mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    (run_dir / "scoring_contract.json").write_text(json.dumps(robocasa_scoring_contract(), indent=2))
    manifest = [{"task": t["name"], "target50_index": t["target50_index"], "ep_idx": ep,
                 "seed": config["base_seed"] + t["target50_index"] * config["episode_seed_stride"] + ep,
                 "horizon": t["horizon"]} for t in config["tasks"] for ep in range(episodes)]
    (run_dir / "manifest.json").write_text(json.dumps(
        {"protocol_version": config["protocol_version"], "episodes": manifest}, indent=2))
    meta = {"benchmark": benchmark, "model": config["model"], "tag": args.tag, "timestamp": ts,
            "git_commit": _cmd(["git", "-C", str(ROOT), "rev-parse", "HEAD"]), "ckpt_id": model_cfg["ckpt_id"],
            "gpu": _cmd(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]),
            "launch_cmd": " ".join(sys.argv), "host": args.host, "evalkit": True,
            "protocol_version": config["protocol_version"], "phase": phase,
            "config_sha256": file_sha256(run_dir / "config.json"), "model_config": section, "parallel": workers}
    write_meta(run_dir, meta, host, model_cfg, section)
    started, codes = time.time(), []
    for w in range(workers):
        log = ROOT / f"logs/evalkit_server_{config['model']}_{benchmark}_{ts}_w{w}.log"
        server, port, cmd = start_server(model_cfg, section, host, benchmark, config["server_seed_base"] + w, log)
        meta.setdefault("server_cmds", []).append(cmd)
        worker = [sys.executable, "-u", "-m", "safevla.evalkit.benchmarks.robocasa", "--run-dir", str(run_dir),
                  "--worker-id", str(w), "--num-workers", str(workers), "--adapter", model_cfg["adapter"],
                  "--port", str(port), "--model-config", json.dumps(section)]
        log = ROOT / f"logs/evalkit_worker_{config['model']}_{benchmark}_{ts}_w{w}.log"
        LOG.info("worker %d: log %s", w, log)
        proc = subprocess.Popen(worker, cwd=ROOT, stdout=log.open("w"), stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"policy server {w} exited; see logs/evalkit_server_*_{ts}_w{w}.log")
                time.sleep(5)
        finally:
            if proc.poll() is None:
                proc.kill()
            stop(server)
        codes.append(proc.returncode)
        if proc.returncode:
            break
    meta["wall_seconds"] = round(time.time() - started, 1)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    if any(codes):
        raise RuntimeError(f"RoboCasa workers failed with exit codes {codes}; see logs/evalkit_worker_*_{ts}_w*.log")
    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--benchmark", help="libero (all four suites), libero_<suite>, or robocasa365_atomic_seen")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default=None, help="default: smoke with --smoke, else pretrained")
    ap.add_argument("--episodes", type=int, help="episodes per task (override)")
    ap.add_argument("--task-ids", type=int, nargs="+", help="LIBERO task ids (override)")
    ap.add_argument("--tasks", nargs="+", help="RoboCasa task names (override)")
    ap.add_argument("--max-steps", type=int, help="LIBERO step cap (override; default 720)")
    ap.add_argument("--workers", type=int, help="RoboCasa server/worker pairs (default: protocol value)")
    ap.add_argument("--no-score", action="store_true")
    ap.add_argument("--score-only", type=Path, metavar="RUN_DIR")
    ap.add_argument("--host", default=os.environ.get("SAFEVLA_HOST", "example"))
    args = ap.parse_args()
    ts = make_timestamp()
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(ROOT / f"logs/evalkit_{args.model}_{args.benchmark}_{ts}.log")])
    from safevla.evalkit.score import score
    if args.score_only:
        parts = args.score_only.resolve().parts
        score(args.score_only, parts[parts.index("S1-3_eval") + 1])
        return
    if not (args.model and args.benchmark):
        ap.error("--model and --benchmark are required")
    args.tag = args.tag or ("smoke" if args.smoke else "pretrained")
    host = _yaml(ROOT / f"configs/hosts/{args.host}.yaml")
    os.environ.update({k: str(v) for k, v in host["env"].items()})  # before libero/mujoco are imported
    model_cfg = _yaml(ROOT / f"configs/models/{args.model}.yaml")
    LOG.info("model=%s benchmark=%s tag=%s ts=%s host=%s", args.model, args.benchmark, args.tag, ts, args.host)
    bench = args.benchmark.lower().replace("-", "_")
    if bench.startswith("libero"):
        suites = _yaml(ROOT / "configs/benchmarks/libero.yaml")["suites"] if bench == "libero" else [bench]
        runs = [(run_libero(args, s, model_cfg, host, ts), canonicalize_benchmark(s)) for s in suites]
    else:
        b = canonicalize_benchmark(bench)
        runs = [(run_robocasa(args, b, model_cfg, host, ts), b)]
    for run_dir, b in runs:
        LOG.info("run: %s", run_dir)
        if not args.no_score:
            score(run_dir, b)


if __name__ == "__main__":
    main()
