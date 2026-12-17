"""Run directory scaffolding — the Python half of the reproducibility contract.

This module builds `runs/{run_id}/` in process, for notebooks, unit tests and
programmatic launches (where spawning a shell is awkward).

Each run dir carries everything needed to reproduce:
    config.yaml          frozen config snapshot
    git_info.txt         commit, branch, dirty flag
    git_diff.patch       uncommitted changes at launch
    pip_freeze.txt       exact dep versions
    gpu_info.txt         nvidia-smi snapshot
    checkpoints/         model checkpoints
    evals/               per-checkpoint eval results
    train_log.jsonl      per-step metrics
    meta.json            run_id, timestamps, config path, launch cmdline
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _run(cmd: list[str], cwd: Path | None = None) -> str:
    """Capture stdout of a shell command; empty string on failure."""
    try:
        out = subprocess.run(
            cmd, cwd=cwd or REPO_ROOT,
            capture_output=True, text=True, timeout=30, check=False,
        )
        return out.stdout.strip()
    except Exception:
        return ""


def _git_info() -> dict[str, str]:
    return {
        "commit":  _run(["git", "rev-parse", "HEAD"]),
        "branch":  _run(["git", "branch", "--show-current"]),
        "status":  _run(["git", "status", "--porcelain"]),
    }


def _gpu_info() -> str:
    return _run(["nvidia-smi",
                 "--query-gpu=name,driver_version,memory.total,memory.free",
                 "--format=csv"])


def _pip_freeze() -> str:
    # Prefer uv pip freeze if available (respects the project venv).
    for cmd in (["uv", "pip", "freeze"], [sys.executable, "-m", "pip", "freeze"]):
        out = _run(cmd)
        if out:
            return out
    return ""


@dataclass
class RunMeta:
    run_id: str
    run_dir: str
    config_path: str
    launched_at: str
    launched_by: str
    argv: list[str] = field(default_factory=list)
    git: dict[str, str] = field(default_factory=dict)


def make_run_id(prefix: str | None = None) -> str:
    """Timestamp-based run id; optional prefix slugifies light."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    if prefix:
        slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in prefix)
        return f"{slug}_{ts}"
    return ts


def create_run(
    config_path: str | Path,
    run_id: str | None = None,
    root_dir: str | Path = "runs",
    extra_meta: dict[str, Any] | None = None,
    wandb_project: str | None = None,
    wandb_config: dict | None = None,
    wandb_tags: list[str] | None = None,
) -> Path:
    """Create a fresh run directory and freeze launch state into it.

    If wandb_project is set AND wandb is installed + logged-in, also opens
    a wandb run that `log_train_step()` will mirror metrics to. Failure to
    init wandb logs a warning and silently proceeds with local JSONL only.

    Returns: absolute Path to the created run dir.
    Raises:  FileExistsError if the dir exists and is non-empty.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")

    root = Path(root_dir)
    if not root.is_absolute():
        root = REPO_ROOT / root
    run_id = run_id or make_run_id()
    run_dir = root / run_id
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"run dir {run_dir} already exists and is non-empty")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(exist_ok=True)
    (run_dir / "evals").mkdir(exist_ok=True)

    # Frozen config
    shutil.copy(config_path, run_dir / "config.yaml")

    # Git state
    info = _git_info()
    (run_dir / "git_info.txt").write_text(
        f"commit: {info['commit']}\nbranch: {info['branch']}\n"
        f"dirty: {'yes' if info['status'] else 'no'}\n"
    )
    diff = _run(["git", "diff", "HEAD"])
    (run_dir / "git_diff.patch").write_text(diff)

    # Env + hardware
    (run_dir / "pip_freeze.txt").write_text(_pip_freeze())
    (run_dir / "gpu_info.txt").write_text(_gpu_info())

    # Metadata JSON
    meta = RunMeta(
        run_id=run_id,
        run_dir=str(run_dir),
        config_path=str(config_path.resolve()),
        launched_at=datetime.now().astimezone().isoformat(timespec="seconds"),
        launched_by=os.environ.get("USER", "unknown"),
        argv=list(sys.argv),
        git=info,
    )
    meta_dict = asdict(meta)
    if extra_meta:
        meta_dict.update(extra_meta)
    (run_dir / "meta.json").write_text(json.dumps(meta_dict, indent=2))

    # Empty training log ready for append-writes
    (run_dir / "train_log.jsonl").touch()

    # Optional wandb mirror
    if wandb_project:
        _init_wandb(
            project=wandb_project,
            run_id=run_id,
            run_dir=run_dir,
            config=wandb_config or {},
            tags=wandb_tags,
        )

    return run_dir


def _init_wandb(project: str, run_id: str, run_dir: Path,
                config: dict, tags: list[str] | None) -> None:
    """Best-effort wandb.init; failures fall through to JSONL-only logging."""
    try:
        import wandb
    except ImportError:
        print("[runs] wandb not installed; skipping cloud logging")
        return
    try:
        wandb.init(
            project=project,
            name=run_id,
            id=run_id,
            dir=str(run_dir),
            config=config,
            tags=tags,
            resume="allow",
        )
        print(f"[runs] wandb run: {wandb.run.url if wandb.run else '?'}")
    except Exception as e:
        print(f"[runs] wandb.init failed ({type(e).__name__}: {e}); "
              "falling back to local JSONL only")


def finish_wandb() -> None:
    """Close the active wandb run if any (safe to call unconditionally)."""
    try:
        import wandb
        if wandb.run is not None:
            wandb.finish()
    except ImportError:
        pass


def log_train_step(run_dir: str | Path, **metrics) -> None:
    """Append one JSON line to `train_log.jsonl`, and mirror to wandb if active."""
    run_dir = Path(run_dir)
    line = {"t": time.time(), **metrics}
    with (run_dir / "train_log.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")

    # Mirror to wandb when a run is active. `step` in metrics is the x-axis;
    # 'kind' distinguishes train vs. eval so WandB panels can split them.
    try:
        import wandb
        if wandb.run is not None:
            step = metrics.get("step")
            kind = metrics.get("kind", "train")
            # Prefix keys by kind so train/eval metrics don't collide.
            logged = {f"{kind}/{k}": v for k, v in metrics.items()
                      if k not in ("step", "kind") and isinstance(v, (int, float))}
            if step is not None:
                wandb.log(logged, step=int(step))
            else:
                wandb.log(logged)
    except ImportError:
        pass
    except Exception as e:        # pragma: no cover — never let logging break training
        print(f"[runs] wandb.log warning: {e}")


def iter_train_log(run_dir: str | Path):
    """Yield dicts from `train_log.jsonl` line-by-line."""
    run_dir = Path(run_dir)
    log_path = run_dir / "train_log.jsonl"
    if not log_path.exists():
        return
    with log_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)
