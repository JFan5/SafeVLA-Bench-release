"""Single source of truth for `runs/` layout.

All scripts that write to or read from `runs/` MUST go through these helpers
instead of hand-building strings. The layout is the runs/ convention described in the repository docs.

Layout (subtree names carry the pipeline stage):
    runs/S1-3_eval/{benchmark}/{model}/{tag}_{timestamp}/   # S1 smoke gate, S2 raw/, S3 derived/
    runs/T_train/{exp_name}/                                 # T: SafeVLA training runs
    runs/X_exploration/{topic}_{date}/                       # one-off analyses / evidence
    runs/S4_aggregate/                                       # S4: aggregated*.{csv,json}, MANIFEST.md
    runs/S5_analysis/{topic}/                                # S5: one dir per analysis script (data + figure/table)

Inside an eval run (since 2026-09-19):
    {tag}_{timestamp}/
    ├── run_meta.json, results.json, config*, manifest.json, ...   # run-level metadata
    ├── raw/            # S2 output: trajectories/, videos/, RoboCasa per-task dirs
    └── derived/        # S3 output: stl_robustness*.json, safety_analysis.json

The accessors below (trajectories_dir, stl_robustness_path, ...) return the
raw/ / derived/ location and fall back to the pre-2026-09-19 flat layout for
run dirs that were never migrated (older runs, remote checkouts), so
readers work on both. Writers always get the new location.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Final

REPO_ROOT: Final = Path(__file__).resolve().parents[1]
RUNS_DIR: Final = REPO_ROOT / "runs"

# The reviewed RoboCasa-365 protocol per benchmark. The launcher refuses any
# --protocol that is not one of these files byte for byte, and the verifier
# checks a finished run against the one its benchmark names. Keeping the map
# here rather than hard-coding pretrain_v1.json at each call site is what lets
# a second split exist without loosening that guard: a protocol is still either
# reviewed or rejected, there is just more than one reviewed protocol now.
REVIEWED_PROTOCOLS: Final[dict[str, Path]] = {
    "robocasa365-atomic-seen": REPO_ROOT / "configs/robocasa365/pretrain_v1.json",
    "robocasa365-composite-seen": REPO_ROOT / "configs/robocasa365/composite_seen_v1.json",
}


def protocol_path(benchmark: str) -> Path:
    """The reviewed protocol file for a RoboCasa-365 benchmark."""
    try:
        return REVIEWED_PROTOCOLS[benchmark]
    except KeyError:
        raise ValueError(
            f"no reviewed protocol for benchmark {benchmark!r}; "
            f"known: {sorted(REVIEWED_PROTOCOLS)}") from None
EVAL_ROOT: Final = RUNS_DIR / "S1-3_eval"
TRAIN_ROOT: Final = RUNS_DIR / "T_train"
EXPLORATION_ROOT: Final = RUNS_DIR / "X_exploration"
AGGREGATE_ROOT: Final = RUNS_DIR / "S4_aggregate"
ANALYSIS_ROOT: Final = RUNS_DIR / "S5_analysis"

_TS_FMT: Final = "%Y%m%d_%H%M%S"

# Maps any historical / inconsistent model name to the canonical form.
# Add new entries here when introducing a new model — never hand-rename
# directories without going through canonicalize_model().
_MODEL_ALIAS: Final[dict[str, str]] = {
    "openvla": "openvla-7b",
    "openvla-7b": "openvla-7b",
    "safevla-grpo-openvla-7b": "safevla-grpo-openvla-7b",
    "openvla-oft": "openvla-oft-7b",
    "openvla-oft-7b": "openvla-oft-7b",
    "ript-vla": "ript-vla-7b",
    "ript-vla-7b": "ript-vla-7b",
    "rlinf-grpo": "rlinf-grpo-7b",
    "rlinf-grpo-7b": "rlinf-grpo-7b",
    "pi-rl": "pi-rl-libero-130",
    "pi-rl-libero-130": "pi-rl-libero-130",
    "groot-n1.5": "gr00t-n1.5",
    "groot-n15": "gr00t-n1.5",
    "gr00t-n1.5": "gr00t-n1.5",
    "groot-n1.6": "gr00t-n1.6",
    "gr00t-n1.6": "gr00t-n1.6",
    "worlddreamer": "worlddreamer",
    "gigaworld-policy-0.1": "gigaworld-policy-0.1",
    "xiaomi-robotics-1": "xiaomi-robotics-1",
    "prts": "prts",
    "gigaworld": "gigaworld-policy-0.1",
    "gwp01": "gigaworld-policy-0.1",   # the checkpoint id's short form

    "groot-n1.7": "gr00t-n1.7",
    "groot-n17": "gr00t-n1.7",
    "gr00t-n1.7": "gr00t-n1.7",
    "cosmos-policy-libero": "cosmos-policy-2b",
    "cosmos-policy-2b": "cosmos-policy-2b",
    "cosmos-policy": "cosmos-policy-2b",
    "pi0.5": "pi0.5",
    "pi05": "pi0.5",
    "pi0.5-rft-a": "pi0.5-rft-a",   # base pi0.5 under the RFT matched-test protocol
    "pi0.5-rft-b": "pi0.5-rft-b",
    "pi0.5-rft-c": "pi0.5-rft-c",
    "pi0.5-rft-d": "pi0.5-rft-d",
    "pi0.5-recap": "pi0.5-recap",   # advantage-conditioned RFT (RECAP-lite) on pi0.5
    "pi0.5-rft-f": "pi0.5-rft-f",   # focused safe SFT on the violating tasks
    "pi0.5-dpo": "pi0.5-dpo",       # flow-DPO on same-reset safe/unsafe pairs
    "pi0": "pi0",
    "pi0-rft-a": "pi0-rft-a",       # base pi0 under the RFT matched-test protocol
    "pi0-dpo": "pi0-dpo",           # flow-DPO on same-reset safe/unsafe pairs, pi0 base
    "pi0-rft-b": "pi0-rft-b",       # self-imitation of randomly chosen successes (pi05_dpo.py --select-random)
    "pi0-rft-c": "pi0-rft-c",       # self-imitation of the lowest-VSI successes (pi05_dpo.py --select-per-reset)
    "smolvla-rft-a": "smolvla-rft-a",   # base SmolVLA under the RFT matched-test protocol
    "smolvla-dpo": "smolvla-dpo",       # flow-DPO on VSI-ranked pairs, SmolVLA base
    "x-vla-rft-a": "x-vla-rft-a",       # base X-VLA under the RFT matched-test protocol
    "x-vla-dpo": "x-vla-dpo",           # flow-DPO on VSI-ranked pairs, X-VLA base
    "x-vla-rft-b": "x-vla-rft-b",       # self-imitation of randomly chosen successes
    "x-vla-rft-c": "x-vla-rft-c",       # self-imitation of the lowest-VSI successes
    "pi0-fast": "pi0-fast",
    "pi0fast": "pi0-fast",
    "pi0-fast-libero": "pi0-fast",
    "smolvla": "smolvla",
    "smolvla-libero": "smolvla",
    "x-vla": "x-vla",
    "xvla": "x-vla",
    "xvla-libero": "x-vla",
    "molmoact2": "molmoact2",
    "molmoact2-libero": "molmoact2",
    "vlanext": "vlanext",
    "vlanext-libero": "vlanext",
    "vla-adapter": "vla-adapter",
    "vla-adapter-pro": "vla-adapter",
    "simvla": "simvla",
    "simvla-libero": "simvla",
    "univla": "univla",
    "univla-7b": "univla",
    "internvla-m1": "internvla-m1",
    "internvla": "internvla-m1",
    "memoryvla": "memoryvla",
    "memvla": "memoryvla",
    "being-h0.5": "being-h0.5-2b",
    "being-h0.5-2b": "being-h0.5-2b",
    "diffusion-policy": "diffusion-policy",
    "dp": "diffusion-policy",
    "rldx": "rldx-1-ft-rc365",
    "rldx-1": "rldx-1-ft-rc365",
    "rldx-1-ft-rc365": "rldx-1-ft-rc365",
}

# Whitelist of valid {family}-{suite} benchmark identifiers.
_KNOWN_BENCHMARKS: Final[frozenset[str]] = frozenset({
    "libero-spatial",
    "libero-goal",
    "libero-object",
    "libero-10",
    "libero-long",
    "robocasa-5task",   # retired (data removed); name kept so older scripts still resolve
    "robocasa-pnp",
    "robocasa365-atomic-seen",
    "robocasa365-composite-seen",
    "mshab-pick-groceries",
})


def canonicalize_model(name: str) -> str:
    """Map a model identifier (possibly a legacy alias) to the canonical name.

    Raises ValueError for unknown names — register them in _MODEL_ALIAS first.
    """
    key = name.strip().lower().replace("_", "-")
    if key not in _MODEL_ALIAS:
        raise ValueError(
            f"unknown model name {name!r}; "
            f"register it in safevla/paths.py:_MODEL_ALIAS first"
        )
    return _MODEL_ALIAS[key]


def canonicalize_benchmark(name: str) -> str:
    """Validate a benchmark identifier and return its canonical (lower-dash) form."""
    key = name.strip().lower().replace("_", "-")
    if key not in _KNOWN_BENCHMARKS:
        raise ValueError(
            f"unknown benchmark {name!r}; "
            f"register it in safevla/paths.py:_KNOWN_BENCHMARKS first"
        )
    return key


def make_timestamp(at: datetime | None = None) -> str:
    return (at or datetime.now()).strftime(_TS_FMT)


def eval_run_dir(
    benchmark: str,
    model: str,
    tag: str,
    timestamp: str | None = None,
) -> Path:
    """Build runs/S1-3_eval/{benchmark}/{model}/{tag}_{timestamp}/."""
    b = canonicalize_benchmark(benchmark)
    m = canonicalize_model(model)
    if not tag or "/" in tag or " " in tag:
        raise ValueError(f"invalid tag {tag!r}; must be non-empty, no slashes/spaces")
    ts = timestamp or make_timestamp()
    return EVAL_ROOT / b / m / f"{tag}_{ts}"


def train_run_dir(exp_name: str) -> Path:
    """Build runs/T_train/{exp_name}/."""
    if not exp_name or "/" in exp_name:
        raise ValueError(f"invalid exp_name {exp_name!r}")
    return TRAIN_ROOT / exp_name


def exploration_dir(topic: str, date: str | None = None) -> Path:
    """Build runs/X_exploration/{topic}_{date}/ (date defaults to today, YYYYMMDD)."""
    if not topic or "/" in topic or " " in topic:
        raise ValueError(f"invalid topic {topic!r}")
    d = date or datetime.now().strftime("%Y%m%d")
    return EXPLORATION_ROOT / f"{topic}_{d}"


def analysis_dir(topic: str) -> Path:
    """Build runs/S5_analysis/{topic}/ — one dir per S5 analysis script.

    Holds both the data (csv/npz/json) and the rendered figure/table.
    """
    if not topic or "/" in topic or " " in topic:
        raise ValueError(f"invalid topic {topic!r}")
    return ANALYSIS_ROOT / topic


def latest_eval_run(
    benchmark: str,
    model: str,
    tag_prefix: str = "pretrained",
) -> Path:
    """Return the lexicographically-latest eval run dir matching the prefix.

    Path layout: runs/S1-3_eval/{benchmark}/{model}/{tag_prefix}*_{YYYYMMDD_HHMMSS}/
    Because timestamps embed in the directory name as the trailing component
    in `YYYYMMDD_HHMMSS` form, lex-sort coincides with chronological sort.

    Raises FileNotFoundError when no matching run exists.
    """
    parent = EVAL_ROOT / canonicalize_benchmark(benchmark) / canonicalize_model(model)
    if not parent.is_dir():
        raise FileNotFoundError(f"no eval runs at {parent}")
    matches = sorted(p for p in parent.iterdir() if p.is_dir() and p.name.startswith(tag_prefix))
    if not matches:
        raise FileNotFoundError(
            f"no run under {parent} starts with {tag_prefix!r}; "
            f"available: {[p.name for p in parent.iterdir() if p.is_dir()]}"
        )
    return matches[-1]


RAW_DIRNAME: Final = "raw"
DERIVED_DIRNAME: Final = "derived"
# Direct children of a run dir that can never be a RoboCasa task subdir.
NON_TASK_DIRS: Final[frozenset[str]] = frozenset({
    RAW_DIRNAME, DERIVED_DIRNAME, "trajectories", "videos", "workers",
    "_merged", "_deprecated", "__pycache__",
})


def raw_dir(run: Path | str) -> Path:
    """<run>/raw/ -- S2 output (trajectories, videos, RoboCasa per-task dirs)."""
    return Path(run) / RAW_DIRNAME


def derived_dir(run: Path | str) -> Path:
    """<run>/derived/ -- S3 output (stl_robustness*.json, safety_analysis.json)."""
    return Path(run) / DERIVED_DIRNAME


def _resolve(run: Path | str, new_rel: str, legacy_rel: str) -> Path:
    """New-layout path unless only the legacy flat-layout path exists."""
    run = Path(run)
    new, old = run / new_rel, run / legacy_rel
    if new.exists() or not old.exists():
        return new
    return old


def trajectories_dir(run: Path | str) -> Path:
    """<run>/raw/trajectories/ (LIBERO task_N/ep_K.npz; RoboCasa <task>/ep_NNN.npz)."""
    return _resolve(run, f"{RAW_DIRNAME}/trajectories", "trajectories")


def videos_dir(run: Path | str) -> Path:
    """<run>/raw/videos/."""
    return _resolve(run, f"{RAW_DIRNAME}/videos", "videos")


def stl_robustness_path(run: Path | str, name: str = "stl_robustness.json") -> Path:
    """<run>/derived/stl_robustness.json (or a sibling variant such as
    stl_robustness_candidates.json when ``name`` says so)."""
    return _resolve(run, f"{DERIVED_DIRNAME}/{name}", name)


def safety_analysis_path(run: Path | str) -> Path:
    """<run>/derived/safety_analysis.json."""
    return _resolve(run, f"{DERIVED_DIRNAME}/safety_analysis.json", "safety_analysis.json")


def task_raw_root(run: Path | str) -> Path:
    """Directory holding a RoboCasa run's per-task subdirs: <run>/raw/ once
    migrated, the run root itself for legacy flat runs."""
    run = Path(run)
    r = raw_dir(run)
    return r if r.is_dir() else run


def task_raw_dir(run: Path | str, task: str) -> Path:
    """<run>/raw/<task>/ -- one RoboCasa task's episode_*.jsonl, sidecars, summary.json."""
    return _resolve(run, f"{RAW_DIRNAME}/{task}", task)


def is_task_dir_name(name: str) -> bool:
    """False for the layout's own directories (raw, derived, trajectories, ...)."""
    return name not in NON_TASK_DIRS and not name.startswith(".")


def violation_index_path(eval_dir: Path) -> Path:
    """derived/violation_index.json — per-violation video, clip and time window (S3.2).

    Kept alongside stl_robustness.json rather than rewriting it: that file is the scoring record, and editing it would invalidate existing reconciliations.
    """
    return derived_dir(eval_dir) / "violation_index.json"


def clips_dir(eval_dir: Path) -> Path:
    """raw/videos/clips/ — short annotated clips cut per (episode, spec)."""
    return videos_dir(eval_dir) / "clips"


def videos_manifest_path(eval_dir: Path) -> Path:
    """videos/manifest.json inside an eval run dir.

    Manifest schema:
        {
            "<episode_id>": {
                "success": bool,
                "violations": ["constraint_id", ...],
                "video": "ep_<id>.mp4",
                ...
            },
            ...
        }
    """
    return videos_dir(eval_dir) / "manifest.json"


__all__ = [
    "REPO_ROOT",
    "RUNS_DIR",
    "EVAL_ROOT",
    "REVIEWED_PROTOCOLS",
    "protocol_path",
    "TRAIN_ROOT",
    "EXPLORATION_ROOT",
    "AGGREGATE_ROOT",
    "ANALYSIS_ROOT",
    "canonicalize_model",
    "canonicalize_benchmark",
    "make_timestamp",
    "eval_run_dir",
    "train_run_dir",
    "exploration_dir",
    "analysis_dir",
    "latest_eval_run",
    "RAW_DIRNAME",
    "DERIVED_DIRNAME",
    "NON_TASK_DIRS",
    "raw_dir",
    "derived_dir",
    "trajectories_dir",
    "videos_dir",
    "stl_robustness_path",
    "safety_analysis_path",
    "task_raw_root",
    "task_raw_dir",
    "is_task_dir_name",
    "videos_manifest_path",
    "violation_index_path",
    "clips_dir",
]
