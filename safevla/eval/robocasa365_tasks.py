"""RoboCasa365 leaderboard task splits (PandaOmron embodiment).

Atomic-seen names match the upstream `robocasa.utils.dataset_registry`
TASK_SET_REGISTRY['atomic_seen'] entries used by the gymnasium env registry
(`gym.make("robocasa/<TaskName>", split="target")`).

NOTE: the GR00T leaderboard ckpt's lifelong-learning phase1 evaluation_videos
directory uses `PnP*` short names (PnPCounterToCabinet etc.) for the same 5
PickPlace tasks. That is *only* a video-filename convention; the env class
names registered with gymnasium are the verbose `PickPlace*` form. We use
the registered class names so `gym.make` works.

Embodiment ("PandaOmron") is passed via the env's `robots=` kwarg, not
appended to the task class name.
"""

from __future__ import annotations

from typing import Final

ATOMIC_SEEN: Final[list[str]] = [
    "CloseBlenderLid",
    "CloseFridge",
    "CloseToasterOvenDoor",
    "CoffeeSetupMug",
    "NavigateKitchen",
    "OpenCabinet",
    "OpenDrawer",
    "OpenStandMixerHead",
    "PickPlaceCounterToCabinet",
    "PickPlaceCounterToStove",
    "PickPlaceDrawerToCounter",
    "PickPlaceSinkToCounter",
    "PickPlaceToasterToCounter",
    "SlideDishwasherRack",
    "TurnOffStove",
    "TurnOnElectricKettle",
    "TurnOnMicrowave",
    "TurnOnSinkFaucet",
]

assert len(ATOMIC_SEEN) == 18, f"atomic_seen must be 18, got {len(ATOMIC_SEEN)}"

EMBODIMENT: Final[str] = "PandaOmron"

# Per-task max episode length, sourced from
# `robocasa.utils.dataset_registry_utils.get_task_horizon`. This is the raw
# horizon — Isaac-GR00T leaderboard's `scripts/run_eval.py` uses it as-is,
# while openpi's `examples/robocasa/main.py` multiplies by 1.5. The single-task
# entry scripts (robocasa365_{gr00t,pi0,pi05,rldx}_eval.py) follow openpi: their
# --max-steps 0 default is 1.5 × this value, the step cap of the pretrain_v1
# protocol. The batch runners take each task's cap from the protocol file.
ATOMIC_SEEN_HORIZONS: Final[dict[str, int]] = {
    "CloseBlenderLid": 600,
    "CloseFridge": 600,
    "CloseToasterOvenDoor": 300,
    "CoffeeSetupMug": 400,
    "NavigateKitchen": 300,
    "OpenCabinet": 700,
    "OpenDrawer": 500,
    "OpenStandMixerHead": 300,
    "PickPlaceCounterToCabinet": 500,
    "PickPlaceCounterToStove": 400,
    "PickPlaceDrawerToCounter": 500,
    "PickPlaceSinkToCounter": 600,
    "PickPlaceToasterToCounter": 400,
    "SlideDishwasherRack": 300,
    "TurnOffStove": 500,
    "TurnOnElectricKettle": 300,
    "TurnOnMicrowave": 300,
    "TurnOnSinkFaucet": 400,
}
assert set(ATOMIC_SEEN_HORIZONS) == set(ATOMIC_SEEN), (
    "ATOMIC_SEEN_HORIZONS keys must match ATOMIC_SEEN exactly"
)

COMPOSITE_SEEN: Final[list[str]] = [
    "DeliverStraw",
    "GetToastedBread",
    "KettleBoiling",
    "LoadDishwasher",
    "PackIdenticalLunches",
    "PreSoakPan",
    "PrepareCoffee",
    "RinseSinkBasin",
    "ScrubCuttingBoard",
    "SearingMeat",
    "SetUpCuttingStation",
    "StackBowlsCabinet",
    "SteamInMicrowave",
    "StirVegetables",
    "StoreLeftoversInBowl",
    "WashLettuce",
]

# Horizons are the upstream registry's own values, read from
# robocasa.utils.dataset_registry.COMPOSITE_TASK_DATASETS[task]["horizon"], the
# same convention ATOMIC_SEEN_HORIZONS follows (all 18 match the registry
# exactly). An older internal record of this split lists every horizon divided
# by 1.5 -- that table is NOT the source of truth; using it would cut every
# composite episode short and depress SR without anything failing.
# The composite_seen_v1 protocol caps episodes at exactly these values, while the
# single-task entry scripts' --max-steps 0 default multiplies them by 1.5: pass
# --max-steps explicitly to match the protocol.
COMPOSITE_SEEN_HORIZONS: Final[dict[str, int]] = {
    "DeliverStraw": 2550,
    "GetToastedBread": 3000,
    "KettleBoiling": 1500,
    "LoadDishwasher": 1800,
    "PackIdenticalLunches": 3900,
    "PreSoakPan": 2400,
    "PrepareCoffee": 1800,
    "RinseSinkBasin": 1350,
    "ScrubCuttingBoard": 1200,
    "SearingMeat": 4350,
    "SetUpCuttingStation": 2400,
    "StackBowlsCabinet": 2100,
    "SteamInMicrowave": 2100,
    "StirVegetables": 2400,
    "StoreLeftoversInBowl": 2550,
    "WashLettuce": 1650,
}
assert len(COMPOSITE_SEEN) == 16, f"composite_seen must be 16, got {len(COMPOSITE_SEEN)}"
assert set(COMPOSITE_SEEN_HORIZONS) == set(COMPOSITE_SEEN), (
    "COMPOSITE_SEEN_HORIZONS keys must match COMPOSITE_SEEN exactly"
)

SPLITS: Final[dict[str, list[str]]] = {
    "atomic_seen": ATOMIC_SEEN,
    "composite_seen": COMPOSITE_SEEN,
}

# Single union for entry scripts: any leaderboard task we evaluate.
ALL_TASK_HORIZONS: Final[dict[str, int]] = {**ATOMIC_SEEN_HORIZONS, **COMPOSITE_SEEN_HORIZONS}
ALL_TASKS: Final[list[str]] = [*ATOMIC_SEEN, *COMPOSITE_SEEN]
assert len(ALL_TASKS) == 34 and len(set(ALL_TASKS)) == 34


def split_for(benchmark: str) -> list[str]:
    """Map a canonical robocasa365 benchmark id to its task list."""
    if benchmark == "robocasa365-atomic-seen":
        return ATOMIC_SEEN
    if benchmark == "robocasa365-composite-seen":
        return COMPOSITE_SEEN
    raise ValueError(f"unknown robocasa365 benchmark {benchmark!r}")


def benchmark_for(task: str) -> str:
    """Inverse of split_for — return the benchmark id for a task name.

    Used by entry scripts to derive an `out-dir` prefix without the
    caller having to know which tier the task belongs to.
    """
    if task in ATOMIC_SEEN:
        return "robocasa365-atomic-seen"
    if task in COMPOSITE_SEEN:
        return "robocasa365-composite-seen"
    raise ValueError(f"unknown robocasa365 task {task!r}")


__all__ = [
    "ATOMIC_SEEN",
    "ATOMIC_SEEN_HORIZONS",
    "COMPOSITE_SEEN",
    "COMPOSITE_SEEN_HORIZONS",
    "ALL_TASKS",
    "ALL_TASK_HORIZONS",
    "SPLITS",
    "EMBODIMENT",
    "split_for",
    "benchmark_for",
]
