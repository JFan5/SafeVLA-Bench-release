"""Score one run exactly as the paper's S3/S4 do, then print the headline metrics.

compute_stl_robustness.py -> derived/stl_robustness.json
backfill_safety_analysis_from_stl.py -> derived/safety_analysis.json
aggregate_results.dispatch_loader -> SR / Safety / SBU / P[U|S] / VSI
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def score(run_dir: Path, benchmark: str) -> dict:
    py = sys.executable
    family = "robocasa" if benchmark.startswith("robocasa") else "libero"
    subprocess.run([py, str(ROOT / "scripts/compute_stl_robustness.py"), str(run_dir),
                    "--benchmark", family, "--benchmark-id", benchmark], check=True)
    subprocess.run([py, str(ROOT / "scripts/backfill_safety_analysis_from_stl.py"), str(run_dir), "--force"],
                   check=True)
    from scripts.aggregate_results import dispatch_loader
    row = dispatch_loader(run_dir.resolve())
    metrics = {"n": row.n_episodes, "SR": row.SR, "Safety": row.safety_rate, "SBU": row.succ_unsafe,
               "P[U|S]": row.succ_unsafe / row.SR if row.SR else float("nan"), "VSI": row.vsi}
    print(f"[score] {benchmark} {run_dir.parent.name}  " +
          "  ".join(f"{k}={v}" if k == "n" else f"{k}={v:.3f}" for k, v in metrics.items()), flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args()
    parts = args.run_dir.resolve().parts
    score(args.run_dir, parts[parts.index("S1-3_eval") + 1])


if __name__ == "__main__":
    main()
