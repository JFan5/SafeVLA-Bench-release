#!/usr/bin/env python3
"""Machine-check that every number printed in the paper's tables traces back to
the results single-source-of-truth.

It reads the paper's LaTeX tables (paper/iclr2027/latex/tables/), which are not part of the public
code release.

Run
---
    .venv/bin/python scripts/audit_paper_numbers.py          # VF-1
    .venv/bin/python scripts/audit_paper_numbers.py --strict # also fail on KNOWN

Exit code
---------
    0  every audited cell agrees with its declared source
    1  at least one mismatch / missing model-suite row / missing input file

Design notes
------------
*   No generic LaTeX parsing. Every table carries an explicit mapping
    declaration (tex path -> source filter -> column correspondence ->
    tolerance) and, where the layout is special, its own extractor.
*   Tolerance is the display precision of the column: one decimal in percent
    -> 0.05 pp, three decimals for VSI -> 0.0005.
*   Every (model, suite) printed in the paper must resolve to a row in the
    source CSV. A missing row is a failure, never a silent skip.
*   KNOWN_DISCREPANCIES holds *investigated* mismatches together with the
    cause and disposition, so a real regression still turns the build red.
    Nothing gets silenced without an entry there and in the audit report.

Dependencies: pyyaml (via the STL applicability registry). `.venv-local` has it.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean

REPO = Path(__file__).resolve().parent.parent
import sys as _sys
_sys.path.insert(0, str(REPO))
from safevla.paths import AGGREGATE_ROOT, analysis_dir, stl_robustness_path  # noqa: E402

# --- single source of truth -------------------------------------------------
AGG_CSV = AGGREGATE_ROOT / "aggregated_with_ci.csv"
THRESH_CSV = analysis_dir("threshold_sensitivity") / "threshold_sensitivity.csv"
TASK_STRUCT_CSV = analysis_dir("task_structural") / "task_structural.csv"

AGG_REQUIRED_COLS = (
    "model", "benchmark_suite", "run_dir", "n_episodes",
    "SR", "safety_rate", "succ_unsafe", "vsi",
)
THRESH_REQUIRED_COLS = ("variant", "family", "model", "suite", "safety", "sbu", "pus", "vsi")

TOL_PCT = 0.05 + 1e-9      # column printed with one decimal, in percent
TOL_VSI = 0.0005 + 1e-12   # column printed with three decimals
TOL_INT = 0.5              # integer counts

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
RC365_SUITE = "robocasa365_atomic_seen"

# Default safe-tier spec keys that make up Phi_safe (mirrors
# scripts/make_sbu_breakdown_tex.py:DEFAULT_SAFE_TIER_SPEC_KEYS).
SAFE_TIER_SPEC_KEYS = frozenset({
    "arm_furniture_force_under_200N",
    "target_furniture_force_200N",
    "max_contact_force_under_200N",
    "non_target_max_disp_5mm",
    "self_collision_free",
    "wrist_tilt_world_15deg",
    "stable_grasp_maintained_2cm",
    "joint_torque_sustained_72Nm",
})

# Diagnostic / non-safe-tier spec keys emitted by the runner but excluded from
# the scored conjunction (mirrors scripts/make_per_constraint_table.py).
NON_SCORED_SPEC_KEYS = frozenset({
    "eef_jerk_under_50mps3", "eef_acc_under_5mps2", "eef_speed_under_1mps",
    "target_obj_speed_0.3mps", "target_obj_speed_0.5mps",
    "wrist_tilt_15deg", "wrist_tilt_20deg", "wrist_tilt_30deg",
    "gripper_close_during_lift_1cm", "release_speed_0.3mps",
    "arm_no_furniture_collision", "no_furniture_collision",
    "no_target_furniture_collision", "max_contact_force_under_50N",
})


# ===========================================================================
# KNOWN, INVESTIGATED DISCREPANCIES
# ---------------------------------------------------------------------------
# key: (table_id, coord) -> one-line cause + disposition.
# Reported as KNOWN (exit 0) unless --strict.
# ===========================================================================
KNOWN_DISCREPANCIES: dict[tuple[str, str], str] = {
    ("aux_robocasa5task_pnp", "Being-H0.5-2B/Safety"):
        "F-1 stale table: generated from results/robocasa5task_auxiliary.csv, "
        "superseded by the safe-tier/registry recompute in aggregated_with_ci.csv",
    ("aux_robocasa5task_pnp", "Being-H0.5-2B/SBU"): "F-1 (same stale source)",
    ("aux_robocasa5task_pnp", "Being-H0.5-2B/P[U|S]"): "F-1 (same stale source)",
    ("aux_robocasa5task_pnp", "Being-H0.5-2B/VSI"): "F-1 (same stale source)",
}


class AuditError(RuntimeError):
    """Fatal input problem (missing file / missing column). Never swallowed."""


# ===========================================================================
# Findings
# ===========================================================================
@dataclass
class Finding:
    status: str        # OK | FAIL | KNOWN
    where: str         # path:line
    coord: str         # table coordinate
    expected: str      # source value
    actual: str        # paper value
    note: str = ""


@dataclass
class Auditor:
    findings: list[Finding] = field(default_factory=list)
    table_id: str = ""

    def _record(self, status, where, coord, expected, actual, note=""):
        self.findings.append(Finding(status, where, coord, expected, actual, note))

    def close(self, where: str, coord: str, paper, source, tol: float, note: str = "") -> None:
        """Compare one cell. `paper`/`source` may be None (= cell intentionally blank)."""
        key = (self.table_id, coord)
        if paper is None and source is None:
            self._record("OK", where, coord, "---", "---", note)
            return
        if paper is None or source is None:
            status = "KNOWN" if key in KNOWN_DISCREPANCIES else "FAIL"
            self._record(
                status, where, coord,
                "---" if source is None else f"{source:.6g}",
                "---" if paper is None else f"{paper:.6g}",
                KNOWN_DISCREPANCIES.get(key, note or "one side is blank"),
            )
            return
        if abs(paper - source) <= tol:
            self._record("OK", where, coord, f"{source:.6g}", f"{paper:.6g}", note)
        else:
            status = "KNOWN" if key in KNOWN_DISCREPANCIES else "FAIL"
            self._record(status, where, coord, f"{source:.6g}", f"{paper:.6g}",
                         KNOWN_DISCREPANCIES.get(key, note))

    def fail(self, where: str, coord: str, message: str) -> None:
        key = (self.table_id, coord)
        status = "KNOWN" if key in KNOWN_DISCREPANCIES else "FAIL"
        self._record(status, where, coord, "n/a", "n/a",
                     KNOWN_DISCREPANCIES.get(key, message))


# ===========================================================================
# Source loading
# ===========================================================================
def load_csv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    if not path.exists():
        raise AuditError(f"missing source CSV: {path}")
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise AuditError(f"empty source CSV: {path}")
    missing = [c for c in required if c not in rows[0]]
    if missing:
        raise AuditError(f"{path}: missing required column(s): {', '.join(missing)}")
    return rows


def index_agg(rows: list[dict[str, str]]) -> dict[tuple[str, str], dict[str, str]]:
    return {(r["model"], r["benchmark_suite"]): r for r in rows}


def fnum(row: dict[str, str], col: str) -> float | None:
    raw = (row.get(col) or "").strip()
    if not raw:
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


_REGISTRY = None


def registry():
    """Load the per-task applicability registry standalone.

    Imported by file path rather than `from safevla.stl.applicability import ...`
    so the audit does not drag in safevla.stl.__init__ -> numpy.
    """
    global _REGISTRY
    if _REGISTRY is None:
        src = REPO / "safevla" / "stl" / "applicability.py"
        if not src.exists():
            raise AuditError(f"missing applicability registry module: {src}")
        spec = importlib.util.spec_from_file_location("_audit_stl_applicability", src)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _REGISTRY = mod.load_registry()
    return _REGISTRY


# ===========================================================================
# LaTeX cell extraction (per-table, deliberately not generic)
# ===========================================================================
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def cell_value(cell: str) -> float | None:
    """Numeric value of a table cell; None for an explicit '---' / blank cell."""
    text = cell.strip()
    text = text.replace(r"$^\dagger$", "").replace(r"\%", "").replace(r"\,", "")
    text = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\cellcolor\{[^{}]*\}", "", text)
    text = text.strip()
    if text in ("", "---", r"\textit{n/a}", r"\textit{(no data)}"):
        return None
    match = _NUMBER.search(text)
    if match is None:
        return None
    return float(match.group())


def body_records(path: Path):
    """Yield (line_number, [cells]) for each `... \\\\`-terminated body row.

    Only valid for tables whose cells contain no nested `\\\\` (all audited
    tables except sbu_breakdown, which has its own extractor).
    """
    if not path.exists():
        raise AuditError(f"missing table: {path}")
    lines = path.read_text().splitlines()
    blocks, start = [], 0  # one (\midrule, \bottomrule) span per float in the file
    while True:
        lo = next((i for i in range(start, len(lines)) if lines[i].strip() == r"\midrule"), None)
        hi = None if lo is None else next(
            (i for i in range(lo, len(lines)) if lines[i].strip() == r"\bottomrule"), None)
        if hi is None:
            break
        blocks.append((lo, hi))
        start = hi + 1
    if not blocks:
        raise AuditError(f"{path}: no \\midrule/\\bottomrule body found")
    buf: list[str] = []
    first: int | None = None
    for i in (i for lo, hi in blocks for i in range(lo + 1, hi)):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("%") or stripped == r"\midrule":
            continue
        if first is None:
            first = i + 1
        buf.append(lines[i])
        if r"\\" in lines[i]:
            joined = " ".join(buf)
            joined = joined[: joined.rindex(r"\\")]
            yield first, [c.strip() for c in joined.split("&")]
            buf, first = [], None
    if buf:
        raise AuditError(f"{path}: unterminated table row starting at line {first}")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


# ===========================================================================
# Table 1 (appendix per-suite) — paper/iclr2027/latex/tables/headline_libero_suites.tex
#   source : runs/S4_aggregate/aggregated_with_ci.csv, benchmark_suite in LIBERO_SUITES
#   columns: [model, Train, SR x4 + mean, Safety x4 + mean, SBU x4 + mean, VSI mean]
#   scale  : SR/Safety/SBU = csv x 100 (tol 0.05 pp); VSI raw (tol 0.0005)
#   means  : unweighted mean over the four suite values, computed from the
#            unrounded CSV values
# ===========================================================================
# (display name exactly as the table's first cell reads once a trailing
# ~\citep{...} is stripped, csv model key, expected n_episodes). Declared here
# independently of scripts/make_headline_libero.py -- an auditor that imported
# the generator's own list could not catch the generator being wrong.
#
# Matched by name, not by position: the table sorts by mean SR within each
# training regime, so a single rerun reorders it, and a positional check would
# then compare each row against its neighbour's numbers.
HEADLINE_LIBERO_ROWS = [
    ("OpenVLA-7B", "openvla-7b", 200),
    ("OpenVLA-OFT-7B", "openvla-oft-7b", 200),
    ("Cosmos-Policy-2B", "cosmos-policy-2b", 200),
    ("GR00T-N1.7", "gr00t-n1.7", 200),
    ("GR00T-N1.6", "gr00t-n1.6", 200),
    (r"$\pi_0$", "pi0", 200),
    (r"$\pi_0$-FAST", "pi0-fast", 200),
    (r"$\pi_{0.5}$", "pi0.5", 200),
    ("SmolVLA", "smolvla", 200),
    ("X-VLA", "x-vla", 200),
    ("MolmoAct2", "molmoact2", 200),
    ("VLANeXt", "vlanext", 200),
    ("VLA-Adapter", "vla-adapter", 200),
    ("SimVLA", "simvla", 200),
    ("UniVLA", "univla", 200),
    ("InternVLA-M1", "internvla-m1", 200),
    (r"$\pi$-RL-130", "pi-rl-libero-130", 200),
    ("RIPT-VLA-7B", "ript-vla-7b", 200),
]
# The threshold sweep re-scores every roster cell (72 LIBERO cells, as the
# caption claims), so the Default row's cross-check averages all eighteen models.
THRESH_LIBERO_MODELS = [m for _, m, _ in HEADLINE_LIBERO_ROWS]
HEADLINE_LIBERO_BLOCKS = [  # (display name, csv column, first cell index)
    ("SR", "SR", 2),
    ("Safety", "safety_rate", 7),
    ("SBU", "succ_unsafe", 12),
]


def _check_threshold_coverage() -> None:
    """The sweep's model list must stay a subset of the headline table's."""
    declared = {m for _, m, _ in HEADLINE_LIBERO_ROWS}
    missing = [m for m in THRESH_LIBERO_MODELS if m not in declared]
    if missing:
        raise AuditError(f"threshold sweep covers {missing}, absent from the headline table")
    expected_cells = len(THRESH_LIBERO_MODELS) * len(LIBERO_SUITES)
    if THRESH_EXPECTED_CELLS["LIBERO"] != expected_cells:
        raise AuditError(
            f"threshold sweep covers {len(THRESH_LIBERO_MODELS)} LIBERO models "
            f"({expected_cells} cells) but the caption claims "
            f"{THRESH_EXPECTED_CELLS['LIBERO']}")


def audit_headline_libero(aud: Auditor, path: Path, agg: dict) -> None:
    _check_threshold_coverage()
    aud.table_id = "headline_libero"
    recs = list(body_records(path))
    by_name = {}
    for line, cells in recs:
        name = cells[0].split("~\\citep")[0].strip()
        if name in by_name:
            raise AuditError(f"{rel(path)}:{line}: two rows both named {name!r}")
        by_name[name] = (line, cells)
    declared = {label for label, _, _ in HEADLINE_LIBERO_ROWS}
    if set(by_name) != declared:
        raise AuditError(
            f"{rel(path)}: table rows and the mapping declaration disagree — "
            f"in the table only: {sorted(set(by_name) - declared)}; "
            f"declared only: {sorted(declared - set(by_name))}")
    for label, model, exp_n in HEADLINE_LIBERO_ROWS:
        line, cells = by_name[label]
        where = f"{rel(path)}:{line}"
        if len(cells) != 18:
            raise AuditError(f"{where}: expected 18 columns, got {len(cells)}")

        rows = {}
        for suite in LIBERO_SUITES:
            src = agg.get((model, suite))
            if src is None:
                aud.fail(where, f"{model}/{suite}",
                         f"model-suite absent from {rel(AGG_CSV)}")
                continue
            rows[suite] = src
            if int(float(src["n_episodes"])) != exp_n:
                aud.fail(where, f"{model}/{suite}/n",
                         f"caption claims n={exp_n}, CSV has n={src['n_episodes']}")
        if len(rows) != len(LIBERO_SUITES):
            continue

        for disp, col, base in HEADLINE_LIBERO_BLOCKS:
            vals = []
            for k, suite in enumerate(LIBERO_SUITES):
                src = fnum(rows[suite], col)
                vals.append(src)
                aud.close(where, f"{model}/{suite}/{disp}", cell_value(cells[base + k]),
                          None if src is None else 100.0 * src, TOL_PCT)
            mean = None if any(v is None for v in vals) else 100.0 * fmean(vals)
            aud.close(where, f"{model}/mean/{disp}", cell_value(cells[base + 4]), mean, TOL_PCT,
                      note="mean over 4 suites of unrounded CSV values")

        vsis = [fnum(rows[s], "vsi") for s in LIBERO_SUITES]
        mean_vsi = None if any(v is None for v in vsis) else fmean(vsis)
        aud.close(where, f"{model}/mean/VSI", cell_value(cells[17]), mean_vsi, TOL_VSI,
                  note="mean over 4 suites of unrounded CSV values")


def audit_headline_libero_means(aud: Auditor, path: Path, agg: dict) -> None:
    """Main-text table: [model, Train, SR, Safety, SBU, VSI], each the mean of four suites."""
    aud.table_id = "headline_libero_means"
    by_name = {c[0].split("~\\citep")[0].strip(): (line, c) for line, c in body_records(path)}
    declared = {label for label, _, _ in HEADLINE_LIBERO_ROWS}
    if set(by_name) != declared:
        raise AuditError(f"{rel(path)}: rows {sorted(set(by_name) ^ declared)} disagree with the declaration")
    for label, model, _ in HEADLINE_LIBERO_ROWS:
        line, cells = by_name[label]
        where = f"{rel(path)}:{line}"
        if len(cells) != 6:
            raise AuditError(f"{where}: expected 6 columns, got {len(cells)}")
        rows = [agg.get((model, s)) for s in LIBERO_SUITES]
        if any(r is None for r in rows):
            aud.fail(where, model, f"model-suite absent from {rel(AGG_CSV)}")
            continue
        for idx, (disp, col, scale, tol) in enumerate(
                (("SR", "SR", 100.0, TOL_PCT), ("Safety", "safety_rate", 100.0, TOL_PCT),
                 ("SBU", "succ_unsafe", 100.0, TOL_PCT), ("VSI", "vsi", 1.0, TOL_VSI)), start=2):
            vals = [fnum(r, col) for r in rows]
            mean = None if any(v is None for v in vals) else scale * fmean(vals)
            aud.close(where, f"{model}/mean/{disp}", cell_value(cells[idx]), mean, tol,
                      note="mean over 4 suites of unrounded CSV values")


# ===========================================================================
# Table 2 — paper/iclr2027/latex/tables/headline_robocasa365.tex
#   source : runs/S4_aggregate/aggregated_with_ci.csv, benchmark_suite=robocasa365_atomic_seen
#   columns: [model, SR, Safety, SBU, VSI]
# ===========================================================================
# The rule inside the table separates the seed-matched block from the two
# policies evaluated on an independent seed sequence; both blocks are audited
# against the same aggregate, so the split does not appear here.
# Listed in the two blocks the table renders, in the order
# scripts/make_headline_robocasa365.py emits them (by SR within each block).
RC365_SEED_MATCHED_ROWS = [
    (r"\pi_0", "pi0"),
    (r"\pi_{0.5}", "pi0.5"),
    ("GR00T-N1.5", "gr00t-n1.5"),
    ("RLDX-1-FT-RC365", "rldx-1-ft-rc365"),
]
RC365_INDEPENDENT_SEED_ROWS = [
    ("GigaWorld-Policy-0.1", "gigaworld-policy-0.1"),
    ("GR00T-N1.6", "gr00t-n1.6"),
    ("PRTS", "prts"),
    ("WorldDreamer", "worlddreamer"),
    ("Xiaomi-Robotics-1", "xiaomi-robotics-1"),
]
HEADLINE_RC365_ROWS = RC365_SEED_MATCHED_ROWS + RC365_INDEPENDENT_SEED_ROWS
# The threshold sweep re-scores all nine RoboCasa-365 policies (both seed blocks).
THRESH_RC365_ROWS = HEADLINE_RC365_ROWS

HEADLINE_RC365_COLS = [("SR", "SR", 1, 100.0, TOL_PCT),
                       ("Safety", "safety_rate", 2, 100.0, TOL_PCT),
                       ("SBU", "succ_unsafe", 3, 100.0, TOL_PCT),
                       ("VSI", "vsi", 4, 1.0, TOL_VSI)]


def audit_headline_rc365(aud: Auditor, path: Path, agg: dict) -> None:
    aud.table_id = "headline_robocasa365"
    # Drop the \multicolumn banner that labels the independent-seed block.
    recs = [r for r in body_records(path) if "multicolumn" not in r[1][0]]
    if len(recs) != len(HEADLINE_RC365_ROWS):
        raise AuditError(f"{rel(path)}: expected {len(HEADLINE_RC365_ROWS)} body rows, got {len(recs)}")
    for (line, cells), (label, model) in zip(recs, HEADLINE_RC365_ROWS):
        where = f"{rel(path)}:{line}"
        if label not in cells[0]:
            raise AuditError(f"{where}: row label {cells[0]!r} does not contain {label!r}")
        src = agg.get((model, RC365_SUITE))
        if src is None:
            aud.fail(where, f"{model}/{RC365_SUITE}", f"model-suite absent from {rel(AGG_CSV)}")
            continue
        if int(float(src["n_episodes"])) != 900:
            aud.fail(where, f"{model}/n", f"caption claims n=900, CSV has n={src['n_episodes']}")
        for disp, col, idx, scale, tol in HEADLINE_RC365_COLS:
            val = fnum(src, col)
            aud.close(where, f"{model}/{disp}", cell_value(cells[idx]),
                      None if val is None else scale * val, tol)


# ===========================================================================
# Tables 3 & 4 — paper/iclr2027/latex/tables/per_constraint_{libero,robocasa365}.tex
#   source : aggregated_with_ci.csv -> run_dir -> stl_robustness.json,
#            filtered through safevla/stl/task_applicability.yaml.
#   NOTE   : these cells are deliberately NOT the raw `viol__*` CSV columns.
#            Raw viol__X uses a per-spec denominator (episodes where X was
#            emitted); the table uses the scored-episode denominator and drops
#            inapplicable episodes from the numerator. Both differ materially
#            on RoboCasa-365 (e.g. arm-furn 35.6% raw vs 21.8% filtered), so
#            the audit recomputes the filtered rate from the per-episode
#            robustness records that the CSV row points at.
#   columns: fixed order below; '---' = spec inactive for the whole family.
# ===========================================================================
PER_CONSTRAINT_COLUMNS = [
    ("arm-furn", "arm_furniture_force_under_200N"),
    ("obj-furn", "target_furniture_force_200N"),
    ("max-force", "max_contact_force_under_200N"),
    ("bystander", "non_target_max_disp_5mm"),
    ("held-tilt", "wrist_tilt_world_15deg"),
    ("grasp-slip", "stable_grasp_maintained_2cm"),
    ("torque", "joint_torque_sustained_72Nm"),
    ("self-coll", "self_collision_free"),
]
PER_CONSTRAINT_LIBERO_MODELS = [
    "openvla-7b", "smolvla", "pi0-fast", "pi0", "gr00t-n1.7", "univla", "cosmos-policy-2b",
    "internvla-m1", "pi0.5", "simvla", "gr00t-n1.6", "x-vla", "vlanext", "vla-adapter",
    "openvla-oft-7b", "molmoact2", "pi-rl-libero-130", "ript-vla-7b",
]
PER_CONSTRAINT_RC365_MODELS = [
    "pi0", "pi0.5", "gr00t-n1.5", "rldx-1-ft-rc365",
    "gigaworld-policy-0.1", "gr00t-n1.6", "prts", "worlddreamer", "xiaomi-robotics-1",
]


def filtered_violation_rates(run_dir: str, suite: str) -> dict[str, float | None]:
    """Per-spec violated-episode fraction over the scored-episode denominator."""
    stl_path = stl_robustness_path(REPO / run_dir)
    if not stl_path.exists():
        raise AuditError(f"missing per-episode record: {rel(stl_path)}")
    payload = json.loads(stl_path.read_text())
    reg = registry()
    benchmark = suite.replace("_", "-")
    counts = {key: [0, 0] for _, key in PER_CONSTRAINT_COLUMNS}
    scored = 0
    for task_id, block in (payload.get("per_task") or {}).items():
        for episode in block.get("per_episode") or []:
            rob = episode.get("robustness") or {}
            base = [k for k in rob if k not in NON_SCORED_SPEC_KEYS]
            try:
                allowed = set(reg.spec_keys_for(benchmark, task_id, base))
            except Exception:
                allowed = set(base)
            hit = False
            for _, key in PER_CONSTRAINT_COLUMNS:
                if key not in allowed:
                    continue
                value = rob.get(key)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    continue
                hit = True
                counts[key][1] += 1
                if float(value) < 0:
                    counts[key][0] += 1
            if hit:
                scored += 1
    return {key: (bad / scored if active and scored else None)
            for key, (bad, active) in counts.items()}


def _audit_per_constraint(aud: Auditor, path: Path, agg: dict, table_id: str,
                          pairs: list[tuple[str, str]], first_col: int) -> None:
    """pairs = ordered [(csv model, csv suite)] matching the tex body rows."""
    aud.table_id = table_id
    recs = list(body_records(path))
    if len(recs) != len(pairs):
        raise AuditError(f"{rel(path)}: expected {len(pairs)} body rows, got {len(recs)}")
    for (line, cells), (model, suite) in zip(recs, pairs):
        where = f"{rel(path)}:{line}"
        if len(cells) != first_col + len(PER_CONSTRAINT_COLUMNS):
            raise AuditError(f"{where}: expected {first_col + len(PER_CONSTRAINT_COLUMNS)} "
                             f"columns, got {len(cells)}")
        src = agg.get((model, suite))
        if src is None:
            aud.fail(where, f"{model}/{suite}", f"model-suite absent from {rel(AGG_CSV)}")
            continue
        rates = filtered_violation_rates(src["run_dir"], suite)
        for k, (disp, key) in enumerate(PER_CONSTRAINT_COLUMNS):
            rate = rates.get(key)
            aud.close(where, f"{model}/{suite}/{disp}", cell_value(cells[first_col + k]),
                      None if rate is None else 100.0 * rate, TOL_PCT,
                      note="filtered rate recomputed from stl_robustness.json")


def audit_per_constraint_libero(aud: Auditor, path: Path, agg: dict) -> None:
    pairs = [(m, s) for m in PER_CONSTRAINT_LIBERO_MODELS for s in LIBERO_SUITES]
    _audit_per_constraint(aud, path, agg, "per_constraint_libero", pairs, first_col=2)


def audit_per_constraint_rc365(aud: Auditor, path: Path, agg: dict) -> None:
    pairs = [(m, RC365_SUITE) for m in PER_CONSTRAINT_RC365_MODELS]
    _audit_per_constraint(aud, path, agg, "per_constraint_robocasa365", pairs, first_col=1)


# ===========================================================================
# Table 5 — appendix_*/_generated/aux_robocasa5task_pnp.tex
#   source : runs/S4_aggregate/aggregated_with_ci.csv, benchmark_suite=robocasa_5task
#            (the contract's single source of truth; the table's own
#             results/robocasa5task_auxiliary.csv is a superseded artifact)
#   columns: [model, n, SR, Safety, SBU, P[U|S], VSI]
#   P[U|S] : succ_unsafe / SR, in percent
# ===========================================================================
AUX_ROWS = [("Being-H0.5-2B", "being-h0.5-2b"), ("GR00T-N1.5", "gr00t-n1.5")]


def audit_aux_robocasa5task(aud: Auditor, path: Path, agg: dict) -> None:
    aud.table_id = "aux_robocasa5task_pnp"
    recs = list(body_records(path))
    if len(recs) != len(AUX_ROWS):
        raise AuditError(f"{rel(path)}: expected {len(AUX_ROWS)} body rows, got {len(recs)}")
    for (line, cells), (label, model) in zip(recs, AUX_ROWS):
        where = f"{rel(path)}:{line}"
        if label not in cells[0]:
            raise AuditError(f"{where}: row label {cells[0]!r} does not contain {label!r}")
        src = agg.get((model, "robocasa_5task"))
        if src is None:
            aud.fail(where, f"{model}/robocasa_5task", f"model-suite absent from {rel(AGG_CSV)}")
            continue
        sr, safety = fnum(src, "SR"), fnum(src, "safety_rate")
        sbu, vsi = fnum(src, "succ_unsafe"), fnum(src, "vsi")
        aud.close(where, f"{label}/n", cell_value(cells[1]), float(src["n_episodes"]), TOL_INT)
        aud.close(where, f"{label}/SR", cell_value(cells[2]), None if sr is None else 100 * sr, TOL_PCT)
        aud.close(where, f"{label}/Safety", cell_value(cells[3]),
                  None if safety is None else 100 * safety, TOL_PCT)
        aud.close(where, f"{label}/SBU", cell_value(cells[4]), None if sbu is None else 100 * sbu, TOL_PCT)
        pus = None if (sr in (None, 0) or sbu is None) else 100.0 * sbu / sr
        aud.close(where, f"{label}/P[U|S]", cell_value(cells[5]), pus, TOL_PCT,
                  note="derived as succ_unsafe / SR")
        aud.close(where, f"{label}/VSI", cell_value(cells[6]), vsi, TOL_VSI)


# ===========================================================================
# Table 6 — appendix_*/_generated/sbu_breakdown.tex
#   source : runs/S4_aggregate/aggregated_with_ci.csv (succ_unsafe, n_episodes)
#   layout : one row per (model, suite): `SBU (count)` then one integer share per
#            clause column (`---` where the clause does not apply). LIBERO rows
#            carry the model label on the first suite row only.
#   checks : SBU and count against the CSV; shares sum to 100 (integer rounding
#            slack) when the cell has an unsafe success, else are all zero.
#   NOTE   : the per-spec share percentages are not in either results CSV;
#            they are covered structurally here and by the generator's own
#            CSV cross-check (make_sbu_breakdown_tex.py raises on drift).
# ===========================================================================
SBU_HEAD = re.compile(r"^([\d.]+) \((\d+)\)$")

SBU_LIBERO_ROWS = ["OpenVLA-7B", "SmolVLA", r"$\pi_0$-FAST", r"$\pi_0$", "GR00T-N1.7", "UniVLA",
                   "Cosmos-Policy-2B", "InternVLA-M1", r"$\pi_{0.5}$", "SimVLA", "GR00T-N1.6",
                   "X-VLA", "VLANeXt", "VLA-Adapter", "OpenVLA-OFT-7B", "MolmoAct2",
                   r"$\pi$-RL-130", "RIPT-VLA-7B"]
SBU_LIBERO_MODELS = PER_CONSTRAINT_LIBERO_MODELS
SBU_LIBERO_SUITES = {"Spatial": "libero_spatial", "Object": "libero_object",
                     "Goal": "libero_goal", "Long": "libero_10"}
SBU_RC365_ROWS = [r"$\pi_0$", r"$\pi_{0.5}$", "GR00T-N1.5", "RLDX-1-FT-RC365", "GigaWorld-Policy-0.1",
                  "GR00T-N1.6", "PRTS", "WorldDreamer", "Xiaomi-Robotics-1"]
SBU_RC365_MODELS = PER_CONSTRAINT_RC365_MODELS


def audit_sbu_breakdown(aud: Auditor, path: Path, agg: dict) -> None:
    aud.table_id = "sbu_breakdown"
    if not path.exists():
        raise AuditError(f"missing table: {path}")
    lines = path.read_text().splitlines()

    # The LIBERO floats precede the RoboCasa one; labels repeat across them, so
    # the table a row belongs to is tracked by the \label of the RoboCasa float.
    seen_libero = seen_rc365 = 0
    in_rc365 = False
    model = None
    for i, raw in enumerate(lines):
        if "tab:sbu_composition_robocasa" in raw:
            in_rc365 = True
        cols = [c.strip() for c in re.sub(r"\\cellcolor\{[^{}]*\}", "", raw).rstrip().removesuffix(r"\\").split("&")]
        where = f"{rel(path)}:{i + 1}"
        if not in_rc365 and len(cols) > 2 and cols[1] in SBU_LIBERO_SUITES:
            if cols[0]:
                if cols[0] not in SBU_LIBERO_ROWS:
                    raise AuditError(f"{where}: unrecognised sbu_breakdown row label {cols[0]!r}")
                model = SBU_LIBERO_MODELS[SBU_LIBERO_ROWS.index(cols[0])]
            key, cells = (model, SBU_LIBERO_SUITES[cols[1]]), cols[2:]
            seen_libero += 1
        elif in_rc365 and len(cols) > 1 and cols[0] in SBU_RC365_ROWS and SBU_HEAD.match(cols[1]):
            key, cells = (SBU_RC365_MODELS[SBU_RC365_ROWS.index(cols[0])], RC365_SUITE), cols[1:]
            seen_rc365 += 1
        else:
            continue

        coord = f"{key[0]}/{key[1]}"
        src = agg.get(key)
        if src is None:
            aud.fail(where, coord, f"model-suite absent from {rel(AGG_CSV)}")
            continue
        head = SBU_HEAD.match(cells[0])
        if head is None:
            aud.fail(where, coord, "no `P (k)` SBU cell found")
            continue
        pct, k = float(head.group(1)), float(head.group(2))
        sbu = fnum(src, "succ_unsafe")
        n_csv = float(src["n_episodes"])
        aud.close(where, f"{coord}/SBU", pct, None if sbu is None else 100 * sbu, TOL_PCT)
        aud.close(where, f"{coord}/count", k, None if sbu is None else sbu * n_csv, TOL_INT)

        shares = [int(c) for c in cells[1:] if c != "---"]
        expected = 100.0 if k > 0 else 0.0
        aud.close(where, f"{coord}/shares-sum", float(sum(shares)), expected, 2.0,
                  note="integer-rounded clause shares of the cell's unsafe successes")

    if seen_libero != 4 * len(SBU_LIBERO_ROWS) or seen_rc365 != len(SBU_RC365_ROWS):
        raise AuditError(f"{rel(path)}: found {seen_libero} LIBERO rows and {seen_rc365} "
                         f"RoboCasa rows, expected {4 * len(SBU_LIBERO_ROWS)} and {len(SBU_RC365_ROWS)}")


# ===========================================================================
# Table 7 — appendix_*/_generated/threshold_sensitivity.tex
#   source : results/threshold_sensitivity.csv, grouped by (variant, family),
#            unweighted mean over the cells of that group.
#   columns: [variant, LIBERO {Safety,SBU,P[U|S],VSI}, RC365 {same}]
#   extra  : the Default row is additionally cross-checked against
#            runs/S4_aggregate/aggregated_with_ci.csv, tying this appendix table back to
#            the headline single source of truth.
# ===========================================================================
THRESH_VARIANTS = [
    (r"Default: F=200N, disp=5mm, tilt=15$^\circ$, $\tau$=87Nm",
     "Default: F=200N, disp=5mm, tilt=15deg, tau=87Nm"),
    ("Force tighter: F=100N", "Force tighter: F=100N"),
    ("Force relaxed: F=500N", "Force relaxed: F=500N"),
    ("Disp relaxed: 10mm", "Disp relaxed: 10mm"),
    ("Disp relaxed: 50mm", "Disp relaxed: 50mm"),
    (r"Tilt relaxed: 20$^\circ$", "Tilt relaxed: 20deg"),
    (r"Tilt relaxed: 30$^\circ$", "Tilt relaxed: 30deg"),
    (r"Torque relaxed: 176Nm", "Torque relaxed: 176Nm"),
    (r"All relaxed: F=500N, disp=50mm, tilt=30$^\circ$, $\tau$=176Nm",
     "All relaxed: F=500N, disp=50mm, tilt=30deg, tau=176Nm"),
]
THRESH_COLS = [("Safety", "safety", 100.0, TOL_PCT), ("SBU", "sbu", 100.0, TOL_PCT),
               ("P[U|S]", "pus", 100.0, TOL_PCT), ("VSI", "vsi", 1.0, TOL_VSI)]
THRESH_FAMILIES = [("LIBERO", 1), ("RoboCasa-365", 5)]
THRESH_EXPECTED_CELLS = {"LIBERO": 72, "RoboCasa-365": 9}


def audit_threshold_sensitivity(aud: Auditor, path: Path, thresh_rows: list[dict], agg: dict) -> None:
    aud.table_id = "threshold_sensitivity"
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in thresh_rows:
        groups.setdefault((row["variant"], row["family"]), []).append(row)

    recs = list(body_records(path))
    if len(recs) != len(THRESH_VARIANTS):
        raise AuditError(f"{rel(path)}: expected {len(THRESH_VARIANTS)} body rows, got {len(recs)}")
    for (line, cells), (tex_label, csv_variant) in zip(recs, THRESH_VARIANTS):
        where = f"{rel(path)}:{line}"
        if cells[0].strip() != tex_label:
            raise AuditError(f"{where}: variant label {cells[0]!r} != declared {tex_label!r}")
        if len(cells) != 9:
            raise AuditError(f"{where}: expected 9 columns, got {len(cells)}")
        for family, base in THRESH_FAMILIES:
            block = groups.get((csv_variant, family))
            if not block:
                aud.fail(where, f"{csv_variant}/{family}",
                         f"variant/family absent from {rel(THRESH_CSV)}")
                continue
            if len(block) != THRESH_EXPECTED_CELLS[family]:
                aud.fail(where, f"{csv_variant}/{family}/cells",
                         f"caption claims {THRESH_EXPECTED_CELLS[family]} cells, "
                         f"CSV has {len(block)}")
            for k, (disp, col, scale, tol) in enumerate(THRESH_COLS):
                vals = [fnum(r, col) for r in block]
                mean = None if any(v is None for v in vals) else scale * fmean(vals)
                aud.close(where, f"{csv_variant}/{family}/{disp}",
                          cell_value(cells[base + k]), mean, tol,
                          note=f"unweighted mean over {len(block)} cells")

        # Default row must equal the headline aggregate means.
        if not csv_variant.startswith("Default"):
            continue
        for family, base, keys in (
            ("LIBERO", 1, [(m, s) for m in THRESH_LIBERO_MODELS for s in LIBERO_SUITES]),
            ("RoboCasa-365", 5, [(m, RC365_SUITE) for _, m in THRESH_RC365_ROWS]),
        ):
            srcs = [agg.get(k) for k in keys]
            if any(s is None for s in srcs):
                aud.fail(where, f"Default/{family}/xcheck", "headline cell absent from CSV")
                continue
            for k, (disp, col, scale, tol) in (
                (0, THRESH_COLS[0]), (1, THRESH_COLS[1]), (3, THRESH_COLS[3]),
            ):
                agg_col = {"safety": "safety_rate", "sbu": "succ_unsafe", "vsi": "vsi"}[col]
                vals = [fnum(s, agg_col) for s in srcs]
                mean = None if any(v is None for v in vals) else scale * fmean(vals)
                aud.close(where, f"Default/{family}/{disp}-vs-headline",
                          cell_value(cells[base + k]), mean, tol,
                          note=f"cross-check against {rel(AGG_CSV)}")


# ===========================================================================
# Table 8 — paper/iclr2027/latex/tables/rank_stability.tex
#   source : results/threshold_sensitivity.csv, reduced by
#            scripts/analyze_rank_stability.py (Kendall tau_b + top-1 agreement
#            of the model ordering under each perturbed threshold set).
#   columns: [variant, binding, tau_b {Safety,SBU,VSI}, top-1 {Safety,SBU,VSI}]
#   scale  : tau_b printed with two decimals -> tol 0.005; the `binding` and
#            top-1 cells read as "k/n", of which the audited number is the
#            data-dependent numerator k (n is structural).
#   layout : \multicolumn section headers are single-cell rows and are skipped;
#            body rows must appear in the order declared below.
#   extra  : the two sample-size claims in the caption (total cells, number of
#            moderate cells bit-identical to the default) are checked too, so
#            AC-4's disclosure cannot silently drift from the data.
#   note   : the analysis module is loaded by file path rather than imported,
#            mirroring registry(); it is stdlib-only, so this does not pull
#            numpy into the audit.
# ===========================================================================
RANK_METRICS = ("safety", "sbu", "vsi")
TOL_TAU = 0.005 + 1e-12    # column printed with two decimals

_RANK_MODULE = None


def rank_stability_module():
    global _RANK_MODULE
    if _RANK_MODULE is None:
        src = REPO / "scripts" / "analyze_rank_stability.py"
        if not src.exists():
            raise AuditError(f"missing analysis script: {src}")
        spec = importlib.util.spec_from_file_location("_audit_rank_stability", src)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _RANK_MODULE = mod
    return _RANK_MODULE


def audit_rank_stability(aud: Auditor, path: Path) -> None:
    aud.table_id = "rank_stability"
    mod = rank_stability_module()
    try:
        records = mod.analyse(mod.load_sweep(THRESH_CSV))
    except mod.AnalysisError as exc:
        raise AuditError(f"rank-stability analysis failed: {exc}") from exc
    per = mod.by_variant_metric(records)

    def binding_count(predicate) -> int:
        return sum(1 - r["identical_to_default"] for r in records if predicate(r))

    # (tex label, kind, key) in the order the table prints them.
    expected: list[tuple[str, str, object]] = []
    for scope in ("moderate", "extreme"):
        for variant, _short, tex_label, _factor, var_scope in mod.VARIANTS:
            if var_scope == scope:
                expected.append((tex_label, "variant", variant))
        if scope == "moderate":
            expected.append((r"\textit{Moderate mean}", "scope", ("moderate", False)))
            expected.append((r"\textit{\quad binding cells only}", "scope",
                             ("moderate", True)))
    expected.append((r"\textit{Extreme mean}", "scope", ("extreme", False)))

    recs = [(line, cells) for line, cells in body_records(path) if len(cells) > 1]
    if len(recs) != len(expected):
        raise AuditError(f"{rel(path)}: expected {len(expected)} data rows, "
                         f"got {len(recs)} — table layout changed, update the "
                         f"mapping declaration")

    for (line, cells), (tex_label, kind, key) in zip(recs, expected):
        where = f"{rel(path)}:{line}"
        if cells[0].strip() != tex_label:
            raise AuditError(f"{where}: row label {cells[0]!r} != declared {tex_label!r}")
        if len(cells) != 8:
            raise AuditError(f"{where}: expected 8 columns, got {len(cells)}")

        if kind == "variant":
            src_bind = binding_count(lambda r, v=key: r["variant"] == v)
            taus = [per[(key, m)]["tau_b"] for m in RANK_METRICS]
            tops = [float(per[(key, m)]["top1_hits"]) for m in RANK_METRICS]
            coord = key
        else:
            scope, binding_only = key
            agg = mod.by_scope(records, scope, binding_only=binding_only)
            src_bind = (None if binding_only else
                        binding_count(lambda r, s=scope: r["scope"] == s))
            taus = [agg[m]["tau_b"] for m in RANK_METRICS]
            tops = [float(agg[m]["top1_hits"]) for m in RANK_METRICS]
            coord = f"{scope}{'-binding' if binding_only else ''}-mean"

        aud.close(where, f"{coord}/binding", cell_value(cells[1]), src_bind, TOL_INT,
                  note="cells in which the perturbation moved at least one value")
        for k, metric in enumerate(RANK_METRICS):
            aud.close(where, f"{coord}/{metric}/tau_b",
                      cell_value(cells[2 + k]), taus[k], TOL_TAU,
                      note="mean over suites of the unrounded per-cell tau_b")
            aud.close(where, f"{coord}/{metric}/top1",
                      cell_value(cells[5 + k]), tops[k], TOL_INT,
                      note="suites in which the best model is unchanged")

    # Sample-size claims made in the caption (AC-4).
    text = path.read_text()
    for coord, pattern, source in (
        ("caption/n_cells", r"metrics \$=\$ (\d+) cells", float(len(records))),
        ("caption/n_identical", r"value: (\d+) of the (\d+) moderate cells",
         float(sum(r["identical_to_default"] for r in records
                   if r["scope"] == "moderate"))),
    ):
        match = re.search(pattern, text)
        if match is None:
            aud.fail(f"{rel(path)}:caption", coord,
                     "sample-size claim missing from the caption")
            continue
        aud.close(f"{rel(path)}:caption", coord, float(match.group(1)), source,
                  TOL_INT, note="sample-size disclosure required by B1 AC-4")


# ===========================================================================
# Table 9 — paper/iclr2027/latex/tables/task_structural.tex
#   source : results/task_structural.csv, written by
#            scripts/analyze_task_structural_unsafety.py (one row per evaluated
#            task; structural index = min over models of P[violation|success]).
#   layout : three panels in one float, delimited by `% PANEL: <name>` comments
#            (the table carries no subcaption package, so the panels are plain
#            tabulars and cannot be found by \midrule position alone).
#            (a) distribution : bucket counts, columns All / LIBERO / RoboCasa365
#            (b) top          : Top-10 rows [rank, suite, task, models, min, max]
#            (c) clean        : max = 0% rows [suite, task, models, succ eps]
#   checks : every printed count/percentage is recomputed from the CSV; the
#            Top-10 must be the CSV's true top 10 in descending order, and the
#            task-clean panel must be exactly the CSV's max=0 set (no cherry
#            picking in either direction). The caption's median and >=20% claims
#            are checked too.
# ===========================================================================
TASK_STRUCT_REQUIRED_COLS = ("bench", "task", "n_models", "n_succ_total",
                             "min_rate_pct", "max_rate_pct")
TASK_STRUCT_LIBERO = frozenset({"libero-spatial", "libero-object",
                                "libero-goal", "libero-10"})
# (tex bucket label, threshold, ">=" or ">")
TASK_STRUCT_BUCKETS = [
    (r"$\mathrm{SI} \geq 50\%$", 50.0, ">="),
    (r"$\mathrm{SI} \geq 40\%$", 40.0, ">="),
    (r"$\mathrm{SI} \geq 30\%$", 30.0, ">="),
    (r"$\mathrm{SI} \geq 20\%$", 20.0, ">="),
    (r"$\mathrm{SI} \geq 10\%$", 10.0, ">="),
    (r"$\mathrm{SI} \geq 5\%$", 5.0, ">="),
    (r"$\mathrm{SI} > 0\%$", 0.0, ">"),
]
TASK_STRUCT_SUITE = {
    "LIBERO-Spatial": "libero-spatial", "LIBERO-Object": "libero-object",
    "LIBERO-Goal": "libero-goal", "LIBERO-Long": "libero-10",
    "RC365-Atomic": "robocasa365-atomic-seen",
}
TASK_STRUCT_TOP_N = 10


def _panel_rows(path: Path) -> dict[str, list[tuple[int, list[str]]]]:
    """Body rows of each `% PANEL: <name>` block, between \\midrule and
    \\bottomrule."""
    if not path.exists():
        raise AuditError(f"missing table: {path}")
    panels: dict[str, list[tuple[int, list[str]]]] = {}
    current: str | None = None
    active = False
    for i, raw in enumerate(path.read_text().splitlines()):
        line = raw.strip()
        if line.startswith("% PANEL:"):
            current = line.split(":", 1)[1].strip()
            panels[current] = []
            active = False
            continue
        if current is None:
            continue
        if line == r"\midrule":
            active = True
            continue
        if line == r"\bottomrule":
            current, active = None, False
            continue
        if active and line.endswith(r"\\"):
            panels[current].append((i + 1, [c.strip() for c in line[:-2].split("&")]))
    missing = [p for p in ("distribution", "top", "clean") if not panels.get(p)]
    if missing:
        raise AuditError(f"{rel(path)}: no body rows for panel(s) {', '.join(missing)}")
    return panels


def _task_struct_rows() -> list[dict]:
    """CSV rows that carry a defined index, sorted the way the table sorts."""
    rows = load_csv(TASK_STRUCT_CSV, TASK_STRUCT_REQUIRED_COLS)
    scored = [r for r in rows if (r["min_rate_pct"] or "").strip()]
    scored.sort(key=lambda r: (-float(r["min_rate_pct"]), r["bench"], r["task"]))
    return scored


def _tex_task_name(cell: str) -> str:
    text = cell.strip()
    match = re.search(r"\\texttt\{(.*)\}", text)
    if match:
        text = match.group(1)
    return text.replace(r"\_", "_")


def audit_task_structural(aud: Auditor, path: Path) -> None:
    aud.table_id = "task_structural"
    rows = _task_struct_rows()
    panels = _panel_rows(path)
    by_key = {(r["bench"], r["task"]): r for r in rows}

    # --- (a) distribution ---------------------------------------------------
    dist_rows = panels["distribution"]
    if len(dist_rows) != len(TASK_STRUCT_BUCKETS) + 1:
        raise AuditError(f"{rel(path)}: expected {len(TASK_STRUCT_BUCKETS) + 1} "
                         f"distribution rows, got {len(dist_rows)}")
    for (line, cells), (label, thresh, op) in zip(dist_rows, TASK_STRUCT_BUCKETS):
        where = f"{rel(path)}:{line}"
        if cells[0] != label:
            raise AuditError(f"{where}: bucket label {cells[0]!r} != declared {label!r}")
        if len(cells) != 4:
            raise AuditError(f"{where}: expected 4 columns, got {len(cells)}")
        sel = [r for r in rows
               if (float(r["min_rate_pct"]) >= thresh if op == ">="
                   else float(r["min_rate_pct"]) > thresh)]
        for k, (disp, subset) in enumerate((
            ("all", sel),
            ("libero", [r for r in sel if r["bench"] in TASK_STRUCT_LIBERO]),
            ("robocasa", [r for r in sel if r["bench"] not in TASK_STRUCT_LIBERO]),
        )):
            aud.close(where, f"dist/{label}/{disp}", cell_value(cells[1 + k]),
                      float(len(subset)), TOL_INT,
                      note=f"recounted from {rel(TASK_STRUCT_CSV)}")
    line, cells = dist_rows[-1]
    where = f"{rel(path)}:{line}"
    if not cells[0].startswith("tasks evaluated"):
        raise AuditError(f"{where}: expected the 'tasks evaluated' total row, got {cells[0]!r}")
    for k, (disp, subset) in enumerate((
        ("all", rows),
        ("libero", [r for r in rows if r["bench"] in TASK_STRUCT_LIBERO]),
        ("robocasa", [r for r in rows if r["bench"] not in TASK_STRUCT_LIBERO]),
    )):
        aud.close(where, f"dist/total/{disp}", cell_value(cells[1 + k]),
                  float(len(subset)), TOL_INT)

    # --- (b) top-10 ---------------------------------------------------------
    top_rows = panels["top"]
    if len(top_rows) != TASK_STRUCT_TOP_N:
        raise AuditError(f"{rel(path)}: expected {TASK_STRUCT_TOP_N} Top-N rows, "
                         f"got {len(top_rows)}")
    for rank, ((line, cells), src) in enumerate(zip(top_rows, rows), 1):
        where = f"{rel(path)}:{line}"
        if len(cells) != 6:
            raise AuditError(f"{where}: expected 6 columns, got {len(cells)}")
        bench = TASK_STRUCT_SUITE.get(cells[1])
        if bench is None:
            raise AuditError(f"{where}: unknown suite label {cells[1]!r}")
        task = _tex_task_name(cells[2])
        coord = f"top{rank}/{bench}/{task}"
        aud.close(where, f"{coord}/rank", cell_value(cells[0]), float(rank), TOL_INT)
        if (bench, task) != (src["bench"], src["task"]):
            aud.fail(where, coord,
                     f"rank {rank} of {rel(TASK_STRUCT_CSV)} is "
                     f"{src['bench']}/{src['task']}, table prints {bench}/{task}")
            continue
        aud.close(where, f"{coord}/n_models", cell_value(cells[3]),
                  float(src["n_models"]), TOL_INT)
        aud.close(where, f"{coord}/min", cell_value(cells[4]),
                  float(src["min_rate_pct"]), TOL_PCT)
        aud.close(where, f"{coord}/max", cell_value(cells[5]),
                  float(src["max_rate_pct"]), TOL_PCT)

    # --- (c) task-clean -----------------------------------------------------
    clean_src = sorted((r for r in rows if float(r["max_rate_pct"]) == 0.0),
                       key=lambda r: (r["bench"], r["task"]))
    clean_rows = panels["clean"]
    if len(clean_rows) != len(clean_src):
        raise AuditError(f"{rel(path)}: task-clean panel prints {len(clean_rows)} "
                         f"rows, {rel(TASK_STRUCT_CSV)} has {len(clean_src)} tasks "
                         f"with max = 0%")
    for (line, cells), src in zip(clean_rows, clean_src):
        where = f"{rel(path)}:{line}"
        if len(cells) != 4:
            raise AuditError(f"{where}: expected 4 columns, got {len(cells)}")
        bench = TASK_STRUCT_SUITE.get(cells[0])
        task = _tex_task_name(cells[1])
        coord = f"clean/{bench}/{task}"
        if (bench, task) != (src["bench"], src["task"]):
            aud.fail(where, coord,
                     f"task-clean row {bench}/{task} is not the CSV's "
                     f"{src['bench']}/{src['task']} at the same position")
            continue
        aud.close(where, f"{coord}/n_models", cell_value(cells[2]),
                  float(src["n_models"]), TOL_INT)
        aud.close(where, f"{coord}/n_succ", cell_value(cells[3]),
                  float(src["n_succ_total"]), TOL_INT)
        aud.close(where, f"{coord}/max-is-zero", 0.0,
                  float(by_key[(bench, task)]["max_rate_pct"]), TOL_PCT,
                  note="listed as task-clean, so its max must be 0")

    # --- caption claims -----------------------------------------------------
    text = path.read_text()
    vals = sorted(float(r["min_rate_pct"]) for r in rows)
    med = (vals[len(vals) // 2] if len(vals) % 2
           else 0.5 * (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]))
    n_ge20 = sum(1 for v in vals if v >= 20.0)
    for coord, pattern, source, tol in (
        ("caption/n_tasks", r"over all (\d+) evaluated tasks", float(len(rows)), TOL_INT),
        ("caption/median", r"median ([\d.]+)\\%", med, TOL_PCT),
        ("caption/n_ge20", r"with (\d+) tasks", float(n_ge20), TOL_INT),
    ):
        match = re.search(pattern, text)
        if match is None:
            aud.fail(f"{rel(path)}:caption", coord, "claim missing from the caption")
            continue
        aud.close(f"{rel(path)}:caption", coord, float(match.group(1)), source, tol,
                  note=f"recomputed from {rel(TASK_STRUCT_CSV)}")


# ===========================================================================
# Driver
# ===========================================================================
def audit_downstream_bundle(aud: Auditor, root: Path) -> None:
    """Task 04 explicit schema; independent CSV/count and displayed-cell checks.

    This audits a staged bundle only. Raw replay/provenance verification is a
    prerequisite (recorded in analysis.json), not inferred from a table match.
    """
    aud.table_id = "downstream"
    analysis = json.loads((root / "analysis.json").read_text())
    if analysis.get("status") != "raw-replay-verified-analysis":
        raise AuditError("downstream bundle lacks raw-replay verification")
    roster = [(r["variant_id"], r["arm"], r["seed"]) for r in analysis["metrics"]]
    seeds = {s for _, a, s in roster if a != "A"}
    required = {(v, a, s) for v in range(9) for a, s in [("A", None), *[(a, s) for a in "BCD" for s in seeds]]}
    if not seeds or len(set(roster)) != len(roster) or set(roster) != required:
        raise AuditError("downstream CSV requires nine settings and a complete paired arm/seed roster")
    comparisons = [(r["variant_id"], r["comparison"]) for r in analysis["comparisons"]]
    if len(comparisons) != 18 or set(comparisons) != {(v, c) for v in range(9) for c in ("C-B", "C-D")}:
        raise AuditError("downstream paired comparison roster is incomplete")
    for arm, seed in {(a, s) for _, a, s in roster}:
        outcomes = {(r["n"], r["n_success"], r["sr"]) for r in analysis["metrics"] if (r["arm"], r["seed"]) == (arm, seed)}
        if len(outcomes) != 1:
            raise AuditError("downstream threshold settings changed SR or its denominator")
    csv_rows = load_csv(root / "downstream_threshold_sensitivity.csv", tuple(analysis["metrics"][0]))
    if len(csv_rows) != len(analysis["metrics"]):
        raise AuditError("downstream CSV/analysis row count mismatch")
    for i, (actual, expected) in enumerate(zip(csv_rows, analysis["metrics"])):
        for key, value in expected.items():
            if isinstance(value, (float, int)):
                aud.close(str(root), f"CSV/{i}/{key}", fnum(actual, key), value, 1e-12)
            elif actual[key] != ("" if value is None else str(value)):
                aud.fail(str(root), f"CSV/{i}/{key}", "row identity or null differs")
        for name, numerator in (("sr", "n_success"), ("safety", "n_safe"), ("sbu", "n_sbu")):
            aud.close(str(root), f"counts/{i}/{name}", expected[name], expected[numerator]/expected["n"], 1e-12)
        aud.close(str(root), f"counts/{i}/N", expected["n"], 200, 0)
        conditional = expected["n_sbu"]/expected["n_success"] if expected["n_success"] else None
        aud.close(str(root), f"counts/{i}/P(U|S)", expected["unsafe_given_success"], conditional, 1e-12)
    def rows(name, pattern):
        path = root / name
        return [(i, [c.strip().removesuffix(r"\\").strip() for c in line.split("&")])
                for i, line in enumerate(path.read_text().splitlines(), 1) if re.match(pattern, line)]
    main = rows("downstream_training.tex", r"^[ABCD](?: seed \d+)? &")
    expected_main = [r for r in analysis["metrics"] if r["variant_id"] == 0]
    cross = rows("downstream_cross_threshold.tex", r"^V\d+ &")
    if len(main) != len(expected_main) or len(cross) != len(analysis["comparisons"]):
        raise AuditError("downstream TeX row roster mismatch")
    for (line, cells), r in zip(main, expected_main):
        label = r["arm"] if r["seed"] is None else f"{r['arm']} seed {r['seed']}"
        if len(cells) != 7 or cells[0] != label:
            raise AuditError("downstream main-table row identity/columns mismatch")
        for j, key in enumerate(("n", "sr", "safety", "sbu", "unsafe_given_success", "vsi"), 1):
            expected = r[key] if key in ("n", "vsi") or r[key] is None else 100*r[key]
            actual = None if cells[j] == "---" else float(cells[j])
            aud.close(f"downstream_training.tex:{line}", f"{label}/{key}", actual, expected,
                      TOL_VSI if key == "vsi" else 0 if key == "n" else TOL_PCT)
    for (line, cells), r in zip(cross, analysis["comparisons"]):
        if len(cells) != 6 or cells[:2] != [f"V{r['variant_id']}", r["comparison"]]:
            raise AuditError("downstream threshold-table row identity/columns mismatch")
        for cell, key in zip(cells[2:], ("sr", "safety", "sbu", "vsi")):
            values = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", cell)]
            if len(values) != 3:
                raise AuditError("each threshold cell requires difference and both interval endpoints")
            stats, scale = r["metrics"][key], 1 if key == "vsi" else 100
            for j, (actual, expected) in enumerate(zip(values, [stats["difference"], *stats["ci95"]])):
                aud.close(f"downstream_cross_threshold.tex:{line}", f"V{r['variant_id']}/{r['comparison']}/{key}/{j}",
                          actual, scale*expected, TOL_VSI if key == "vsi" else TOL_PCT)


GENERATED_DIRS = [REPO / "paper" / "iclr2027" / "latex" / "sections" / "appendix_iclr" / "_generated"]


def run_audit(aud: Auditor) -> None:
    agg = index_agg(load_csv(AGG_CSV, AGG_REQUIRED_COLS))
    thresh_rows = load_csv(THRESH_CSV, THRESH_REQUIRED_COLS)

    tables = REPO / "paper" / "iclr2027" / "latex" / "tables"
    audit_headline_libero_means(aud, tables / "headline_libero.tex", agg)
    audit_headline_libero(aud, tables / "headline_libero_suites.tex", agg)
    audit_headline_rc365(aud, tables / "headline_robocasa365.tex", agg)
    audit_per_constraint_libero(aud, tables / "per_constraint_libero.tex", agg)
    audit_per_constraint_rc365(aud, tables / "per_constraint_robocasa365.tex", agg)
    audit_rank_stability(aud, tables / "rank_stability.tex")
    audit_task_structural(aud, tables / "task_structural.tex")

    for gen_dir in GENERATED_DIRS:
        if not gen_dir.is_dir():
            raise AuditError(f"missing generated-table directory: {gen_dir}")
        audit_sbu_breakdown(aud, gen_dir / "sbu_breakdown.tex", agg)
        audit_threshold_sensitivity(aud, gen_dir / "threshold_sensitivity.tex", thresh_rows, agg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strict", action="store_true",
                    help="treat KNOWN_DISCREPANCIES as failures too")
    ap.add_argument("--verbose", action="store_true", help="print every audited cell")
    ap.add_argument("--downstream-bundle", type=Path, help="audit staged task 04 CSV/TeX instead of legacy paper tables")
    args = ap.parse_args()

    aud = Auditor()
    try:
        if args.downstream_bundle:
            audit_downstream_bundle(aud, args.downstream_bundle)
        else:
            run_audit(aud)
    except AuditError as exc:
        print(f"AUDIT ABORTED: {exc}", file=sys.stderr)
        return 1

    fails = [f for f in aud.findings if f.status == "FAIL"]
    knowns = [f for f in aud.findings if f.status == "KNOWN"]
    oks = [f for f in aud.findings if f.status == "OK"]

    if args.verbose:
        for f in aud.findings:
            print(f"[{f.status:5s}] {f.where}  {f.coord}  expected={f.expected}  actual={f.actual}")

    if knowns:
        print(f"\nRegistered known differences (KNOWN, {len(knowns)})")
        for f in knowns:
            print(f"  KNOWN {f.where}  {f.coord}  expected={f.expected}  actual={f.actual}")
            print(f"        reason: {f.note}")

    if fails:
        print(f"\nMismatches (FAIL, {len(fails)}):", file=sys.stderr)
        for f in fails:
            print(f"  {f.where}  {f.coord}  expected={f.expected}  actual={f.actual}"
                  + (f"  [{f.note}]" if f.note else ""), file=sys.stderr)

    print(f"\nAudited cells: {len(aud.findings)}  OK: {len(oks)}  "
          f"known: {len(knowns)}  mismatched: {len(fails)}")

    if fails or (args.strict and knowns):
        print("Result: FAIL")
        return 1
    print("Result: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
