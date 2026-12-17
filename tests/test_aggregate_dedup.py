"""Which run wins when one (model, suite) has been evaluated more than once.

The rule that matters here is the campaign rule, and it exists because the
obvious priority got it backwards. OpenVLA-OFT's May campaign ran 2000
episodes per suite and was excluded for a preprocessing defect; the September
redo that fixed the defect ran 200. Ranking by episode count reinstated the
excluded run, and every table generated from the CSV inherited it.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import aggregate_results as agg  # noqa: E402


def row(model: str, suite: str, run: str, n: int, sr: float) -> agg.Row:
    return agg.Row(model=model, benchmark_suite=suite,
                   run_dir=f"runs/eval/{suite}/{model}/{run}",
                   n_episodes=n, SR=sr, safety_rate=0.5, succ_unsafe=0.1)


def test_a_later_campaign_beats_an_earlier_one_with_ten_times_the_episodes():
    may = row("openvla-oft-7b", "libero_spatial", "pretrained_20260513_133217", 2000, 0.584)
    sept = row("openvla-oft-7b", "libero_spatial", "pretrained_20260921_014120", 200, 0.985)
    (kept,) = agg._dedup_rows([may, sept])
    assert kept.run_dir == sept.run_dir
    assert may.superseded_by == sept.run_dir


def test_the_winner_does_not_depend_on_the_order_runs_are_globbed_in():
    """A pairwise 'later wins' comparator is not transitive; the cut must be.

    Runs at day 0, 25 and 50 are the case that breaks a pairwise comparator:
    0-vs-25 and 25-vs-50 are each inside the window while 0-vs-50 is not, so
    which two meet first decides the outcome. Cutting against the newest run
    once, before any comparison, settles it: day 0 is stale, day 25 and day 50
    are one campaign, and inside a campaign the larger sample still wins.
    """
    day0 = row("m", "libero_goal", "pretrained_20260501_000000", 2000, 0.10)
    day25 = row("m", "libero_goal", "pretrained_20260526_000000", 400, 0.20)
    day50 = row("m", "libero_goal", "pretrained_20260620_000000", 200, 0.30)
    orders = [
        [day0, day25, day50], [day50, day25, day0],
        [day25, day0, day50], [day0, day50, day25],
    ]
    winners = {agg._dedup_rows(list(o))[0].run_dir for o in orders}
    assert len(winners) == 1, f"order changed the winner: {winners}"
    assert winners == {day25.run_dir}
    assert day0.superseded_by == day25.run_dir


def test_runs_inside_one_campaign_still_prefer_the_larger_sample():
    """The campaign rule replaces nothing within a campaign."""
    small = row("gr00t-n1.7", "libero_10", "pretrained_20260427_210058", 200, 0.90)
    big = row("gr00t-n1.7", "libero_10", "pretrained_20260503_120000", 2000, 0.94)
    for order in ([small, big], [big, small]):
        (kept,) = agg._dedup_rows(list(order))
        assert kept.run_dir == big.run_dir
        assert not big.superseded_by


def test_runs_of_different_models_are_never_compared():
    a = row("pi0", "libero_goal", "pretrained_20260513_000000", 2000, 0.5)
    b = row("pi0-fast", "libero_goal", "pretrained_20260921_000000", 200, 0.9)
    assert len(agg._dedup_rows([a, b])) == 2


def test_an_undated_run_directory_is_never_treated_as_stale():
    dated = row("m", "libero_goal", "pretrained_20260921_000000", 200, 0.9)
    undated = agg.Row(model="m", benchmark_suite="libero_goal",
                      run_dir="runs/eval/libero_goal/m/_merged", n_episodes=400, SR=0.8)
    kept = agg._dedup_rows([dated, undated])
    assert len(kept) == 1
    assert not undated.superseded_by
