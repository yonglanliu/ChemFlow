"""Is the linker long enough? Answer it from the run, not from a bound.

The hard reach check only rejects linkers that are provably too short when fully
extended, which no real chain is. A 15-bond linker nominally reaches 28 A and so
passes, then fails every closure. What actually settles it is where in the
length range closures start succeeding.
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.designer import (
    length_vs_fit, report_length_vs_fit,
)
from chemflow.generative.reinvent.linker.results import LinkerCandidate


def _cand(length, status):
    c = LinkerCandidate(index=1, protac_smiles="C", linker_smiles="*C*", warheads="")
    c.scores["linker_length"] = length
    c.scores["fit_status"] = status
    return c


def _lines(cands):
    out: list[str] = []
    report_length_vs_fit(cands, out.append)
    return "\n".join(out)


# ----------------------------------------------------------------- tallying

def test_closures_are_counted_per_length():
    cands = [_cand(10, "no pose"), _cand(10, "clash-free"),
             _cand(20, "clash-free"), _cand(20, "clashes")]
    # "clashes" still means the linker closed: it reached both poses and then
    # bumped the protein, which is a different complaint entirely.
    assert length_vs_fit(cands) == [(10, 1, 2), (20, 2, 2)]


def test_rows_come_back_sorted_by_length():
    cands = [_cand(30, "clash-free"), _cand(10, "no pose"), _cand(20, "clash-free")]
    assert [row[0] for row in length_vs_fit(cands)] == [10, 20, 30]


def test_molecules_that_were_never_fitted_are_excluded():
    # Counting a linker nobody tried as a failure would invent a length trend.
    cands = [_cand(10, "not fitted"), _cand(10, "not evaluated"), _cand(10, "clash-free")]
    assert length_vs_fit(cands) == [(10, 1, 1)]


def test_a_candidate_without_a_length_is_skipped():
    c = LinkerCandidate(index=1, protac_smiles="C", linker_smiles="*C*", warheads="")
    c.scores["fit_status"] = "clash-free"
    assert length_vs_fit([c]) == []


def test_near_misses_and_salvage_count_as_not_closed():
    cands = [_cand(10, "near miss"), _cand(10, "unconstrained")]
    assert length_vs_fit(cands) == [(10, 0, 2)]


# ----------------------------------------------------------------- the verdict

def test_a_clean_break_is_called_a_length_problem():
    cands = ([_cand(8, "no pose") for _ in range(3)]
             + [_cand(12, "no pose") for _ in range(3)]
             + [_cand(20, "clash-free") for _ in range(3)])
    text = _lines(cands)
    assert "LENGTH problem" in text
    assert "20 bonds or more" in text


def test_scattered_failures_are_not_blamed_on_length():
    # Short ones succeed and long ones fail: whatever is wrong, it is not reach.
    cands = [_cand(8, "clash-free"), _cand(12, "no pose"),
             _cand(20, "clash-free"), _cand(24, "no pose")]
    text = _lines(cands)
    assert "LENGTH problem" not in text
    assert "not the only thing" in text


def test_nothing_is_claimed_from_a_single_length():
    assert _lines([_cand(10, "no pose"), _cand(10, "no pose")]) == ""


def test_the_table_shows_the_counts_it_reasoned_from():
    text = _lines([_cand(8, "no pose"), _cand(20, "clash-free")])
    assert "8: 0/1" in text and "20: 1/1" in text


def test_total_failure_across_lengths_makes_no_length_claim():
    # Nothing closed anywhere, so there is no threshold to report.
    text = _lines([_cand(8, "no pose"), _cand(20, "no pose")])
    assert "LENGTH problem" not in text and "bonds upward" not in text
