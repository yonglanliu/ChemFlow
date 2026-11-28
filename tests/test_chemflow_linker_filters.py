"""Ring-count and combined linker filters (no RDKit needed)."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import modes
from chemflow.generative.reinvent.linker.results import LinkerCandidate


def _cand(i, length=5, rings=0):
    c = LinkerCandidate(index=i, protac_smiles="C", linker_smiles="*C*")
    c.scores.update({"linker_length": length, "linker_rings": rings})
    return c


def test_exactly_one_ring():
    cands = [_cand(1, rings=0), _cand(2, rings=1), _cand(3, rings=2), _cand(4, rings=1)]
    kept, removed = modes.filter_by_rings(cands, 1, 1)
    assert [c.index for c in kept] == [2, 4] and removed == 2


def test_acyclic_only():
    kept, _ = modes.filter_by_rings([_cand(1, rings=0), _cand(2, rings=1)], 0, 0)
    assert [c.index for c in kept] == [1]


def test_apply_filters_combines_and_renumbers():
    cands = [_cand(1, 4, 0), _cand(2, 6, 1), _cand(3, 20, 1), _cand(4, 7, 1)]
    out: list[str] = []
    kept = modes.apply_linker_filters(cands, min_length=5, max_length=10,
                                      min_rings=1, max_rings=1, log=out.append)
    assert [c.linker_smiles for c in kept] == ["*C*", "*C*"] and [c.index for c in kept] == [1, 2]
    assert any("linker length" in line for line in out) and any("linker rings" in line for line in out)


def test_apply_filters_keeps_everything_when_the_window_is_unreachable():
    # Throwing the batch away hides the diagnosis, so an all-removing filter is ignored and
    # the candidates are flagged instead.
    out: list[str] = []
    kept = modes.apply_linker_filters([_cand(1, rings=0), _cand(2, rings=0)],
                                      min_rings=1, max_rings=1, log=out.append)
    assert len(kept) == 2
    assert all(c.scores.get("out_of_window") for c in kept)
    text = "\n".join(out)
    assert "removed ALL 2 candidates" in text and "IGNORED" in text
    assert "coordinate frame" in text          # the usual real cause, named in the advice


def test_apply_filters_reports_what_the_model_actually_produced():
    out: list[str] = []
    modes.apply_linker_filters([_cand(1, 4), _cand(2, 6), _cand(3, 30)],
                               min_length=5, max_length=10, log=out.append)
    assert "produced: min 4, median 6, max 30" in "\n".join(out)


def test_describe_distribution_handles_missing_values():
    c = _cand(1)
    c.scores.pop("linker_length")
    assert modes.describe_distribution([c], "linker_length") == "not available"


def test_no_constraints_is_a_noop():
    cands = [_cand(1), _cand(2)]
    assert modes.apply_linker_filters(cands, log=lambda _l: None) == cands
