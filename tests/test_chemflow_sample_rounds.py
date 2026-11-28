"""Multi-round sampling: keep drawing with new seeds until the window is filled."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import designer
from chemflow.generative.reinvent.linker.designer import DesignOptions, in_window
from chemflow.generative.reinvent.linker.results import LinkerCandidate


def _cand(smiles, length):
    c = LinkerCandidate(index=1, protac_smiles=smiles, linker_smiles="*" + "C" * length + "*")
    c.scores["linker_length"] = length
    return c


def _opts(**kw):
    base = dict(reinvent_command="reinvent", prior_file="p.prior", workdir=".",
                min_length=20, max_length=30, want_in_window=3, max_rounds=5, seed=100)
    base.update(kw)
    return DesignOptions(**base)


def _patch(monkey_batches, calls):
    """Replace sampling with canned batches; record the seed used each round."""
    def fake_sample(_h1, _h2, opts, log=print):
        calls.append(opts.seed)
        return monkey_batches.pop(0) if monkey_batches else []
    designer.sample_linkers = fake_sample
    designer.score_candidates = lambda cands, models=None: None


def _restore(real_sample, real_score):
    designer.sample_linkers = real_sample
    designer.score_candidates = real_score


def test_in_window_applies_both_length_and_rings():
    opts = _opts()
    assert [c.protac_smiles for c in in_window([_cand("a", 5), _cand("b", 22)], opts)] == ["b"]


def test_keeps_drawing_until_the_target_is_met():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    calls: list = []
    try:
        _patch([[_cand("a", 5), _cand("b", 22)],          # round 1: 1 hit
                [_cand("c", 6)],                           # round 2: 0 hits
                [_cand("d", 21), _cand("e", 25)]], calls)  # round 3: 2 hits -> 3 total, stop
        out: list[str] = []
        got, seen = designer.sample_rounds(None, None, _opts(), log=out.append)
    finally:
        _restore(real_s, real_sc)
    assert [c.protac_smiles for c in got] == ["b", "d", "e"]
    assert len(seen) == 5
    assert calls == [100, 101, 102]                        # a different seed every round
    assert "Reached 3 in-window linkers after 3 round(s)" in "\n".join(out)


def test_an_unlucky_first_round_no_longer_decides_the_outcome():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    calls: list = []
    try:
        _patch([[_cand("a", 4)], [_cand("b", 23)]], calls)  # round 1 is a total miss
        got, _seen = designer.sample_rounds(None, None, _opts(want_in_window=1), log=lambda _l: None)
    finally:
        _restore(real_s, real_sc)
    assert [c.protac_smiles for c in got] == ["b"]


def test_duplicates_across_rounds_are_not_counted_twice():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    calls: list = []
    try:
        _patch([[_cand("same", 22)], [_cand("same", 22)], [_cand("other", 24)]], calls)
        got, seen = designer.sample_rounds(None, None, _opts(want_in_window=2), log=lambda _l: None)
    finally:
        _restore(real_s, real_sc)
    assert [c.protac_smiles for c in got] == ["same", "other"]
    assert len(seen) == 2
    assert [c.index for c in got] == [1, 2]                # renumbered after collection


def test_budget_runs_out_and_reports_what_it_got():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    calls: list = []
    try:
        _patch([[_cand("a", 22)], [_cand("b", 5)], [_cand("c", 5)]], calls)
        out: list[str] = []
        got, _ = designer.sample_rounds(None, None, _opts(want_in_window=9, max_rounds=3),
                                        log=out.append)
    finally:
        _restore(real_s, real_sc)
    assert len(got) == 1 and len(calls) == 3
    assert "Budget of 3 rounds used" in "\n".join(out)


def test_nothing_in_window_says_so_and_returns_everything_seen():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    calls: list = []
    try:
        _patch([[_cand("a", 4)], [_cand("b", 5)]], calls)
        out: list[str] = []
        got, seen = designer.sample_rounds(None, None, _opts(max_rounds=2), log=out.append)
    finally:
        _restore(real_s, real_sc)
    assert got == [] and len(seen) == 2
    assert "outside it" in "\n".join(out)


def test_random_seed_stays_random_every_round():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    calls: list = []
    try:
        _patch([[_cand("a", 4)], [_cand("b", 4)]], calls)
        designer.sample_rounds(None, None, _opts(seed=None, max_rounds=2), log=lambda _l: None)
    finally:
        _restore(real_s, real_sc)
    assert calls == [None, None]        # no seed set -> REINVENT draws its own each time


def test_a_failing_round_stops_cleanly_without_losing_earlier_hits():
    real_s, real_sc = designer.sample_linkers, designer.score_candidates
    try:
        def fake(_h1, _h2, opts, log=print):
            if opts.seed == 100:
                return [_cand("a", 22)]
            raise RuntimeError("reinvent exited 1")
        designer.sample_linkers = fake
        designer.score_candidates = lambda cands, models=None: None
        out: list[str] = []
        got, _ = designer.sample_rounds(None, None, _opts(want_in_window=5), log=out.append)
    finally:
        _restore(real_s, real_sc)
    assert [c.protac_smiles for c in got] == ["a"]
    assert "sampling failed" in "\n".join(out)
