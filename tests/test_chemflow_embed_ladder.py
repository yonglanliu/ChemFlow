"""Constrained embedding: sparse anchors, the loosening ladder, and honest failure messages."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import fit3d as F
from chemflow.generative.reinvent.linker.designer import summarize_fit
from chemflow.generative.reinvent.linker.results import LinkerCandidate


class P:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class Ctx:
    n_confs, seed, n_threads, embed_attempts = 10, 7, 1, 0


def _line(n, start=0):
    """A warhead's pose map. ``start`` keeps the two warheads' atom indices disjoint."""
    return {start + i: P(float(i), 0.0, 0.0) for i in range(n)}


def _cand(i, **scores):
    c = LinkerCandidate(index=i, protac_smiles="C", linker_smiles="*C*")
    c.scores.update(scores)
    return c


# ----------------------------------------------------------------- anchors


def test_anchors_are_spread_not_just_the_first_few():
    picked = sorted(F._spread_anchors(_line(10), 3))
    assert picked[0] == 0 and picked[-1] == 9      # the extremes, not 0,1,2
    assert len(picked) == 3


def test_anchors_never_exceed_what_is_available():
    assert len(F._spread_anchors(_line(3), 6)) == 3
    assert F._spread_anchors({}, 4) == {}


# ----------------------------------------------------------------- the ladder


def test_full_pin_is_tried_first_and_used_when_it_works():
    tried = []
    real = F._embed_attempt
    try:
        F._embed_attempt = lambda mol, cmap, ctx: tried.append(len(cmap)) or [0, 1]
        ids, pinned = F._embed_constrained(None, _line(40), _line(40, 100), Ctx())
    finally:
        F._embed_attempt = real
    assert ids == [0, 1] and pinned == 80
    assert tried == [80]                            # no need to loosen


def test_it_loosens_when_the_full_pin_returns_nothing():
    # This is the rapamycin case: ~130 pinned atoms, bounds smoothing fails, zero conformers.
    tried = []
    real = F._embed_attempt
    try:
        def attempt(mol, cmap, ctx):
            tried.append(len(cmap))
            return [1] if len(cmap) <= 12 else []   # only the sparse maps succeed
        F._embed_attempt = attempt
        ids, pinned = F._embed_constrained(None, _line(60), _line(60, 100), Ctx())
    finally:
        F._embed_attempt = real
    assert ids == [1] and pinned == 12
    assert tried == [120, 12]                       # all atoms, then 6+6 anchors


def test_it_falls_all_the_way_to_minimal_anchors():
    real = F._embed_attempt
    try:
        F._embed_attempt = lambda mol, cmap, ctx: [1] if len(cmap) == 6 else []
        ids, pinned = F._embed_constrained(None, _line(60), _line(60, 100), Ctx())
    finally:
        F._embed_attempt = real
    assert ids == [1] and pinned == 6               # 3+3


def test_total_failure_reports_empty_rather_than_raising():
    real = F._embed_attempt
    try:
        F._embed_attempt = lambda mol, cmap, ctx: []
        ids, pinned = F._embed_constrained(None, _line(60), _line(60, 100), Ctx())
    finally:
        F._embed_attempt = real
    assert ids == [] and pinned > 0


def test_small_warheads_do_not_retry_the_same_map_three_times():
    tried = []
    real = F._embed_attempt
    try:
        F._embed_attempt = lambda mol, cmap, ctx: tried.append(len(cmap)) or []
        F._embed_constrained(None, _line(2), _line(2, 100), Ctx())
    finally:
        F._embed_attempt = real
    assert tried == [4]                             # every ladder rung is the same tiny map


def test_an_embedding_exception_is_not_fatal():
    real_mod = F.AllChem if hasattr(F, "AllChem") else None
    assert F._embed_attempt(None, {}, Ctx()) == []  # no RDKit mol -> caught, empty list


# ----------------------------------------------------------------- messaging


def test_embedding_failure_is_not_reported_as_too_short():
    # The wording has changed once already; an older run's CSV must still be read
    # correctly, so the match is case-insensitive and anchored on one constant.
    from chemflow.generative.reinvent.linker import fit3d

    for phrase in ("could not build ANY 3D conformer", fit3d.EMBED_FAILURE_NOTE):
        note = (f"RDKit {phrase} with both warheads pinned "
                "(151 atoms, 130 pinned). This is an embedding failure, not a verdict "
                "on the linker")
        sub = [_cand(i, fit_status="no pose", fit_note=note) for i in range(5)]
        out: list[str] = []
        summarize_fit(sub, out.append)
        text = "\n".join(out)
        assert "EMBEDDING step" in text, phrase
        assert "too short to span" not in text, phrase    # the old, wrong verdict
        assert "says nothing about whether" in text, phrase


def test_a_genuine_reach_failure_still_blames_the_length():
    note = "linker too short: 7 bonds reach at most 12.2 A but your attachment atoms are 22.7 A apart"
    sub = [_cand(i, fit_status="no pose", fit_note=note) for i in range(5)]
    out: list[str] = []
    summarize_fit(sub, out.append)
    assert "too short to span" in "\n".join(out)
