"""Design modes (PROTAC vs bitopic) and pose-gap geometry for the linker designer."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import modes
from chemflow.generative.reinvent.linker.results import LinkerCandidate


def _cand(i, length):
    c = LinkerCandidate(index=i, protac_smiles="C", linker_smiles="*C*")
    if length is not None:
        c.scores["linker_length"] = length
    return c


def test_gap_is_euclidean_and_needs_both_poses():
    assert modes.attachment_gap((0, 0, 0), (3, 4, 0)) == 5.0
    assert modes.attachment_gap(None, (1, 1, 1)) is None


def test_length_window_spans_the_gap_and_widens_with_it():
    # 12 A: fewest = ceil(12/1.5)=8 bonds between attachment atoms, most = ceil(12/0.9)=14;
    # linker_length excludes the two bonds to the attachment atoms -> 6..12.
    assert modes.suggest_length_window(12.0, reach_folded=0.9) == (6, 12)
    assert modes.suggest_length_window(3.0, reach_folded=0.9) == (0, 2)      # never negative
    w_small = modes.suggest_length_window(6.0)
    w_big = modes.suggest_length_window(24.0)
    assert (w_big[1] - w_big[0]) > (w_small[1] - w_small[0])                 # width scales with gap
    # folded == extended collapses to the single fully-extended length
    lo, hi = modes.suggest_length_window(15.0, reach_folded=1.5, reach_extended=1.5)
    assert lo == hi == 8
    try:
        modes.suggest_length_window(10.0, reach_folded=2.0, reach_extended=1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("folded reach above extended reach must be rejected")


def test_the_two_modes_share_their_geometry_numbers():
    # They are the same geometric problem; differing numbers were invented, not measured.
    for field in ("n_confs", "n_reference_confs", "pose_tolerance", "reach_folded",
                  "auto_length"):
        assert getattr(modes.PROTAC, field) == getattr(modes.BITOPIC, field), field


def test_the_same_gap_gives_the_same_window_in_both_modes():
    assert (modes.suggest_length_window(22.7, modes.PROTAC.reach_folded)
            == modes.suggest_length_window(22.7, modes.BITOPIC.reach_folded))


def test_the_modes_still_differ_in_what_they_tell_the_user():
    # The one real difference is whether a shared coordinate frame can be assumed.
    assert "ternary-complex" in modes.PROTAC.description
    assert "same receptor" in modes.BITOPIC.description


def test_filter_by_length_keeps_unknown_lengths():
    cands = [_cand(1, 2), _cand(2, 6), _cand(3, 15), _cand(4, None)]
    kept, removed = modes.filter_by_length(cands, 4, 10)
    assert [c.index for c in kept] == [2, 4] and removed == 2
    kept, removed = modes.filter_by_length(cands, None, None)
    assert len(kept) == 4 and removed == 0
    kept, _ = modes.filter_by_length(cands, None, 5)
    assert [c.index for c in kept] == [1, 4]


def test_describe_gap_warns_on_implausible_distance():
    far = modes.describe_gap(85.0, modes.BITOPIC)
    assert "different coordinate frames" in far
    ok = modes.describe_gap(10.0, modes.BITOPIC)
    assert "10.0 A apart" in ok and "different coordinate frames" not in ok
    assert "unknown" in modes.describe_gap(None, modes.BITOPIC)
