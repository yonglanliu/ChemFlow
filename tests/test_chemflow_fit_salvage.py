"""A fit that writes no structure at all leaves nothing to look at.

Three different things can go wrong after the warheads are pinned, and each one
used to collapse into "no pose". They need opposite responses -- move the exit
vector, lengthen the linker, or fight the embedder -- so they are kept apart,
and every one of them that *can* produce coordinates in the protein frame does.
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.fit3d import (
    FitResult, STATUS_CLASH, STATUS_CLEAR, STATUS_ERROR, STATUS_NEAR_MISS,
    STATUS_NO_POSE, STATUS_NOT_A_FIT, STATUS_UNCONSTRAINED, fit_status,
)


def test_a_clean_fit_and_a_clashing_one_are_told_apart():
    assert fit_status(FitResult(True, n_embedded=5)) == STATUS_CLEAR
    assert fit_status(FitResult(False, n_embedded=5)) == STATUS_CLASH


def test_an_unevaluated_molecule_is_not_reported_as_a_failure():
    assert fit_status(FitResult(None)) == STATUS_ERROR


def test_nothing_built_at_all_is_still_no_pose():
    assert fit_status(FitResult(False, n_embedded=0)) == STATUS_NO_POSE


def test_a_near_miss_is_not_called_no_pose():
    # It has coordinates in the protein frame; calling it "no pose" hides a file
    # that is sitting right there and is often the most informative output.
    result = FitResult(False, n_embedded=0, molblock="...", pose_rmsd=1.8,
                       status=STATUS_NEAR_MISS)
    assert fit_status(result) == STATUS_NEAR_MISS


def test_a_free_conformer_is_labelled_as_such():
    result = FitResult(False, n_embedded=0, molblock="...", pose_rmsd=6.2,
                       status=STATUS_UNCONSTRAINED)
    assert fit_status(result) == STATUS_UNCONSTRAINED


def test_the_two_salvage_statuses_are_marked_as_not_fits():
    # Anything downstream that ranks or filters poses must be able to exclude
    # these without knowing their names individually.
    assert STATUS_NEAR_MISS in STATUS_NOT_A_FIT
    assert STATUS_UNCONSTRAINED in STATUS_NOT_A_FIT
    assert STATUS_CLEAR not in STATUS_NOT_A_FIT
    assert STATUS_CLASH not in STATUS_NOT_A_FIT


def test_an_explicit_status_wins_over_the_derived_one():
    # ok=True would otherwise say "clash-free"; the explicit label is the truth.
    assert fit_status(FitResult(True, n_embedded=3, status="custom")) == "custom"


def test_statuses_are_all_distinct():
    names = [STATUS_CLEAR, STATUS_CLASH, STATUS_NO_POSE, STATUS_NEAR_MISS,
             STATUS_UNCONSTRAINED, STATUS_ERROR]
    assert len(set(names)) == len(names)


def test_a_result_carries_its_rmsd_alongside_its_structure():
    # Writing coordinates without saying how far off they are would present a
    # salvaged conformer as a pose.
    for status in STATUS_NOT_A_FIT:
        result = FitResult(False, n_embedded=0, molblock="...", pose_rmsd=3.3, status=status)
        assert result.molblock and result.pose_rmsd is not None
