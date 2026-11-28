"""Reward terms that fight a long-linker target (no REINVENT4 / RDKit needed)."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import steer
from chemflow.generative.reinvent.linker.steer import RewardParams


def _names(lo, hi=None, **kw):
    components, _scorers = steer.reward_plan(lo, hi, reward=RewardParams(**kw),
                                             heads_file="h.json")
    return [c["name"] for c in components]


def test_short_target_keeps_the_druglike_and_rigidity_guards():
    names = _names(4, 8)
    assert "Qed" in names and "SAScore" in names and "FragmentNumRotBond" in names


def test_long_target_drops_the_terms_that_pull_the_other_way():
    # A 20-bond linker is heavy, floppy and hard to make: QED / SA / rot-bonds all score it
    # down, and with the pose terms near zero they would be the only live signal.
    names = _names(20, 30)
    assert "FragmentNumRotBond" not in names
    assert "Qed" not in names and "SAScore" not in names
    assert names == ["FragmentEffectiveLength"]


def test_length_term_gets_full_weight_when_it_is_the_only_guide():
    components, _s = steer.reward_plan(20, 30, reward=RewardParams(), heads_file="h.json")
    assert components[0]["weight"] == 1.0
    short, _s2 = steer.reward_plan(4, 8, reward=RewardParams(), heads_file="h.json")
    guide = next(c for c in short if c["name"] == "FragmentEffectiveLength")
    assert guide["weight"] == RewardParams.length_weight < 1.0


def test_conflicts_are_reported_with_a_reason():
    notes = steer.conflicting_terms(20, RewardParams())
    assert len(notes) == 2
    assert any("rotatable bonds" in n for n in notes)
    assert any("large conjugates" in n for n in notes)


def test_no_conflict_for_a_short_target_or_no_window():
    assert steer.conflicting_terms(6, RewardParams()) == []
    assert steer.conflicting_terms(None, RewardParams()) == []


def test_threshold_is_the_documented_one():
    assert steer.conflicting_terms(steer.LONG_LINKER_BONDS - 1, RewardParams()) == []
    assert steer.conflicting_terms(steer.LONG_LINKER_BONDS, RewardParams()) != []
