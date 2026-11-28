"""Choosing the attachment atom: it has to depend on the protein, not just the ligand.

A position that is open in isolation can point straight into the receptor. If we
pick it, every 3D fit fails and the failure reads like "the linker is too short",
which sends you off raising the length window instead of moving the exit vector.
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.exits import (
    CROWDED, ExitCandidate, OPEN_ENOUGH, _score, format_table,
)


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------- scoring

def test_a_blocked_exit_vector_cannot_be_rescued_by_good_aim():
    blocked = _score(clearance=0.5, cos_aim=1.0)       # aimed perfectly, but walled in
    open_but_sideways = _score(clearance=OPEN_ENOUGH, cos_aim=0.0)
    assert blocked < open_but_sideways


def test_pointing_away_from_the_partner_scores_below_pointing_at_it():
    assert _score(5.0, -0.9) < _score(5.0, 0.0) < _score(5.0, 0.9)


def test_unknown_terms_are_neutral_not_penalised():
    # No protein and no partner means we know nothing, so the atom must not be
    # ranked below one we were able to measure and found mediocre.
    assert _score(None, None) == 1.0
    assert _score(None, None) > _score(1.0, 1.0)


def test_clearance_past_the_open_threshold_stops_helping():
    assert _score(OPEN_ENOUGH, 1.0) == _score(OPEN_ENOUGH * 4, 1.0)


def test_crowded_and_backwards_flags_follow_the_threshold():
    assert ExitCandidate(0, "C", 1, clearance=CROWDED - 0.1).crowded
    assert not ExitCandidate(0, "C", 1, clearance=CROWDED).crowded
    assert not ExitCandidate(0, "C", 1, clearance=None).crowded      # unknown is not crowded
    assert ExitCandidate(0, "C", 1, cos_aim=-0.01).backwards
    assert not ExitCandidate(0, "C", 1, cos_aim=None).backwards


# ----------------------------------------------------------------- presentation

def test_the_table_says_when_nothing_was_measured():
    cands = [ExitCandidate(3, "N", 1), ExitCandidate(5, "C", 2)]
    text = format_table(cands, "head1")
    assert "not ranked" in text and "   -  " in text


def test_the_table_truncates_but_says_so():
    cands = [ExitCandidate(i, "C", 1, clearance=4.0) for i in range(40)]
    assert "... 25 more" in format_table(cands, "head1", limit=15)
    assert "more" not in format_table(cands, "head1", limit=0)


# ----------------------------------------------------------------- geometry

def _ethanol_with_pose():
    """Ethanol with a real conformer, so exit rays exist."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=0xC0FFEE)
    return mol


def test_rays_exist_for_substitutable_atoms_only():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.exits import exit_rays

    rays = exit_rays(_ethanol_with_pose())
    assert rays, "ethanol has hydrogens, so it has exit vectors"
    assert all(len(v) == 2 for v in rays.values())


def test_a_wall_of_protein_on_one_side_moves_the_ranking():
    if not _rdkit():
        return
    import numpy as np

    from chemflow.generative.reinvent.linker.exits import exit_rays, rank_exits

    mol = _ethanol_with_pose()
    rays = exit_rays(mol)
    victim = sorted(rays)[0]
    origin, direction = rays[victim]

    # Put protein atoms right on this atom's exit ray and nowhere else.
    wall = np.array([origin + direction * d for d in (1.0, 1.5, 2.0)])
    ranked = {c.atom: c for c in rank_exits(mol, protein_xyz=wall)}
    assert ranked[victim].crowded
    assert "CROWDED" in ranked[victim].note
    # It must not come out on top against atoms that are in the open.
    assert rank_exits(mol, protein_xyz=wall)[0].atom != victim


def test_no_protein_leaves_clearance_unmeasured_rather_than_guessed():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.exits import rank_exits

    assert all(c.clearance is None for c in rank_exits(_ethanol_with_pose()))


def test_suggest_pair_aims_the_two_heads_at_each_other():
    if not _rdkit():
        return
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from chemflow.generative.reinvent.linker.exits import exit_rays, suggest_pair

    def posed(smiles, shift):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=0xBEEF)
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (p.x + shift, p.y, p.z))
        return mol

    head1, head2 = posed("c1ccccc1C", 0.0), posed("c1ccncc1C", 12.0)
    pick = suggest_pair(head1, head2)
    assert pick is not None
    o1, d1 = exit_rays(head1)[pick.atom1]
    o2, d2 = exit_rays(head2)[pick.atom2]
    gap = o2 - o1
    unit = gap / np.linalg.norm(gap)
    # Both chosen exit vectors should face the other head, not away from it.
    assert float(np.dot(d1, unit)) > 0
    assert float(np.dot(d2, -unit)) > 0
    assert pick.span is not None and pick.span > 0


def test_suggestion_always_carries_its_caveats():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.exits import suggest_pair

    pick = suggest_pair(_ethanol_with_pose(), _ethanol_with_pose())
    joined = " ".join(pick.notes)
    assert "no protein given" in joined          # we did not check clearance
    assert "synthetically reachable" in joined   # geometry is not chemistry


def test_a_head_with_no_free_hydrogen_yields_no_suggestion():
    if not _rdkit():
        return
    from rdkit import Chem

    from chemflow.generative.reinvent.linker.exits import suggest_pair

    # Hexachlorobenzene has no H to replace anywhere.
    blocked = Chem.AddHs(Chem.MolFromSmiles("c1(Cl)c(Cl)c(Cl)c(Cl)c(Cl)c1Cl"))
    assert suggest_pair(blocked, _ethanol_with_pose()) is None


# ----------------------------------------------------------------- pinning

def test_a_pinned_atom_is_returned_unchanged():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.exits import rank_exits, suggest_pair

    head1, head2 = _ethanol_with_pose(), _ethanol_with_pose()
    worst = rank_exits(head1, partner_xyz=None)[-1].atom
    pick = suggest_pair(head1, head2, fix1=worst)
    assert pick.atom1 == worst, "an atom the user chose must not be silently improved"


def test_pinning_one_head_changes_what_is_suggested_for_the_other():
    if not _rdkit():
        return
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from chemflow.generative.reinvent.linker.exits import exit_rays, suggest_pair

    def posed(smiles, shift):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=0xBEEF)
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, (p.x + shift, p.y, p.z))
        return mol

    head1, head2 = posed("CCCCCCCC", 0.0), posed("CCCCCCCC", 14.0)
    rays1 = exit_rays(head1)
    # Pin the atom at each extreme of head1 in turn; head2 should aim at whichever
    # one is held, so the two runs must not agree by construction.
    ends = sorted(rays1, key=lambda a: rays1[a][0][0])
    near, far = ends[0], ends[-1]
    pick_near = suggest_pair(head1, head2, fix1=near)
    pick_far = suggest_pair(head1, head2, fix1=far)
    assert pick_near.atom1 == near and pick_far.atom1 == far
    # The spans must differ: head2's choice was made against a different anchor.
    assert pick_near.span is not None and pick_far.span is not None
    assert not np.isclose(pick_near.span, pick_far.span)


def test_pinning_both_atoms_just_scores_that_pair():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.exits import rank_exits, suggest_pair

    head1, head2 = _ethanol_with_pose(), _ethanol_with_pose()
    a1 = rank_exits(head1)[-1].atom
    a2 = rank_exits(head2)[-1].atom
    pick = suggest_pair(head1, head2, fix1=a1, fix2=a2)
    assert (pick.atom1, pick.atom2) == (a1, a2)


def test_pinning_an_atom_with_no_hydrogen_is_carried_through_not_swapped():
    if not _rdkit():
        return
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from chemflow.generative.reinvent.linker.exits import suggest_pair

    mol = Chem.AddHs(Chem.MolFromSmiles("CC(C)(C)C"))   # the central C has no H
    AllChem.EmbedMolecule(mol, randomSeed=1)
    quaternary = next(a.GetIdx() for a in mol.GetAtoms()
                      if a.GetSymbol() == "C"
                      and not any(n.GetAtomicNum() == 1 for n in a.GetNeighbors()))
    pick = suggest_pair(mol, _ethanol_with_pose(), fix1=quaternary)
    assert pick.atom1 == quaternary
    assert "not substitutable" in pick.head1.note
