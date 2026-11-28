"""Molecules that already contain a linker state their own attachment atoms.

Asking the user for --atom1/--atom2 on the --molecules path is asking for
something the input already contains: every molecule has both warheads bonded to
a linker, and those bonds are the answer.
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.designer import (
    infer_attachment_atoms, substitutable_atoms,
)


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


def _heads():
    """Two warhead molecules with no attachment point chosen yet."""
    from chemflow.generative.reinvent.linker.heads import mol_from_smiles

    return mol_from_smiles("c1ccccc1"), mol_from_smiles("c1ccncc1")


def _built(linker="*CCOCC*"):
    """An assembled molecule, and the atoms it was built from."""
    from chemflow.generative.reinvent.linker.heads import make_head
    from chemflow.generative.reinvent.linker.library import assemble_protac

    mol1, mol2 = _heads()
    head1 = make_head(mol1, 0, name="head1")
    head2 = make_head(mol2, 0, name="head2")
    return assemble_protac(head1.smiles, head2.smiles, linker)


def test_only_atoms_with_a_hydrogen_are_candidates():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.heads import mol_from_smiles

    # The central carbon of neopentane has no H, so nothing can attach there.
    idx = substitutable_atoms(mol_from_smiles("CC(C)(C)C"))
    assert 1 not in idx and len(idx) == 4


def test_the_attachment_atoms_are_read_off_the_molecules():
    if not _rdkit():
        return
    mol1, mol2 = _heads()
    out: list[str] = []
    atom1, atom2 = infer_attachment_atoms(mol1, mol2, [(_built(), "m1")], log=out.append)
    # Benzene and pyridine are symmetric at the matched position, so any agreed
    # atom is correct; what matters is that a head is buildable there.
    assert atom1 in substitutable_atoms(mol1)
    assert atom2 in substitutable_atoms(mol2)
    assert "read from the molecules themselves" in "\n".join(out)


def test_the_recovered_atoms_rebuild_the_same_molecule():
    if not _rdkit():
        return
    from rdkit import Chem

    from chemflow.generative.reinvent.linker.designer import extract_linker_smiles
    from chemflow.generative.reinvent.linker.heads import make_head
    from chemflow.generative.reinvent.linker.library import assemble_protac

    mol1, mol2 = _heads()
    target = _built()
    atom1, atom2 = infer_attachment_atoms(mol1, mol2, [(target, "m1")], log=lambda _s: None)
    head1 = make_head(mol1, atom1, name="head1")
    head2 = make_head(mol2, atom2, name="head2")
    linker = extract_linker_smiles(target, head1, head2)
    assert linker is not None
    assert Chem.CanonSmiles(assemble_protac(head1.smiles, head2.smiles, linker)) \
        == Chem.CanonSmiles(target)


def test_symmetry_is_reported_rather_than_hidden():
    if not _rdkit():
        return
    mol1, mol2 = _heads()
    out: list[str] = []
    infer_attachment_atoms(mol1, mol2, [(_built(), "m1")], log=out.append)
    text = "\n".join(out)
    # Benzene's six carbons are equivalent, so several atoms match.
    assert "symmetry" in text


def test_molecules_without_the_warheads_are_refused_not_guessed():
    if not _rdkit():
        return
    mol1, mol2 = _heads()
    try:
        infer_attachment_atoms(mol1, mol2, [("CCOCC", "nope")], log=lambda _s: None)
    except ValueError as exc:
        assert "--atom1/--atom2 explicitly" in str(exc)
    else:
        raise AssertionError("expected a refusal when no molecule contains both warheads")


def test_unparseable_entries_are_skipped_not_fatal():
    if not _rdkit():
        return
    mol1, mol2 = _heads()
    atom1, _atom2 = infer_attachment_atoms(
        mol1, mol2, [("not a smiles", "bad"), (_built(), "good")], log=lambda _s: None)
    assert atom1 in substitutable_atoms(mol1)


def test_one_odd_molecule_cannot_decide_it():
    if not _rdkit():
        return
    # A molecule missing a warhead contributes nothing; the agreed set comes from
    # the ones that do contain both.
    mol1, mol2 = _heads()
    entries = [(_built("*CCC*"), "a"), ("CCO", "junk"), (_built("*CCOCC*"), "b")]
    atom1, atom2 = infer_attachment_atoms(mol1, mol2, entries, log=lambda _s: None)
    assert atom1 in substitutable_atoms(mol1) and atom2 in substitutable_atoms(mol2)


def test_the_probe_limit_is_respected():
    if not _rdkit():
        return
    mol1, mol2 = _heads()
    seen: list[str] = []
    entries = [(_built(), f"m{i}") for i in range(20)]
    infer_attachment_atoms(mol1, mol2, entries, probe=3, log=seen.append)
    assert "across 3 molecule(s)" in "\n".join(seen)
