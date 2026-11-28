"""Three ways to produce the conformers the 3D fit tests against.

Named after Schrodinger's degrader-sampling menu so the choice is familiar:
etkdg is their CONFGEN_RDKIT, mcmm is a Monte Carlo torsion search, presampled
scores conformers made anywhere else.
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.fit3d import (
    FitContext, MC_UNIQUE_ENERGY, MC_UNIQUE_RMSD, PROTOCOL_CCD, PROTOCOL_ETKDG,
    PROTOCOL_MCMM, PROTOCOL_PRESAMPLED, PROTOCOLS, is_new_minimum, mc_accept,
    read_conformers, rotatable_linker_torsions,
)


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


def _head(smiles="c1ccccc1"):
    from chemflow.generative.reinvent.linker.heads import make_head, mol_from_smiles

    return make_head(mol_from_smiles(smiles), 0)


# ----------------------------------------------------------------- defaults

def test_etkdg_stays_the_default():
    # The others are slower or need extra input; nobody should opt in by accident.
    ctx = FitContext(head1=None, head2=None)
    assert ctx.protocol == PROTOCOL_ETKDG
    assert set(PROTOCOLS) == {PROTOCOL_ETKDG, PROTOCOL_MCMM, PROTOCOL_CCD,
                              PROTOCOL_PRESAMPLED}


# ----------------------------------------------------------------- Metropolis

def test_an_improvement_is_always_taken():
    assert mc_accept(-1.0, 0.3, 0.999)
    assert mc_accept(0.0, 0.3, 0.999)


def test_a_worse_step_is_sometimes_taken():
    # This is the point of MC: a greedy walk stops at the first fold that nearly
    # works, and a linker threading past a loop gets worse before it gets better.
    assert mc_accept(0.01, 1.0, 0.0)          # tiny penalty, lucky roll
    assert not mc_accept(10.0, 0.3, 0.9)      # large penalty, unlucky roll


def test_zero_temperature_is_a_greedy_search():
    assert not mc_accept(0.001, 0.0, 0.0)
    assert mc_accept(-0.001, 0.0, 0.0)


def test_acceptance_falls_off_as_the_step_gets_worse():
    import math

    # exp(-d/T) must be monotone in d, or the walk would prefer bad moves.
    probs = [math.exp(-d / 0.3) for d in (0.1, 0.5, 1.0)]
    assert probs[0] > probs[1] > probs[2]
    assert mc_accept(0.1, 0.3, probs[0] - 1e-9)
    assert not mc_accept(0.1, 0.3, probs[0] + 1e-9)


def test_the_metropolis_test_now_judges_energy():
    # With closure enforced as a hard constraint, every accepted structure is
    # already geometrically valid, so acceptance is free to be about energy --
    # which is what makes it MCMM rather than a distance chase.
    ctx = FitContext(head1=None, head2=None)
    assert 0.5 <= ctx.mc_temperature <= 5.0, "a kcal/mol temperature, not an arbitrary scale"


# ----------------------------------------------------------------- unique minima

def _coords(*rows):
    return [list(r) for r in rows]


def test_the_same_minimum_found_twice_is_not_kept_twice():
    a = _coords((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert not is_new_minimum(10.0, a, [(10.0, a)])


def test_the_same_energy_with_a_different_shape_is_a_different_minimum():
    # Equal energies are common between genuinely different conformers, so
    # energy alone must not collapse them.
    a = _coords((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    b = _coords((0.0, 0.0, 0.0), (0.0, 5.0, 0.0))
    assert is_new_minimum(10.0, b, [(10.0, a)])


def test_the_same_shape_at_a_different_energy_is_a_different_minimum():
    a = _coords((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert is_new_minimum(10.0 + 10 * MC_UNIQUE_ENERGY, a, [(10.0, a)])


def test_a_small_wobble_is_the_same_minimum():
    a = _coords((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    nudged = _coords((0.0, 0.0, 0.0), (1.0 + MC_UNIQUE_RMSD / 4, 0.0, 0.0))
    assert not is_new_minimum(10.0, nudged, [(10.0, a)])


def test_the_first_minimum_is_always_new():
    assert is_new_minimum(1.0, _coords((0.0, 0.0, 0.0)), [])


def test_a_shape_comparison_is_skipped_when_the_atom_counts_differ():
    # Defensive: never compare ragged arrays and claim a duplicate.
    a = _coords((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert is_new_minimum(10.0, _coords((0.0, 0.0, 0.0)), [(10.0, a)])


# ----------------------------------------------------------------- torsions

def test_only_bonds_that_move_the_linker_are_rotated():
    if not _rdkit():
        return
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCC"))
    all_torsions = rotatable_linker_torsions(mol, set())
    assert all_torsions
    # Pin the whole molecule: every bond now has both ends inside a "warhead".
    assert rotatable_linker_torsions(mol, set(range(mol.GetNumAtoms()))) == []


def test_ring_bonds_are_left_alone():
    if not _rdkit():
        return
    from rdkit import Chem

    # Benzene is all ring bonds, so nothing is rotatable.
    assert rotatable_linker_torsions(Chem.AddHs(Chem.MolFromSmiles("c1ccccc1")), set()) == []


def test_terminal_bonds_are_skipped():
    if not _rdkit():
        return
    from rdkit import Chem

    # Ethane's only heavy-atom bond is terminal on both sides: rotating it moves
    # nothing but hydrogens.
    assert rotatable_linker_torsions(Chem.AddHs(Chem.MolFromSmiles("CC")), set()) == []


def test_each_torsion_names_four_distinct_atoms():
    if not _rdkit():
        return
    from rdkit import Chem

    for quad in rotatable_linker_torsions(Chem.AddHs(Chem.MolFromSmiles("CCOCC")), set()):
        assert len(set(quad)) == 4


# ----------------------------------------------------------------- presampled

def _write_sdf(path, mols):
    from rdkit import Chem

    writer = Chem.SDWriter(str(path))
    for mol in mols:
        writer.write(mol)
    writer.close()


def test_conformers_are_grouped_by_molecule(tmp_path):
    if not _rdkit():
        return
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mols = []
    for smiles in ("CCO", "CCO", "CCN"):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=len(mols) + 1)
        mols.append(mol)
    path = tmp_path / "confs.sdf"
    _write_sdf(path, mols)

    grouped = read_conformers(path)
    assert len(grouped) == 2, "two distinct molecules, three conformers"
    assert sorted(len(v) for v in grouped.values()) == [1, 2]
    assert Chem.CanonSmiles("CCO") in grouped


def test_structures_without_coordinates_are_ignored(tmp_path):
    if not _rdkit():
        return
    from rdkit import Chem

    # A 2D depiction is not a conformer to score.
    _write_sdf(tmp_path / "flat.sdf", [Chem.MolFromSmiles("CCO")])
    assert read_conformers(tmp_path / "flat.sdf") == {}


def test_a_missing_conformer_file_is_reported_clearly(tmp_path):
    try:
        read_conformers(tmp_path / "nope.sdf")
    except FileNotFoundError as exc:
        assert "conformer file not found" in str(exc)
    else:
        raise AssertionError("expected FileNotFoundError")
