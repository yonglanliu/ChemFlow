"""Scoring molecules you already have: reading them, and recovering each linker."""

from __future__ import annotations

from chemflow.generative.reinvent.linker.designer import (
    candidates_from_smiles, extract_linker_smiles, read_smiles_file,
)


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


# ----------------------------------------------------------------- reading


def test_reads_smi_with_and_without_names(tmp_path):
    f = tmp_path / "m.smi"
    f.write_text("CCO ligand_a\nCCN\n\n# a comment\nCCC name_c\n")
    assert read_smiles_file(f) == [("CCO", "ligand_a"), ("CCN", "mol00002"), ("CCC", "name_c")]


def test_reads_csv_and_skips_a_header(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("SMILES,name\nCCO,a\nCCN,b\n")
    assert read_smiles_file(f) == [("CCO", "a"), ("CCN", "b")]


def test_limit_and_missing_file(tmp_path):
    f = tmp_path / "m.smi"
    f.write_text("CCO\nCCN\nCCC\n")
    assert len(read_smiles_file(f, limit=2)) == 2
    try:
        read_smiles_file(tmp_path / "nope.smi")
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("expected FileNotFoundError")


# ----------------------------------------------------------------- linker recovery


def _heads():
    """Two tiny warheads with one attachment point each."""
    from chemflow.generative.reinvent.linker.heads import make_head, mol_from_smiles

    return (make_head(mol_from_smiles("c1ccccc1"), 0, name="head1"),
            make_head(mol_from_smiles("c1ccncc1"), 0, name="head2"))


def test_recovers_the_linker_from_an_assembled_molecule():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.library import assemble_protac

    head1, head2 = _heads()
    protac = assemble_protac(head1.smiles, head2.smiles, "*CCOCC*")
    linker = extract_linker_smiles(protac, head1, head2)
    assert linker is not None and linker.count("*") == 2

    # Round trip: the recovered linker rebuilds the same molecule.
    from rdkit import Chem

    rebuilt = assemble_protac(head1.smiles, head2.smiles, linker)
    assert Chem.CanonSmiles(rebuilt) == Chem.CanonSmiles(protac)


def test_a_molecule_without_both_warheads_is_rejected_not_guessed():
    if not _rdkit():
        return
    head1, head2 = _heads()
    assert extract_linker_smiles("CCOCC", head1, head2) is None       # no warheads at all
    assert extract_linker_smiles("not a smiles", head1, head2) is None


def test_candidates_report_how_many_were_skipped():
    if not _rdkit():
        return
    from chemflow.generative.reinvent.linker.library import assemble_protac

    head1, head2 = _heads()
    good = assemble_protac(head1.smiles, head2.smiles, "*CCC*")
    out: list[str] = []
    cands = candidates_from_smiles([(good, "keep"), ("CCO", "drop")], head1, head2,
                                   log=out.append)
    assert [c.scores["source_name"] for c in cands] == ["keep"]
    assert "1 of 2 molecules do not contain both warheads" in "\n".join(out)
    assert cands[0].protac_smiles == good and cands[0].linker_smiles.count("*") == 2


# ----------------------------------------------------------------- SDF as the molecule list

def test_an_sdf_of_conformers_is_a_molecule_list(tmp_path):
    if not _rdkit():
        return
    from rdkit import Chem
    from rdkit.Chem import AllChem

    writer = Chem.SDWriter(str(tmp_path / "poses.sdf"))
    for smiles, name, seed in (("CCO", "ethanol", 1), ("CCO", "ethanol", 2), ("CCN", "amine", 3)):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=seed)
        mol.SetProp("_Name", name)
        writer.write(mol)
    writer.close()

    got = read_smiles_file(tmp_path / "poses.sdf")
    # Three records, two molecules: a conformer file repeats each molecule, and
    # scoring the same linker twice would corrupt every count downstream.
    assert len(got) == 2
    assert [n for _s, n in got] == ["ethanol", "amine"]


def test_an_unnamed_sdf_record_still_gets_a_name(tmp_path):
    if not _rdkit():
        return
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=1)
    writer = Chem.SDWriter(str(tmp_path / "anon.sdf"))
    writer.write(mol)
    writer.close()
    assert read_smiles_file(tmp_path / "anon.sdf")[0][1].startswith("mol")


def test_the_limit_applies_to_an_sdf_too(tmp_path):
    if not _rdkit():
        return
    from rdkit import Chem
    from rdkit.Chem import AllChem

    writer = Chem.SDWriter(str(tmp_path / "many.sdf"))
    for i, smiles in enumerate(("CCO", "CCN", "CCC")):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=i + 1)
        writer.write(mol)
    writer.close()
    assert len(read_smiles_file(tmp_path / "many.sdf", limit=2)) == 2
