"""mmCIF reading for the linker designer (stdlib parser; no gemmi/RDKit needed)."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import cif_io

CIF = """data_test
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM   1 N N   . ALA A 1 11.104 6.134 -6.504 1.00 20.00 1
ATOM   2 C CA  . ALA A 1 11.639 6.071 -5.147 1.00 20.00 1
ATOM   3 C CA  B ALA A 1 99.000 9.000 -9.000 0.50 20.00 1
HETATM 4 O "O5'" . LIG B . 1.000 2.000 3.000 1.00 10.00 1
HETATM 5 C C1  . LIG B . 4.500 5.500 6.500 1.00 10.00 2
#
"""


def test_cif_to_pdb_columns_and_filters():
    text = cif_io._cif_to_pdb_text_stdlib(CIF)
    lines = [l for l in text.splitlines() if l != "END"]
    assert len(lines) == 3                       # altloc B and model 2 dropped
    ca = lines[1]
    assert ca[:6] == "ATOM  " and ca[12:16] == " CA " and ca[17:20] == "ALA" and ca[21] == "A"
    assert (float(ca[30:38]), float(ca[38:46]), float(ca[46:54])) == (11.639, 6.071, -5.147)
    assert ca[76:78] == " C"
    het = lines[2]
    assert het[:6] == "HETATM" and het[17:20] == "LIG" and het[12:16].strip() == "O5'"


def test_fit3d_reader_accepts_cif(tmp_path):
    try:
        import numpy  # noqa: F401
    except ImportError:
        return                                   # numpy-only path; nothing to check without it
    from chemflow.generative.reinvent.linker.fit3d import read_pdb_heavy_atoms

    path = tmp_path / "prot.cif"
    path.write_text(CIF)
    xyz = read_pdb_heavy_atoms(path)             # ATOM records only: N and CA (no altloc B)
    assert xyz.shape == (2, 3)
    assert abs(xyz[1][0] - 11.639) < 1e-6


def test_cif_to_pdb_file_writes_pdb(tmp_path):
    path = tmp_path / "x.cif"
    path.write_text(CIF)
    out = cif_io.cif_to_pdb_file(path, tmp_path / "out")
    assert out.name == "x.pdb" and out.read_text().startswith("ATOM")


def test_non_coordinate_cif_is_rejected():
    try:
        cif_io._cif_to_pdb_text_stdlib("data_x\n_cell.length_a 10.0\n")
    except ValueError as exc:
        assert "_atom_site" in str(exc)
    else:
        raise AssertionError("expected ValueError")
