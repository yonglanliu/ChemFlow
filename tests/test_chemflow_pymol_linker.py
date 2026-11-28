"""Tests for the PyMOL bridge of the linker designer (no PyMOL / Qt / RDKit needed)."""

from __future__ import annotations

import json
from pathlib import Path

from chemflow.viz import pymol_linker as pl


class FakeServer:
    """Records ``do`` calls and ``load`` calls; can answer the chemflow_dump command."""

    def __init__(self, selection=None, objects=()):
        self.commands: list[str] = []
        self.loaded: list[tuple[str, str]] = []
        self.selection = selection or []
        self.objects = list(objects)

    def do(self, text):
        self.commands.append(text)
        if text.startswith("chemflow_dump "):
            path = text.split(" ", 1)[1].split(",")[0].strip()
            Path(path).write_text(json.dumps(self.selection))

    def load(self, path, name):
        self.loaded.append((path, name))

    def get_names(self, kind):
        return self.objects


def test_parse_object():
    assert pl.parse_object("cfl_lig_3") == ("ligand", 3)
    assert pl.parse_object("cfl_prot_12") == ("protein", 12)
    assert pl.parse_object("cfl_pose") is None
    assert pl.parse_object("rec_5T35") is None
    assert pl.parse_object("") is None


def test_read_picks_is_zero_based():
    server = FakeServer(selection=[["cfl_lig_1", 15], ["cfl_lig_2", 1]])
    assert pl.read_picks(server) == [("cfl_lig_1", 14), ("cfl_lig_2", 0)]


def test_read_picks_empty_selection():
    assert pl.read_picks(FakeServer(selection=[])) == []


def test_resolve_picks_one_atom_per_ligand():
    atoms, problems = pl.resolve_picks([("cfl_lig_1", 14), ("cfl_lig_2", 0)])
    assert atoms == {1: 14, 2: 0} and problems == []


def test_resolve_picks_rejects_protein_and_foreign_objects():
    atoms, problems = pl.resolve_picks([("cfl_prot_3", 100), ("rec_5T35", 4), ("cfl_pose", 1)])
    assert atoms == {} and len(problems) == 3


def test_resolve_picks_ambiguous_ligand():
    atoms, problems = pl.resolve_picks([("cfl_lig_1", 3), ("cfl_lig_1", 9), ("cfl_lig_2", 5)])
    assert atoms == {2: 5}
    assert len(problems) == 1 and "single atom" in problems[0]


def test_resolve_picks_same_atom_twice_is_one_pick():
    atoms, problems = pl.resolve_picks([("cfl_lig_1", 3), ("cfl_lig_1", 3)])
    assert atoms == {1: 3} and problems == []


def test_reselect_with_old_selection_still_in_pymol_takes_the_new_atom():
    # The old pick (atom 3) survived in `sele`; the user then clicked atom 9.
    atoms, problems = pl.resolve_picks([("cfl_lig_1", 3), ("cfl_lig_1", 9)], current={1: 3})
    assert atoms == {1: 9} and problems == []


def test_two_new_atoms_on_one_ligand_is_still_ambiguous():
    atoms, problems = pl.resolve_picks([("cfl_lig_1", 5), ("cfl_lig_1", 9)], current={1: 3})
    assert atoms == {} and "single atom" in problems[0]


def test_read_picks_raises_when_pymol_never_answers():
    class Silent(FakeServer):
        def do(self, text):
            self.commands.append(text)               # never writes the dump file

    try:
        pl.read_picks(Silent(), timeout=0.15)
    except TimeoutError as exc:
        assert "helper" in str(exc)
    else:
        raise AssertionError("expected TimeoutError")


def test_load_ligand_writes_sdf_and_loads(tmp_path):
    server = FakeServer()
    name = pl.load_ligand(server, 4, "MOLBLOCK\n", tmp_path)
    assert name == "cfl_lig_4"
    path = tmp_path / "cfl_lig_4.sdf"
    assert path.read_text().endswith("$$$$\n")
    assert server.loaded == [(str(path), "cfl_lig_4")]
    assert "delete cfl_lig_4" in server.commands[0]       # replaces a previous copy


def test_style_ligand_marks_picked_atom_one_based():
    server = FakeServer()
    pl.style_ligand(server, 2, "A", 14)
    script = server.commands[-1]
    assert "color green, cfl_lig_2 and elem C" in script
    assert "show spheres, cfl_lig_2 and index 15" in script       # RDKit 14 -> PyMOL 15
    assert "color yellow, cfl_lig_2 and index 15" in script


def test_style_ligand_without_atom_has_no_sphere():
    server = FakeServer()
    pl.style_ligand(server, 2, "B", None)
    assert "spheres" not in server.commands[-1]
    assert "marine" in server.commands[-1]


def test_prepare_session_registers_helper_and_atom_mode():
    server = FakeServer()
    pl.prepare_session(server)
    assert any("pymol_pick_helper.py" in c for c in server.commands)
    assert "set mouse_selection_mode, 0" in server.commands


def test_helper_file_exists_and_registers_command():
    text = pl.HELPER.read_text()
    assert 'cmd.extend("chemflow_dump"' in text
    assert "import chemflow" not in text and "from chemflow" not in text  # runs inside PyMOL


def test_delete_all_only_touches_chemflow_objects():
    server = FakeServer()
    pl.delete_all(server)
    assert server.commands == ["delete cfl_*"]          # user's own PyMOL objects survive


def test_show_pose_replaces_previous(tmp_path):
    server = FakeServer()
    assert pl.show_pose(server, "MB", tmp_path) == "cfl_pose"
    assert server.commands[0] == "delete cfl_pose"
    assert server.loaded[0][1] == "cfl_pose"
