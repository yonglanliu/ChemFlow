"""PyMOL bridge for the PROTAC linker designer (Qt-free, so it can be unit-tested).

The designer used to embed a 3Dmol.js canvas and receive atom clicks over QWebChannel. It now
drives the live PyMOL session from :mod:`chemflow.viz.pymol_link` instead:

* every workspace entry is written to a file (ligands as SDF from the RDKit molecule, proteins
  as PDB) and loaded as ``cfl_lig_<id>`` / ``cfl_prot_<id>``;
* the user clicks an atom in PyMOL (default mouse mode, atom selection) -- PyMOL puts it in
  the ``sele`` selection;
* the desktop reads ``sele`` back (:func:`read_picks`), maps ``(object, index)`` to
  ``(entry id, RDKit atom index)``, shows the pick as a sphere and clears the selection.

Everything here talks to a ``server`` XML-RPC proxy, so tests can pass a fake.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path

from chemflow.viz import pymol_link

PREFIX = "cfl_"
POSE_NAME = f"{PREFIX}pose"
HELPER = Path(__file__).with_name("pymol_pick_helper.py")

# Carbon colour of a warhead by role, and the colour of its picked-atom sphere.
CARBON = {"A": "green", "B": "marine", None: "grey80"}
SPHERE = {"A": "yellow", "B": "magenta", None: "orange"}


def ligand_name(entry_id: int) -> str:
    return f"{PREFIX}lig_{int(entry_id)}"


def protein_name(entry_id: int) -> str:
    return f"{PREFIX}prot_{int(entry_id)}"


def parse_object(name: str) -> tuple[str, int] | None:
    """``cfl_lig_3`` -> ``("ligand", 3)``; anything else (user objects, poses) -> None."""
    m = re.fullmatch(rf"{PREFIX}(lig|prot)_(\d+)", name or "")
    if not m:
        return None
    return ("ligand" if m.group(1) == "lig" else "protein"), int(m.group(2))


def pick_file() -> Path:
    """Where PyMOL writes the selection dump (no spaces/commas: it goes on a command line)."""
    return Path(tempfile.gettempdir()) / "chemflow_pymol_pick.json"


# --------------------------------------------------------------------------- session


def prepare_session(server) -> None:
    """One-time setup: pick atoms with left-click, and register the dump command."""
    install_helper(server)
    server.do("set mouse_selection_mode, 0")      # click selects atoms (not residues/chains)


def install_helper(server) -> None:
    # exec() of the file rather than `run <path>` so a path with spaces cannot break.
    server.do(f"/exec(open({str(HELPER)!r}).read())")


def object_names(server) -> set[str]:
    try:
        return set(server.get_names("objects") or [])
    except Exception:
        return set()


# --------------------------------------------------------------------------- loading


def _write(directory: Path, name: str, suffix: str, text: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}{suffix}"
    path.write_text(text, encoding="utf-8")
    return path


def load_ligand(server, entry_id: int, molblock: str, directory: Path) -> str:
    """(Re)load one ligand from a molblock. Atom order is preserved, so PyMOL index-1 is
    the RDKit atom index."""
    name = ligand_name(entry_id)
    path = _write(directory, name, ".sdf", molblock.rstrip("\n") + "\n$$$$\n")
    server.do(f"delete {name}")
    pymol_link._load(server, path, name)
    return name


def load_protein(server, entry_id: int, pdb_text: str, directory: Path) -> str:
    name = protein_name(entry_id)
    path = _write(directory, name, ".pdb", pdb_text)
    server.do(f"delete {name}")
    pymol_link._load(server, path, name)
    server.do(f"hide everything, {name}\nshow cartoon, {name}\ncolor grey70, {name}")
    return name


def style_ligand(server, entry_id: int, role: str | None, atom: int | None) -> None:
    """Sticks coloured by role; the picked atom (RDKit index) is a sphere."""
    name = ligand_name(entry_id)
    cmds = [
        f"hide everything, {name}",
        f"show sticks, {name}",
        f"color {CARBON.get(role, CARBON[None])}, {name} and elem C",
        f'util.cnc("{name}")',
    ]
    if atom is not None:
        sel = f"{name} and index {int(atom) + 1}"
        cmds += [f"show spheres, {sel}", f"set sphere_scale, 0.45, {sel}",
                 f"color {SPHERE.get(role, SPHERE[None])}, {sel}"]
    server.do("\n".join(cmds))


def delete_objects(server, names) -> None:
    for name in names:
        server.do(f"delete {name}")


def delete_all(server) -> None:
    """Remove every object this page created (workspace entries and the pose), nothing else.

    PyMOL objects the user loaded themselves are left alone: ``cfl_*`` only.
    """
    server.do(f"delete {PREFIX}*")


def frame(server, names) -> None:
    sel = " or ".join(names)
    if sel:
        server.do(f"orient {sel}\nzoom {sel}, 4")


def show_pose(server, molblock: str, directory: Path, *, keep_view: bool = True) -> str:
    """Show a generated PROTAC (replacing the previous one) next to the loaded proteins."""
    path = _write(directory, POSE_NAME, ".sdf", molblock.rstrip("\n") + "\n$$$$\n")
    server.do(f"delete {POSE_NAME}")
    pymol_link._load(server, path, POSE_NAME)
    server.do(f"hide everything, {POSE_NAME}\nshow sticks, {POSE_NAME}\n"
              f'color cyan, {POSE_NAME} and elem C\nutil.cnc("{POSE_NAME}")')
    if not keep_view:
        frame(server, [POSE_NAME])
    return POSE_NAME


# --------------------------------------------------------------------------- picking


def read_picks(server, *, selection: str = "sele", timeout: float = 0.6) -> list[tuple[str, int]]:
    """Atoms currently in ``selection`` as ``(object name, 0-based atom index)``.

    The index is PyMOL's order minus one, i.e. the RDKit index for our SDF-loaded ligands.
    """
    path = pick_file()
    try:
        path.unlink()
    except OSError:
        pass
    server.do(f"chemflow_dump {path}, {selection}")
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
            return [(str(obj), int(idx) - 1) for obj, idx in rows]
        except (OSError, ValueError):
            time.sleep(0.03)
    # No file at all (as opposed to an empty selection, which writes "[]"): PyMOL never ran
    # chemflow_dump -- the helper is not registered (PyMOL restarted?) or the command failed.
    raise TimeoutError("PyMOL did not answer the selection request (helper not registered?)")


def resolve_picks(picks: list[tuple[str, int]],
                  current: dict[int, int] | None = None) -> tuple[dict[int, int], list[str]]:
    """Group picks by ligand entry. Returns ``({entry_id: atom}, [problems])``.

    Exactly one atom per ligand is a pick. ``current`` maps entry id -> the atom already
    picked there. If the old selection is still in PyMOL when you click a new atom, that
    ligand has two selected atoms; the one that differs from ``current`` is the new click, so
    take it instead of calling it ambiguous. Atoms on a protein or other object are not
    warhead attachment points and are reported rather than guessed.
    """
    current = current or {}
    per_entry: dict[int, list[int]] = {}
    problems: list[str] = []
    for obj, idx in picks:
        parsed = parse_object(obj)
        if parsed is None or parsed[0] != "ligand":
            problems.append(f"'{obj}' is not a ligand of this workspace — click an atom on a ligand.")
            continue
        per_entry.setdefault(parsed[1], []).append(idx)
    atoms: dict[int, int] = {}
    for eid, idxs in per_entry.items():
        unique = sorted(set(idxs))
        fresh = [i for i in unique if i != current.get(eid)]
        if len(unique) == 1:
            atoms[eid] = unique[0]
        elif len(fresh) == 1:
            atoms[eid] = fresh[0]               # old pick + one new click: the new one wins
        else:
            problems.append(f"{len(unique)} atoms selected on one ligand — pick a single atom.")
    return atoms, problems


def clear_selection(server, selection: str = "sele") -> None:
    server.do(f"delete {selection}")
