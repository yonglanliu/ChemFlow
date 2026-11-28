"""Reading a Glide grid: the constraints it was built with.

A grid produced by Glide's grid generation carries its constraint definitions in a
``.cons`` file next to the ``.grd`` (both inside the grid ``.zip``). Each
constraint has a name of the form ``CHAIN:RES:NUM:ATOM(type)`` — for example
``C:ARG:557:HH21(hbond)`` — and that name is exactly what a docking input refers
to in ``USE_CONS``.

Docking cannot invent constraints: a name that is not in the grid is rejected at
run time, which is a slow way to find a typo. So the UI reads the grid, offers
what is actually in it, and writes those names into the .inp verbatim.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

# Glide writes the constraint name as the last field of its header line, e.g.
#     2 1803   1.00 C:ARG:557:HH21(hbond)
# The trailing "(type)" is what makes it unambiguous in a file full of numbers.
_CONSTRAINT_TYPES = ("hbond", "metal", "positional", "hydrophobic", "noe")
_NAME = re.compile(
    r"\S*?[A-Za-z0-9_]+:[A-Za-z]{1,4}:-?\d+:\S+?\((?:" + "|".join(_CONSTRAINT_TYPES) + r")\)",
    re.IGNORECASE)


def grid_problem(grid) -> str:
    """Why this path cannot be read as a grid, or "" when it looks fine.

    "No constraints" and "I could not open your grid" are very different
    answers, and conflating them sent at least one run off to look for a
    constraint that was never the problem: a `.zip` that is not a zip is a
    truncated or failed grid generation, and Glide will fail on it too.
    """
    text = str(grid or "").strip()
    if not text:
        return "no grid set"
    path = Path(text).expanduser()
    if not path.exists():
        return "grid not found — check the path"
    if path.is_dir() or path.suffix.lower() == ".cons":
        return ""
    size = path.stat().st_size
    if size == 0:
        return "the grid file is EMPTY (0 bytes) — grid generation did not finish"
    if path.suffix.lower() == ".zip" and not zipfile.is_zipfile(path):
        return (f"this is not a readable zip ({size / 1e6:.1f} MB) — a Glide grid "
                ".zip that unzip cannot open is truncated or still being written; "
                "Glide will reject it too. Regenerate the grid, or copy it again "
                "if it came from elsewhere")
    return ""


def _cons_text(grid) -> tuple[str, str] | None:
    """``(filename, contents)`` of the grid's .cons file, or None if it has none.

    Accepts the grid ``.zip``, an unpacked grid directory, or a ``.cons`` path.
    """
    path = Path(str(grid)).expanduser()
    if path.is_file() and path.suffix.lower() == ".cons":
        return path.name, path.read_text(encoding="utf-8", errors="replace")
    if path.is_dir():
        hits = sorted(path.glob("*.cons"))
        if hits:
            return hits[0].name, hits[0].read_text(encoding="utf-8", errors="replace")
        return None
    if path.is_file() and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".cons")]
            if not names:
                return None
            with zf.open(sorted(names)[0]) as fh:
                return (Path(names[0]).name,
                        fh.read().decode("utf-8", errors="replace"))
    if not path.exists():
        return None
    # A grid given as .grd / .in / without an extension: its .cons sits beside it
    # and shares its stem. Only a SAME-STEM match is safe — globbing the directory
    # would hand back some other grid's constraints whenever two live together.
    sibling = path.with_suffix(".cons")
    if sibling.is_file():
        return sibling.name, sibling.read_text(encoding="utf-8", errors="replace")
    return None


def read_grid_constraints(grid) -> list[str]:
    """Constraint names defined in a Glide grid, in file order, deduplicated.

    Returns ``[]`` when the grid has no .cons file, is unreadable, or defines no
    named constraint — "no constraints" and "could not look" are the same answer
    as far as the caller is concerned: offer nothing.
    """
    try:
        found = _cons_text(grid)
    except (OSError, zipfile.BadZipFile):
        return []
    if not found:
        return []
    names: list[str] = []
    for match in _NAME.findall(found[1]):
        name = match.strip().strip(",")
        if name not in names:
            names.append(name)
    return names


def describe_grid_constraints(grid) -> str:
    """One line for the UI: what the grid offers, or why there is nothing."""
    if not str(grid).strip():
        return ""
    problem = grid_problem(grid)
    if problem:
        return problem
    names = read_grid_constraints(grid)
    if names:
        return (f"{len(names)} constraint(s) defined in this grid: "
                + ", ".join(names))
    found = _cons_text(grid)
    if found is None:
        return "no .cons file in this grid — it was built without constraints"
    return f"{found[0]} defines no named constraint"


def render_constraint_block(names, required="ALL", indent: str = "    ",
                            style: str = "vsw") -> str:
    """The CONSTRAINT_GROUP lines for a docking input.

    ``required`` is ALL, or how many of the listed constraints a pose must
    satisfy. Returns "" for an empty selection, so the caller can always splice
    the result into the template.

    The two Schrodinger inputs spell the same group differently, and getting it
    wrong is a parse error at run time rather than a warning:
      * ``style="vsw"``   — a VSW .inp, where the group is a sub-block of a
        ``[STAGE:...]`` and therefore DOUBLE-bracketed and indented;
      * ``style="glide"`` — a plain Glide .in, where it is a top-level block:
        single brackets, no indent on the header.
    """
    names = [n for n in (names or []) if str(n).strip()]
    if not names:
        return ""
    joined = ", ".join(str(n).strip() for n in names) + ","
    want = str(required or "ALL").strip() or "ALL"
    if want.isdigit() and int(want) > len(names):
        want = "ALL"
    if str(style).lower() == "glide":
        return ("[CONSTRAINT_GROUP:1]\n"
                f"   USE_CONS   {joined}\n"
                f"   NREQUIRED_CONS   {want}\n")
    return (f"{indent}[[CONSTRAINT_GROUP:1]]\n"
            f"{indent}    USE_CONS   {joined}\n"
            f"{indent}    NREQUIRED_CONS   {want}\n")
