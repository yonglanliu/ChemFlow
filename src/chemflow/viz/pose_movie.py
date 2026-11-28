"""Browse fitted linker poses in PyMOL the way a PROTAC ternary complex is normally shown.

Both warheads are pinned in their pockets and only the linker changes, so the
natural view is one object with many *states*: the receptors stay still and
PyMOL's frame slider scrubs through the sampled linkers. That is a movie of the
design campaign rather than a folder of separate molecules.

Everything here is plain text manipulation -- no RDKit and no live PyMOL -- so a
run on a cluster can write the script next to its results and the view is
reproduced later with ``pymol view_poses.pml``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Receptor chains, coloured in order. Two chains is the ternary-complex case.
CHAIN_COLORS = ("palegreen", "lightpink", "palecyan", "wheat", "lightblue")
#: Carbon colour for the posed molecules.
POSE_CARBON = "slate"


@dataclass
class PoseRecord:
    """One ``$$$$``-delimited SDF record with its data fields parsed out."""

    block: str                                  # the molblock, no trailing newline
    props: dict[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.props.get("id") or self.block.split("\n", 1)[0].strip()

    def rmsd(self) -> float | None:
        raw = self.props.get("fit_pose_rmsd")
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None

    def text(self) -> str:
        out = [self.block.rstrip("\n")]
        for key, value in self.props.items():
            out.append(f">  <{key}>\n{value}\n")
        out.append("$$$$\n")
        return "\n".join(out)


# --------------------------------------------------------------------------
# reading and filtering
# --------------------------------------------------------------------------

def read_records(text: str) -> list[PoseRecord]:
    """Split an SDF into records, keeping each one's data fields.

    Deliberately tolerant: a malformed data field is skipped rather than raising,
    because a half-written SDF from an interrupted run should still be viewable.
    """
    records: list[PoseRecord] = []
    for chunk in text.split("$$$$"):
        if not chunk.strip():
            continue
        lines = chunk.lstrip("\n").split("\n")
        block_lines: list[str] = []
        props: dict[str, str] = {}
        key: str | None = None
        value: list[str] = []
        in_props = False
        for line in lines:
            if line.startswith(">") and "<" in line and ">" in line[1:]:
                in_props = True
                if key is not None:
                    props[key] = "\n".join(value).strip()
                key = line[line.index("<") + 1:line.rindex(">")]
                value = []
            elif in_props:
                if line.strip():
                    value.append(line)
            else:
                block_lines.append(line)
        if key is not None:
            props[key] = "\n".join(value).strip()
        block = "\n".join(block_lines).rstrip("\n")
        if block.strip():
            records.append(PoseRecord(block=block, props=props))
    return records


def filter_records(records, *, max_rmsd: float | None = None,
                   status: str | None = None, limit: int | None = None) -> list[PoseRecord]:
    """Keep the poses worth looking at, best first.

    A record with no ``fit_pose_rmsd`` is kept when no RMSD cut is asked for and
    dropped when one is -- an unmeasured pose cannot be claimed to pass a
    threshold.
    """
    kept = list(records)
    if status is not None:
        kept = [r for r in kept if r.props.get("fit_status") == status]
    if max_rmsd is not None:
        kept = [r for r in kept if r.rmsd() is not None and r.rmsd() <= max_rmsd]
    kept.sort(key=lambda r: (r.rmsd() is None, r.rmsd() if r.rmsd() is not None else 0.0))
    return kept[:limit] if limit else kept


def write_records(path: str | Path, records) -> Path:
    path = Path(path)
    path.write_text("".join(r.text() for r in records), encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# the PyMOL script
# --------------------------------------------------------------------------

def state_titles(records) -> list[str]:
    """One caption per state: which linker this is, and how well it fitted.

    Each state is a *different* linker shown in its best-scoring conformer, so
    without a caption the frames are anonymous and a good pose cannot be traced
    back to a row in ``linkers.csv``.
    """
    out = []
    for rec in records:
        rmsd = rec.rmsd()
        status = rec.props.get("fit_status")
        bits = [rec.name]
        if rmsd is not None:
            bits.append(f"warhead RMSD {rmsd:.2f} A")
        if status and status != "ok":
            bits.append(str(status))
        out.append("  |  ".join(bits))
    return out


def view_script(*, sdf: str | Path, proteins=(), heads=(), object_name: str = "poses",
                carbon: str = POSE_CARBON, background: str = "white",
                ribbon: bool = True, titles=None) -> str:
    """A ``.pml`` that loads the receptors once and the poses as stacked states.

    Each state is one linker in its best-fitting conformer -- the warheads are
    identical throughout, so stepping frames shows only the linker changing.

    Paths are written relative to the script's own folder when they sit under it,
    so the results directory can be copied off the cluster and still open.
    ``titles`` defaults to captions read from ``sdf`` when that file already
    exists; pass a list to override, or ``()`` to leave the states unlabelled.
    """
    sdf = Path(sdf)
    here = sdf.parent
    if titles is None:
        titles = state_titles(read_records(sdf.read_text(encoding="utf-8"))) \
            if sdf.is_file() else []

    def rel(p) -> str:
        p = Path(p)
        try:
            return p.relative_to(here).as_posix()
        except ValueError:
            return p.as_posix()

    lines = [
        "# Generated by ChemFlow: fitted linker poses in the protein frame.",
        "# The warheads are identical in every state -- only the linker moves.",
        "#   open with:  pymol view_poses.pml",
        "#   then drag the frame slider, or press the play button.",
        "",
        f"bg_color {background}",
        "set ray_opaque_background, 1",
        "hide everything",
        "",
    ]

    for i, protein in enumerate(proteins):
        name = f"receptor_{i + 1}" if len(proteins) > 1 else "receptor"
        lines += [f"load {rel(protein)}, {name}",
                  f"hide everything, {name}"]
        if ribbon:
            lines.append(f"show cartoon, {name}")
    if proteins:
        lines += [
            "",
            "# Colour each chain separately: in a ternary complex the two halves",
            "# are what the eye uses to read whether the linker spans the gap.",
            "python",
            "from pymol import cmd",
            f"palette = {list(CHAIN_COLORS)!r}",
            "i = 0",
            "for obj in cmd.get_object_list('receptor*'):",
            "    for ch in cmd.get_chains(obj):",
            "        cmd.color(palette[i % len(palette)], f'{obj} and chain {ch}')",
            "        i += 1",
            "python end",
            "",
        ]

    for i, head in enumerate(heads):
        name = f"warhead_{i + 1}"
        lines += [f"load {rel(head)}, {name}",
                  f"hide everything, {name}",
                  f"show sticks, {name}",
                  f"color grey60, {name} and elem C",
                  f'util.cnc("{name}")',
                  f"set stick_radius, 0.12, {name}",
                  # Every pose already contains both warheads, so these would sit
                  # exactly on top. Off by default; switch on to see how far a
                  # near-miss pose has drifted from the reference position.
                  f"disable {name}"]
    if heads:
        lines += ["# enable warhead_1 warhead_2   # reference positions, for judging the offset",
                  ""]

    lines += [
        "# One object, many states: this is what makes the slider a movie.",
        f"load {rel(sdf)}, {object_name}",
        f"hide everything, {object_name}",
        f"show sticks, {object_name}",
        f"color {carbon}, {object_name} and elem C",
        f'util.cnc("{object_name}")',
        f"set stick_radius, 0.18, {object_name}",
        "",
        "# Show one pose at a time (set all_states to 1 to overlay the ensemble).",
        "set all_states, off",
        "python",
        "from pymol import cmd",
        f"n = cmd.count_states('{object_name}')",
        "cmd.mset(f'1 -{n}')",
        f"titles = {list(titles)!r}",
        "# Each state is a different linker, so name it: the caption appears",
        "# in the viewport as you step through the frames.",
        "for i, t in enumerate(titles, 1):",
        "    if i <= n:",
        f"        cmd.set_title('{object_name}', i, t)",
        f"print(f'{{n}} linkers loaded into \\'{object_name}\\', one per state -- "
        "drag the frame slider to step through them')",
        "python end",
        "",
        "set movie_fps, 5",
        # Frame the whole complex, not just the ligand: the point of the picture
        # is whether the linker spans the gap between the two halves.
        f"orient {'receptor* or ' if proteins else ''}{object_name}",
        f"zoom {'receptor* or ' if proteins else ''}{object_name}, 4",
        "",
        "# To write the movie out as frames:  mpng frames/pose_",
    ]
    return "\n".join(lines) + "\n"


def write_view_script(path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(view_script(**kwargs), encoding="utf-8")
    return path
