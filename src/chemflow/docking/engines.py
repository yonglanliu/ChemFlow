"""The engine registry: what each one is, what it needs, how to write its file.

Adding an engine means adding one :class:`Engine` entry — the CLI choices,
the help text, the template and the validator all read from here, so they
cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from chemflow.docking import templates


class EngineError(ValueError):
    """An engine that does not exist, or a config it would refuse to run."""


@dataclass(frozen=True)
class Engine:
    name: str
    summary: str                 # one line, shown by `chemflow docking engines`
    needs: str                   # what you must have before it is useful
    write: Callable[..., str]    # (**options) -> YAML text
    required: tuple = ()         # dotted keys that must be set to run
    notes: str = ""


# --------------------------------------------------------------- AlchemFold
def _alchemfold(engine: str):
    """Delegate to AlchemFold's generator rather than keeping a second copy."""

    def write(*, job_name: str = "", receptor: str | None = None,
              ligands: str | None = None, sequence: str | None = None,
              smiles: str | None = None, output: str = "docking.yaml",
              **_ignored) -> str:
        from alchemfold.dock_config import default_yaml_text

        options: dict = {"engine": engine, "jobname": job_name or ""}
        if receptor:
            options["receptor_pdb"] = receptor
        if ligands:
            options["ligand_file"] = ligands
        if sequence:
            options["sequence"] = sequence
        if smiles:
            options["smiles"] = smiles
        return default_yaml_text(**options)

    return write


ENGINES: dict[str, Engine] = {
    "vina": Engine(
        name="vina",
        summary="AutoDock Vina / Vinardo — rigid receptor, explicit box",
        needs="a receptor PDBQT (or PDB) and a box, or a reference ligand to "
              "derive one from",
        write=templates.vina,
        required=("receptor.file", "ligands.file"),
        notes="Free, fast, no licence; install it with `chemflow install vina` "
              "(CPU only, a few hundred MB). The box matters more than the "
              "settings: too large and the search wanders, too small and you "
              "clip the pocket.",
    ),
    "glide": Engine(
        name="glide",
        summary="Schrodinger Glide — prepared grid, HTVS / SP / XP",
        needs="a Glide grid .zip, $SCHRODINGER on PATH and a licence",
        write=templates.glide,
        required=("grid.file", "ligands.file"),
        notes="Constraints live in the grid, not in this file; name them here "
              "to require them. HTVS is a different funnel from SP, not a "
              "cheaper one.",
    ),
    "autodock-gpu": Engine(
        name="autodock-gpu",
        summary="AutoDock-GPU — AutoDock 4 on a GPU, from precomputed grid maps",
        needs="a .maps.fld written by autogrid4 (the box was fixed when the maps "
              "were made) and ligands; a CUDA or OpenCL GPU",
        write=templates.autodock_gpu,
        required=("maps.fld", "ligands.file"),
        notes="NOT a GPU build of Vina: AD4 scoring, grid maps, and `nrun` "
              "Lamarckian GA runs per ligand. Install with `chemflow install "
              "autodock-gpu` (it also brings autogrid4). Batch the whole set "
              "through one --filelist; launching the binary per ligand wastes "
              "most of the speed-up.",
    ),
    "boltz": Engine(
        name="boltz",
        summary="Boltz-2 co-folding — sequence plus ligand, no receptor needed",
        needs="a protein sequence (or FASTA) and a ligand SMILES",
        write=_alchemfold("boltz"),
        required=(),
        notes="Predicts the complex rather than placing a ligand in a fixed "
              "structure. Supports templates and pocket constraints; see "
              "`chemflow alchemfold dock generate --help` for those.",
    ),
    "chai": Engine(
        name="chai",
        summary="Chai-1 co-folding — sequence plus ligand",
        needs="a protein sequence (or FASTA) and a ligand SMILES",
        write=_alchemfold("chai"),
        required=(),
        notes="Its own conda env: `chemflow chai-env install`.",
    ),
    "diffdock": Engine(
        name="diffdock",
        summary="DiffDock-L — diffusion pose prediction against a receptor PDB",
        needs="a receptor PDB and ligands; no box",
        write=_alchemfold("diffdock"),
        required=(),
        notes="Blind docking: it finds the site itself, which is a feature "
              "when you do not trust the pocket definition and a risk when "
              "you do. Own env: `chemflow diffdock-env install`.",
    ),
    "gnina": Engine(
        name="gnina",
        summary="GNINA — CNN scoring / docking against a receptor PDB",
        needs="a receptor PDB, ligands, and a box (GNINA will not guess it)",
        write=_alchemfold("gnina"),
        required=(),
        notes="Also the usual rescorer: `mode: rescore` keeps your poses and "
              "adds CNNscore / CNNaffinity. Own env: `chemflow gnina-env "
              "install`.",
    ),
}

SUPPORTED_ENGINES = tuple(ENGINES)


def describe(engine: str | None = None) -> str:
    """Human-readable listing — one engine, or all of them."""
    names = [engine] if engine else list(ENGINES)
    unknown = [n for n in names if n not in ENGINES]
    if unknown:
        raise EngineError(f"unknown engine {unknown[0]!r}; "
                          f"have {', '.join(SUPPORTED_ENGINES)}")
    lines = []
    for name in names:
        item = ENGINES[name]
        lines.append(f"{item.name:<9} {item.summary}")
        lines.append(f"{'':<9} needs: {item.needs}")
        if item.notes:
            lines.append(f"{'':<9} {item.notes}")
        lines.append("")
    return "\n".join(lines).rstrip()


def generate(engine: str, **options) -> str:
    """The YAML text for one engine. ``engine:`` is always in the result."""
    if engine not in ENGINES:
        raise EngineError(f"unknown engine {engine!r}; "
                          f"choose from {', '.join(SUPPORTED_ENGINES)}")
    text = ENGINES[engine].write(**options)
    if not _engine_of(text) == engine:
        text = f"engine: {engine}\n{text}"
    return text


def _engine_of(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("engine:") and not stripped.startswith("#"):
            return stripped.split(":", 1)[1].strip().strip("'\"")
    return None


def write(engine: str, path: str | Path, **options) -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate(engine, output=path.name, **options), encoding="utf-8")
    return path


# -------------------------------------------------------------- validation
def _dig(data: dict, dotted: str):
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def validate(data: dict) -> list[str]:
    """Problems with a parsed config, as a list of messages. Empty = fine."""
    problems: list[str] = []
    engine = str(data.get("engine", "")).strip().lower()
    if not engine:
        return ["no `engine:` key — a docking config must say which program "
                "it is for"]
    if engine not in ENGINES:
        return [f"unknown engine {engine!r}; "
                f"have {', '.join(SUPPORTED_ENGINES)}"]

    for key in ENGINES[engine].required:
        if not _dig(data, key):
            problems.append(f"{key} is not set")

    if engine == "vina":
        box = data.get("box") or {}
        if not box.get("autobox_ligand"):
            centre, size = box.get("center"), box.get("size")
            if not (isinstance(centre, (list, tuple)) and len(centre) == 3):
                problems.append("box.center needs three numbers, or set "
                                "box.autobox_ligand to derive the box")
            if not (isinstance(size, (list, tuple)) and len(size) == 3):
                problems.append("box.size needs three numbers")
            elif any(float(v) <= 0 for v in size):
                problems.append("box.size must be positive")
            elif any(float(v) > 40 for v in size):
                problems.append("box.size above 40 A: Vina's search will "
                                "wander — split the site or use autobox")
        effort = (data.get("search") or {}).get("exhaustiveness")
        if effort is not None and int(effort) < 1:
            problems.append("search.exhaustiveness must be at least 1")

    if engine == "autodock-gpu":
        fld = _dig(data, "maps.fld")
        autogrid = (_dig(data, "maps.autogrid") or {})
        if fld and not str(fld).endswith(".fld"):
            problems.append("maps.fld should be the .maps.fld autogrid4 wrote "
                            "(the .map files sit beside it)")
        if autogrid.get("enabled") and not autogrid.get("receptor_pdb"):
            problems.append("maps.autogrid.enabled is set but "
                            "maps.autogrid.receptor_pdb is empty — autogrid4 "
                            "needs a receptor to build the maps from")
        nrun = (data.get("search") or {}).get("nrun")
        if nrun is not None and int(nrun) < 1:
            problems.append("search.nrun must be at least 1")
        numwi = (data.get("gpu") or {}).get("numwi")
        if numwi is not None and int(numwi) not in {1, 2, 4, 8, 16, 32, 64, 128, 256}:
            problems.append("gpu.numwi must be a power of two from 1 to 256, and "
                            "must match the binary you built "
                            "(autodock_gpu_<numwi>wi)")
        device = (data.get("gpu") or {}).get("device")
        if device is not None and int(device) < 1:
            problems.append("gpu.device is 1-based in AutoDock-GPU (--devnum), "
                            "so 0 is not a card")

    if engine == "glide":
        precision = str((data.get("docking") or {}).get("precision", "SP")).upper()
        if precision not in {"HTVS", "SP", "XP"}:
            problems.append(f"docking.precision must be HTVS, SP or XP "
                            f"(got {precision!r})")
        grid = _dig(data, "grid.file")
        if grid and not str(grid).endswith((".zip", ".grd")):
            problems.append("grid.file should be the .zip written by Receptor "
                            "Grid Generation")
        required = _dig(data, "grid.required_constraints") or 0
        named = _dig(data, "grid.constraints") or []
        if required and len(named) < int(required):
            problems.append(f"grid.required_constraints is {required} but only "
                            f"{len(named)} constraint(s) are named")
    return problems


def validate_file(path: str | Path) -> tuple[str, list[str]]:
    """``(engine, problems)`` for a YAML on disk."""
    import yaml

    text = Path(path).expanduser().read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    if not isinstance(data, dict):
        raise EngineError(f"{path}: the top level must be a mapping")
    return str(data.get("engine", "")).strip().lower(), validate(data)
