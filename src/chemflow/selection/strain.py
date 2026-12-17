"""Conformational strain of docked poses.

A docking score says how well a pose fits; it says nothing about what the
ligand paid to adopt that conformation. Compounds that rank well only by
twisting into a conformer they would never occupy are a known class of docking
false positive, and removing them raises hit rates (Gu, Smith, Yang, Irwin &
Shoichet, *J. Chem. Inf. Model.* 2021, 61, 4331).

Two backends, same interface:

``mmff`` (default, no external anything)
    Force-field strain in kcal/mol, the quantity Perola & Charifson surveyed
    (*J. Med. Chem.* 2004, 47, 2499): relax the pose with its heavy atoms
    restrained to get the bound-state energy, minimise it freely to get the
    nearest local minimum, and optionally embed conformers to approximate the
    global one. Strain is the difference. They found ~60% of crystallographic
    ligands below 5 kcal/mol and >9 kcal/mol in at least 10% of cases, which is
    where the default cutoffs come from.

``teu`` (optional)
    MayaChemTools' implementation of the CSD-torsion-population method above,
    in Torsion Energy Units. The citable one, with published thresholds of 6.0
    total / 1.8 worst torsion — but it needs MayaChemTools, which is a tarball
    download (http://www.mayachemtools.org/download/mayachemtools.tar.bz2, or
    the mirror at github.com/UnixJunkie/mayachemtools), not a pip install.

A TEU is not a kcal/mol: it is a Boltzmann-inverted population count. The two
backends answer the same question on different scales — never mix their
numbers or their thresholds.

Strain is a property of the POSE, so always run this on docked 3D structures —
never on a 2D table of the same compounds.
"""

from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

#: published TEU thresholds (Gu et al. 2021); the DOCK wiki example uses 6.5
DEFAULT_TOTAL = 6.0
DEFAULT_MAX_SINGLE = 1.8

#: kcal/mol thresholds for the force-field backend (Perola & Charifson 2004)
DEFAULT_MAX_LOCAL = 5.0
DEFAULT_MAX_GLOBAL = 10.0

SCRIPT_NAME = "RDKitFilterTorsionStrainEnergyAlerts.py"

#: where the numbers land, on a DataFrame or in labels.csv
TOTAL_COL = "strain_total"           # TEU backend: total torsion strain
MAX_COL = "strain_max_torsion"       # TEU backend: worst single torsion
LOCAL_COL = "strain_local_kcal"      # MMFF backend: pose -> nearest minimum
GLOBAL_COL = "strain_global_kcal"    # MMFF backend: pose -> global minimum

_ENERGY_FIELD = re.compile(r"(total.*strain|strain.*total|total.*energy)", re.I)
_MAX_FIELD = re.compile(r"(max.*single|max.*torsion|highest.*energy)", re.I)


class StrainUnavailable(RuntimeError):
    """MayaChemTools is not installed, or its script could not be found."""


def find_mayachemtools(hint: str | None = None) -> Path | None:
    """Locate a MayaChemTools installation, or return None.

    Order: an explicit hint, ``$MAYACHEMTOOLS_DIR``, the script on PATH, then
    the usual places people unpack it.
    """
    candidates: list[Path] = []
    if hint:
        candidates.append(Path(hint).expanduser())
    env = os.environ.get("MAYACHEMTOOLS_DIR", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    on_path = shutil.which(SCRIPT_NAME)
    if on_path:
        candidates.append(Path(on_path).resolve().parent.parent)
    home = Path.home()
    candidates += [home / "mayachemtools", home / "software" / "mayachemtools",
                   Path("/opt/mayachemtools"), Path("/usr/local/mayachemtools")]
    for base in candidates:
        if script_path(base) is not None:
            return base
    return None


def script_path(base: Path | None) -> Path | None:
    """The filter script inside a MayaChemTools tree, or None."""
    if base is None:
        return None
    base = Path(base).expanduser()
    for rel in (Path("bin") / SCRIPT_NAME, Path(SCRIPT_NAME)):
        if (base / rel).is_file():
            return base / rel
    return None


def _python_for(base: Path) -> str:
    """MayaChemTools scripts need RDKit on the path; use this interpreter."""
    return os.environ.get("MAYACHEMTOOLS_PYTHON", "") or "python3"


def _sdf_records(path: Path):
    """(title, {field: value}) per record — enough to read the script's output."""
    title, props, key = None, {}, None
    with open(path, encoding="utf-8", errors="replace") as fh:
        first = True
        for line in fh:
            line = line.rstrip("\n")
            if first:
                title, first = line.strip(), False
            if line.startswith("$$$$"):
                yield title, props
                title, props, key, first = None, {}, None, True
                continue
            match = re.match(r">\s+<([^>]+)>", line)
            if match:
                key = match.group(1)
                props[key] = ""
            elif key is not None and line.strip():
                props[key] = (props[key] + " " + line.strip()).strip()
            elif key is not None:
                key = None


def _numbers_from(props: dict) -> tuple[float | None, float | None]:
    """Pull (total, worst single) out of whatever the script labelled them."""
    total = worst = None
    for name, value in props.items():
        try:
            number = float(str(value).split()[0])
        except (ValueError, IndexError):
            continue
        if total is None and _ENERGY_FIELD.search(name):
            total = number
        elif worst is None and _MAX_FIELD.search(name):
            worst = number
    return total, worst


#: how an MMFF limit may be written
#:   5.0        a flat number of kcal/mol
#:   "scaled"   min(base + slope x rotatable bonds, cap) — Perola & Charifson
#:              recommend scaling the threshold by flexibility, and on real
#:              docking output a flat cutoff turns into a flexibility filter:
#:              it kept 100% of rigid compounds and 12% of those with 8+
#:              rotatable bonds in one 8,440-pose test
#:   "p90"      a percentile OF THIS RUN — "the worst 10% of these poses",
#:              which makes no claim about the absolute scale at all
# Calibrated on 8,440 Glide SP poses rescored with this exact protocol
# (restrained bound state, free local minimum, MMFF with a distance-dependent
# dielectric at eps=4). With vacuum electrostatics strain grew 0.82 kcal/mol per
# rotatable bond; screening halves that to 0.40, and a slope of 0.4 is what
# makes the pass rate flat across flexibility classes (spread 4 points, versus
# 36 for a flat cutoff and 38 for the earlier 1.5 slope, which over-corrected).
# The base sets strictness: 4 keeps ~50% of such a pool, 5 ~60%, 7 ~75%.
SCALED_BASE, SCALED_SLOPE, SCALED_CAP = 5.0, 0.4, 12.0


def parse_limit(value) -> tuple[str, float]:
    """``5`` / ``"scaled"`` / ``"p90"`` -> (kind, number)."""
    text = str(value).strip().lower()
    if text in ("scaled", "flex", "flexible"):
        return "scaled", 0.0
    if text.startswith("p") and text[1:].replace(".", "", 1).isdigit():
        return "percentile", float(text[1:])
    try:
        return "absolute", float(text)
    except ValueError:
        raise ValueError(
            f"strain limit must be a number, 'scaled' or 'pNN' (got {value!r})")


def limit_for(kind: str, number: float, rot_bonds: int, *,
              base: float = SCALED_BASE, slope: float = SCALED_SLOPE,
              cap: float = SCALED_CAP) -> float:
    """The kcal/mol a molecule with this many rotatable bonds is allowed."""
    if kind == "scaled":
        return min(base + slope * max(rot_bonds, 0), cap)
    return number


def compute_strain_mmff(sdf: str | Path, *, max_local=DEFAULT_MAX_LOCAL,
                        max_global=DEFAULT_MAX_GLOBAL,
                        n_confs: int = 0, max_iters: int = 2000,
                        restraint: float = 10.0,
                        dielectric: str = "distance", epsilon: float = 4.0,
                        scaled: tuple[float, float, float] | None = None,
                        rule: str = "either", jobs: int = 1,
                        progress_every: int = 2000) -> dict[str, dict]:
    """Force-field strain per pose, in kcal/mol. Needs only RDKit.

    Three energies of the SAME molecule, so the force field's absolute scale
    cancels:

    * **bound** — the pose relaxed with its heavy atoms held in place
      (``restraint`` kcal/mol/A^2). Without this step the number is dominated
      by bond-length and angle noise from the docking program rather than by
      conformational strain, and every pose looks catastrophic.
    * **local** — the same pose minimised freely. ``bound - local`` is how far
      the pose sits from its own nearest minimum: cheap, and the honest
      measure of "did the docking program bend this molecule".
    * **global** — the lowest energy over ``n_confs`` embedded conformers.
      ``bound - global`` is the Perola-style reorganisation energy. Costs an
      embedding per conformer per molecule, so it is opt-in.

    ``rule`` decides how the two verdicts combine once both exist:
    ``either`` (default) rejects a pose that fails local OR global — they catch
    different failures, so either one is a reason for doubt; ``both`` rejects
    only when they agree, which is the conservative choice when you would
    rather keep a questionable compound than lose a real one.

    ``dielectric`` defaults to ``distance`` (distance-dependent, eps=4) rather
    than vacuum. In vacuum a free minimisation folds polar molecules onto
    themselves — intramolecular hydrogen bonds water would never allow — which
    drops the reference energy and inflates the strain of exactly the flexible,
    polar compounds docking likes. Pass ``vacuum`` to reproduce the older
    numbers; the choice is recorded on every row.

    A molecule MMFF cannot type (unusual valence, a broken pose) is reported
    with ``pass=None`` rather than being silently dropped or silently kept.
    """
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import AllChem, rdMolDescriptors
    except ImportError as exc:       # pragma: no cover - depends on the env
        raise StrainUnavailable(
            "the mmff strain backend needs RDKit in this environment") from exc

    RDLogger.DisableLog("rdApp.*")
    base, slope, cap = scaled or (SCALED_BASE, SCALED_SLOPE, SCALED_CAP)
    local_kind, local_number = parse_limit(max_local)
    global_kind, global_number = parse_limit(max_global)
    want_distance = str(dielectric).strip().lower() in ("distance", "rdiel", "dd")

    def typed(molecule):
        """MMFF properties with the chosen electrostatics."""
        props = AllChem.MMFFGetMoleculeProperties(molecule)
        if props is not None and want_distance:
            props.SetMMFFDielectricModel(2)        # 2 = distance-dependent
            props.SetMMFFDielectricConstant(epsilon)
        return props

    out: dict[str, dict] = {}
    supplier = Chem.SDMolSupplier(str(Path(sdf).expanduser()), removeHs=False)
    for index, mol in enumerate(supplier):
        if mol is None:
            continue
        name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        if not name:
            name = f"pose{index + 1}"
        record = {"pass": None, LOCAL_COL: None, GLOBAL_COL: None,
                  "rot_bonds": None, "strain_limit": None,
                  "dielectric": "distance(%.1f)" % epsilon if want_distance else "vacuum",
                  "strain_note": ""}
        try:
            molecule = Chem.AddHs(mol, addCoords=True)
            record["rot_bonds"] = rdMolDescriptors.CalcNumRotatableBonds(molecule)
            props = typed(molecule)
            if props is None:
                record["strain_note"] = "MMFF cannot type this molecule"
                out[name] = record
                continue

            # bound state: heavy atoms restrained, hydrogens and bond lengths free
            field = AllChem.MMFFGetMoleculeForceField(molecule, props, confId=0)
            for atom in molecule.GetAtoms():
                if atom.GetAtomicNum() > 1:
                    field.MMFFAddPositionConstraint(atom.GetIdx(), 0.0, restraint)
            field.Minimize(maxIts=max_iters)
            bound = field.CalcEnergy()

            # nearest local minimum, from the same starting geometry
            free = Chem.Mol(molecule)
            free_field = AllChem.MMFFGetMoleculeForceField(free, typed(free), confId=0)
            free_field.Minimize(maxIts=max_iters)
            local = free_field.CalcEnergy()
            record[LOCAL_COL] = round(bound - local, 3)

            if n_confs > 0:
                search = Chem.Mol(molecule)
                search.RemoveAllConformers()
                params = AllChem.ETKDGv3()
                params.randomSeed = 0xF00D
                params.pruneRmsThresh = 0.5
                AllChem.EmbedMultipleConfs(search, numConfs=n_confs, params=params)
                search_props = typed(search)
                energies = []
                for conf in search.GetConformers():
                    conf_field = AllChem.MMFFGetMoleculeForceField(
                        search, search_props, confId=conf.GetId())
                    conf_field.Minimize(maxIts=max_iters)
                    energies.append(conf_field.CalcEnergy())
                if energies:
                    record[GLOBAL_COL] = round(bound - min(energies), 3)
        except (ValueError, RuntimeError) as exc:
            record["strain_note"] = f"{type(exc).__name__}: {exc}"
        out[name] = record
        if progress_every and (index + 1) % progress_every == 0:
            print(f"  strain: {index + 1:,} poses …", flush=True)
    if not out:
        raise StrainUnavailable(f"no readable molecules in {sdf}")

    # Percentile limits can only be set once every pose has a number.
    if local_kind == "percentile":
        values = sorted(r[LOCAL_COL] for r in out.values() if r[LOCAL_COL] is not None)
        local_number = (values[min(len(values) - 1,
                                   int(local_number / 100.0 * (len(values) - 1)))]
                        if values else 0.0)
        local_kind = "absolute"
    for record in out.values():
        if record[LOCAL_COL] is None:
            continue
        allowed = limit_for(local_kind, local_number, record["rot_bonds"] or 0,
                            base=base, slope=slope, cap=cap)
        record["strain_limit"] = round(allowed, 2)
        local_bad = record[LOCAL_COL] > allowed
        global_bad = None
        if record[GLOBAL_COL] is not None and global_kind != "percentile":
            global_allowed = limit_for(global_kind, global_number,
                                       record["rot_bonds"] or 0,
                                       base=base * 2, slope=slope * 2, cap=cap * 2)
            record["strain_limit_global"] = round(global_allowed, 2)
            global_bad = record[GLOBAL_COL] > global_allowed
        if global_bad is None:
            too_strained = local_bad
        elif str(rule).strip().lower() == "both":
            too_strained = local_bad and global_bad
        else:
            too_strained = local_bad or global_bad
        record["strain_fails"] = ",".join(
            name for name, bad in (("local", local_bad), ("global", global_bad))
            if bad)
        record["pass"] = not too_strained
    return out


def _split_sdf(sdf: Path, parts: int, where: Path) -> list[Path]:
    """Chop an SDF into ``parts`` files of whole records, for the worker pool."""
    records, block = [], []
    with open(sdf, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            block.append(line)
            if line.startswith("$$$$"):
                records.append(block)
                block = []
    if block:
        records.append(block)
    where.mkdir(parents=True, exist_ok=True)
    size = max(1, (len(records) + parts - 1) // parts)
    paths = []
    for index in range(0, len(records), size):
        path = where / f"chunk_{len(paths):03d}.sdf"
        with path.open("w", encoding="utf-8") as out:
            for record in records[index:index + size]:
                out.writelines(record)
        paths.append(path)
    return paths


def _mmff_chunk(args):
    path, options = args
    return compute_strain_mmff(path, progress_every=0, **options)


def compute_strain_parallel(sdf, *, jobs: int, **options) -> dict[str, dict]:
    """``compute_strain_mmff`` over a process pool, merging the results."""
    import concurrent.futures as cf
    import tempfile

    sdf = Path(sdf).expanduser()
    where = Path(tempfile.mkdtemp(prefix="strain_chunks_"))
    chunks = _split_sdf(sdf, jobs, where)
    print(f"  strain: {len(chunks)} chunk(s) over {jobs} process(es)", flush=True)
    merged: dict[str, dict] = {}
    with cf.ProcessPoolExecutor(max_workers=jobs) as pool:
        for done, result in enumerate(
                pool.map(_mmff_chunk, [(c, options) for c in chunks]), 1):
            merged.update(result)
            print(f"  strain: chunk {done}/{len(chunks)} done "
                  f"({len(merged):,} poses)", flush=True)
    return merged


def compute_strain(sdf: str | Path, *, backend: str = "mmff", **kwargs) -> dict[str, dict]:
    """Strain per pose by whichever backend is asked for.

    ``mmff`` needs nothing but RDKit; ``teu`` needs MayaChemTools. ``auto``
    prefers TEU when MayaChemTools is installed, because those are the
    published numbers, and falls back to the force field when it is not.
    """
    choice = str(backend or "mmff").strip().lower()
    if choice == "auto":
        choice = "teu" if find_mayachemtools(kwargs.get("mayachemtools")) else "mmff"
    if choice in ("mmff", "forcefield", "kcal"):
        for only_teu in ("mayachemtools", "total_cutoff", "max_cutoff", "mode", "workdir",
                         "extra_args"):
            kwargs.pop(only_teu, None)
        jobs = int(kwargs.pop("jobs", 1) or 1)
        if jobs > 1:
            return compute_strain_parallel(sdf, jobs=jobs, **kwargs)
        return compute_strain_mmff(sdf, **kwargs)
    if choice in ("teu", "mayachemtools", "torsion"):
        for only_mmff in ("max_local", "max_global", "n_confs", "max_iters",
                          "restraint", "progress_every", "dielectric", "epsilon",
                          "scaled", "rule", "jobs"):
            kwargs.pop(only_mmff, None)
        return compute_strain_teu(sdf, **kwargs)
    raise ValueError(f"strain backend must be mmff, teu or auto (got {backend!r})")


def compute_strain_teu(sdf: str | Path, *, mayachemtools: str | None = None,
                   total_cutoff: float = DEFAULT_TOTAL,
                   max_cutoff: float = DEFAULT_MAX_SINGLE,
                   mode: str = "TotalOrMaxSingleEnergy",
                   workdir: str | Path | None = None,
                   extra_args: list[str] | None = None) -> dict[str, dict]:
    """``{ligand_id: {"pass": bool, "strain_total": float|None, ...}}``.

    Pass/fail comes from which file the script put a molecule in, not from
    parsing its labels — that way a change in MayaChemTools' field names costs
    us the numbers, not the verdict. The numbers are read opportunistically
    from whatever SD fields it wrote.
    """
    base = find_mayachemtools(mayachemtools)
    script = script_path(base)
    if script is None:
        raise StrainUnavailable(
            "MayaChemTools not found. Install it with `chemflow install "
            "strain`, or set MAYACHEMTOOLS_DIR to an existing copy.")

    sdf = Path(sdf).expanduser().resolve()
    tmp = Path(workdir).expanduser() if workdir else Path(tempfile.mkdtemp(prefix="strain_"))
    tmp.mkdir(parents=True, exist_ok=True)
    kept = tmp / "strain_pass.sdf"

    command = [_python_for(base), str(script),
               "-i", str(sdf), "-o", str(kept),
               "--mode", "filter",
               "--alertsMode", mode,
               "--alertsTotalEnergyCutoff", str(total_cutoff),
               "--alertsMaxSingleEnergyCutoff", str(max_cutoff),
               "--outfileFiltered", "yes",
               "--overwrite"]
    command += list(extra_args or [])
    done = subprocess.run(command, capture_output=True, text=True)
    if done.returncode != 0:
        raise StrainUnavailable(
            f"{SCRIPT_NAME} failed (exit {done.returncode}).\n"
            f"  command: {' '.join(command)}\n"
            f"  stderr : {done.stderr.strip()[:800]}")

    rejected = kept.with_name(kept.stem + "_Filtered.sdf")
    out: dict[str, dict] = {}
    for path, passed in ((kept, True), (rejected, False)):
        if not path.is_file():
            continue
        for title, props in _sdf_records(path):
            if not title:
                continue
            total, worst = _numbers_from(props)
            out[title] = {"pass": passed, TOTAL_COL: total, MAX_COL: worst}
    if not out:
        raise StrainUnavailable(
            f"{SCRIPT_NAME} produced no readable output in {tmp}; "
            f"stdout: {done.stdout.strip()[:400]}")
    return out


def write_report(result: dict[str, dict], path: str | Path) -> Path:
    """One row per compound: id, verdict and whichever energies were computed."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [c for c in (TOTAL_COL, MAX_COL, LOCAL_COL, GLOBAL_COL,
                           "rot_bonds", "strain_limit", "strain_limit_global",
                           "strain_fails", "dielectric")
               if any(c in row for row in result.values())]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["ligand_id", "strain_pass"] + columns + ["strain_note"])
        for ident, row in result.items():
            verdict = row.get("pass")
            writer.writerow([ident, "" if verdict is None else int(bool(verdict))]
                            + [("" if row.get(c) is None else row[c]) for c in columns]
                            + [row.get("strain_note", "")])
    return path


def describe(result: dict[str, dict]) -> str:
    """The DISTRIBUTION, for deciding where a cutoff belongs.

    ``chemflow strain`` only measures; the decision is taken later, in
    compound selection. What the measurement step owes you is therefore not a
    verdict but a sense of scale — and the per-rotatable-bond breakdown,
    because a flat cutoff on docking output behaves as a flexibility filter:
    strain grows with the number of rotatable bonds, so one number rejects
    floppy molecules rather than strained ones.
    """
    def column(name):
        values = sorted(r[name] for r in result.values()
                        if r.get(name) is not None)
        return values

    lines = [f"strain measured on {len(result):,} pose(s)"]
    unknown = [ident for ident, row in result.items()
               if all(row.get(c) is None for c in (LOCAL_COL, GLOBAL_COL,
                                                   TOTAL_COL, MAX_COL))]
    for name, unit in ((LOCAL_COL, "kcal/mol"), (GLOBAL_COL, "kcal/mol"),
                       (TOTAL_COL, "TEU"), (MAX_COL, "TEU")):
        values = column(name)
        if not values:
            continue

        def q(fraction):
            return values[min(len(values) - 1, int(fraction * len(values)))]

        lines.append(f"  {name:<20} min {values[0]:>6.2f}  q25 {q(0.25):>6.2f}  "
                     f"median {q(0.5):>6.2f}  q75 {q(0.75):>6.2f}  "
                     f"q90 {q(0.9):>6.2f}  max {values[-1]:>6.2f}  {unit}")
    by_rot: dict[int, list[float]] = {}
    for row in result.values():
        if row.get(LOCAL_COL) is None or row.get("rot_bonds") is None:
            continue
        by_rot.setdefault(min(8, int(row["rot_bonds"])), []).append(row[LOCAL_COL])
    if len(by_rot) > 2:
        parts = []
        for rot in sorted(by_rot):
            values = sorted(by_rot[rot])
            label = f"{rot}+" if rot == 8 else str(rot)
            parts.append(f"{label}:{values[len(values) // 2]:.1f}")
        lines.append("  median by rotatable bonds — " + "  ".join(parts))
    if unknown:
        lines.append(f"  {len(unknown):,} pose(s) could not be evaluated "
                     "(strain_note says why)")
    diel = next((r.get("dielectric") for r in result.values() if r.get("dielectric")), "")
    if diel:
        lines.append(f"  dielectric: {diel}")
    return "\n".join(lines)


def summarize(result: dict[str, dict], **cutoffs) -> str:
    """One line for a log: how many poses the thresholds reject."""
    n = len(result)
    bad = sum(1 for r in result.values() if r.get("pass") is False)
    unknown = sum(1 for r in result.values() if r.get("pass") is None)
    teu = any(TOTAL_COL in r for r in result.values())
    if teu:
        limits = (f"total < {cutoffs.get('total_cutoff', DEFAULT_TOTAL)} TEU, "
                  f"worst torsion < {cutoffs.get('max_cutoff', DEFAULT_MAX_SINGLE)} TEU")
    else:
        kind, number = parse_limit(cutoffs.get("max_local", DEFAULT_MAX_LOCAL))
        if kind == "scaled":
            limits = (f"strain < min({SCALED_BASE} + {SCALED_SLOPE} x rotatable bonds, "
                      f"{SCALED_CAP}) kcal/mol")
        elif kind == "percentile":
            limits = f"strain below this run's {number:g}th percentile"
        else:
            limits = f"strain < {number:g} kcal/mol"
        diel = next((r.get("dielectric") for r in result.values()
                     if r.get("dielectric")), "")
        if diel:
            limits += f"; dielectric {diel}"
        if any(r.get(GLOBAL_COL) is not None for r in result.values()):
            limits += (f", vs global minimum < "
                       f"{cutoffs.get('max_global', DEFAULT_MAX_GLOBAL)} kcal/mol")
    pct = (100.0 * bad / n) if n else 0.0
    line = (f"strain: {n - bad - unknown:,} of {n:,} poses pass ({limits}); "
            f"{bad:,} rejected ({pct:.1f}%)")
    if unknown:
        line += f"; {unknown:,} could not be evaluated"
    return line
