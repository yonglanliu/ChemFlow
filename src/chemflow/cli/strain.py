"""``chemflow strain`` — measure torsion strain on docked poses.

    chemflow strain poses.sdf                      # -> strain.sdf, annotated
    chemflow strain poses.sdf --out pde4b.sdf      # ... somewhere else
    chemflow strain poses.sdf --confs 20 --jobs 8  # also vs the global minimum
    chemflow strain poses.sdf --backend teu        # the published TEU filter

This command MEASURES; it does not filter. Every input record is copied to the
output with everything it already carried — coordinates, charges, docking
scores, properties — plus the strain fields, so the numbers travel with the
structures. Nothing is split into passing and rejected files and there is no
threshold to set here.

That is deliberate. A flat strain cutoff on docking output behaves as a
flexibility filter — strain grows with rotatable bonds, so one number rejects
floppy molecules rather than strained ones — and the right cutoff depends on
the pool you are about to choose from. So the decision belongs with the rest
of the selection, in ``chemflow com_sel`` (``gates.max_strain`` in the YAML),
where it is recorded next to the other gates and counted in the census.

The run prints the distribution, including the median by rotatable-bond
count, which is what you need to choose that cutoff.

Default backend needs nothing beyond RDKit. The `teu` backend is MayaChemTools'
implementation of Gu et al., JCIM 2021 — see chemflow/selection/strain.py for
what the two measure and why their thresholds are not interchangeable.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from chemflow.selection import strain as strain_mod

# MayaChemTools is distributed as a tarball, not a git repo — the GitHub
# organisation people expect does not exist.
TARBALL = "http://www.mayachemtools.org/download/mayachemtools.tar.bz2"
MIRROR = "https://github.com/UnixJunkie/mayachemtools"


def _default_install_dir() -> Path:
    env = os.environ.get("MAYACHEMTOOLS_DIR", "").strip()
    return Path(env).expanduser() if env else Path.home() / "mayachemtools"


def _install(args: argparse.Namespace) -> int:
    """Fetch MayaChemTools — only needed for the `teu` backend."""
    import urllib.request

    dest = Path(args.dir).expanduser() if args.dir else _default_install_dir()
    found = strain_mod.find_mayachemtools(str(dest))
    if found is not None and not args.force:
        print(f"MayaChemTools already present: {found}")
        print(f"  script: {strain_mod.script_path(found)}")
        return 0
    print("NOTE: this is only needed for `--backend teu`. The default MMFF\n"
          "      backend runs on RDKit alone and needs no installation.\n")
    dest.parent.mkdir(parents=True, exist_ok=True)
    archive = dest.parent / "mayachemtools.tar.bz2"
    print(f"downloading {TARBALL}\n         -> {archive}")
    try:
        urllib.request.urlretrieve(TARBALL, archive)
    except Exception as exc:
        print(f"download failed: {exc}\n\nFetch it by hand instead:\n"
              f"  curl -O {TARBALL}\n  tar xjf mayachemtools.tar.bz2\n"
              f"or clone the community mirror:\n  git clone {MIRROR}\n"
              f"then: export MAYACHEMTOOLS_DIR=<where you put it>", file=sys.stderr)
        return 1
    if dest.exists() and args.force:
        shutil.rmtree(dest)
    print(f"unpacking -> {dest}")
    done = subprocess.run(["tar", "xjf", str(archive), "-C", str(dest.parent)])
    if done.returncode != 0:
        return done.returncode
    script = strain_mod.script_path(dest)
    if script is None:
        print(f"unpacked, but {strain_mod.SCRIPT_NAME} is not under {dest} — "
              "check where tar put it and set MAYACHEMTOOLS_DIR accordingly",
              file=sys.stderr)
        return 1
    print(f"\nMayaChemTools installed.\n  script: {script}")
    print(f"  export MAYACHEMTOOLS_DIR={dest}")
    return 0


def _where(args: argparse.Namespace) -> int:
    base = strain_mod.find_mayachemtools(args.mayachemtools)
    if base is None:
        print("MayaChemTools not found. `chemflow install strain` fetches it, "
              "or set MAYACHEMTOOLS_DIR.")
        return 1
    print(f"MayaChemTools: {base}")
    print(f"script       : {strain_mod.script_path(base)}")
    return 0


def _strain(args: argparse.Namespace) -> int:
    src = Path(args.poses).expanduser()
    if not src.is_file():
        print(f"no such file: {src}", file=sys.stderr)
        return 1
    if src.suffix.lower() not in (".sdf", ".mol", ".mae"):
        print(f"WARNING: {src.name} does not look like 3D poses. Strain is a "
              "property of the CONFORMER — running it on 2D structures measures "
              "nothing.", file=sys.stderr)
    try:
        result = strain_mod.compute_strain(
            src, backend=args.backend,
            mayachemtools=args.mayachemtools,
            total_cutoff=args.total, max_cutoff=args.max_single,
            mode=args.alerts_mode, workdir=args.workdir,
            n_confs=args.confs, dielectric=args.dielectric, epsilon=args.epsilon,
            jobs=args.jobs)
    except strain_mod.StrainUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(strain_mod.describe(result))
    out = Path(args.out).expanduser()
    written, missing = _annotate(src, result, out)
    print(f"  {written:,} pose(s) -> {out}")
    if missing:
        print(f"  {missing:,} record(s) had no measurement and were written "
              "unchanged")
    if args.report:
        print(f"  report -> {strain_mod.write_report(result, args.report)}")
    print("\nNothing was filtered. Set the cutoff where the selection happens:\n"
          "  chemflow com_sel hit --poses "
          f"{out} ...   (gates.max_strain in the YAML)")
    return 0


# the measurement fields added to every record. No verdict, no threshold —
# `chemflow strain` measures, and `chemflow com_sel` decides.
_SD_FIELDS = (strain_mod.LOCAL_COL, strain_mod.GLOBAL_COL,
              strain_mod.TOTAL_COL, strain_mod.MAX_COL, "rot_bonds",
              "dielectric", "strain_note")


def _annotate(src: Path, result: dict, out: Path) -> tuple[int, int]:
    """Copy EVERY record of the input, adding the strain fields.

    The input is copied line for line, so the coordinates, the charges and
    every field the docking program wrote survive untouched; the strain
    values travel with the structures instead of living in a CSV you have to
    join back by hand. A pose that could not be evaluated is still written —
    with its `strain_note` — because dropping it here would hide it.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    written = missing = 0
    with open(src, encoding="utf-8", errors="replace") as fh, \
            open(out, "w", encoding="utf-8") as target:
        block, title = [], None
        for line in fh:
            if title is None and line.strip():
                title = line.strip()
            block.append(line)
            if not line.startswith("$$$$"):
                continue
            row = result.get(title, {})
            if not row:
                missing += 1
            target.writelines(block[:-1])
            for field in _SD_FIELDS:
                value = row.get(field)
                if value in (None, ""):
                    continue
                target.write(f">  <{field}>\n{value}\n\n")
            target.write("$$$$\n")
            written += 1
            block, title = [], None
    return written, missing


def add_strain_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "strain",
        help="Measure torsion strain on docked poses and write an annotated SDF")
    p.add_argument("poses", help="SDF of DOCKED poses (not 2D structures)")
    p.add_argument("--out", default="strain.sdf",
                   help="annotated SDF: every input record, every field it "
                        "already had, plus the strain measurements "
                        "(default strain.sdf)")
    p.add_argument("--backend", default="mmff", choices=["mmff", "teu", "auto"],
                   help="mmff: force-field strain in kcal/mol, RDKit only (default). "
                        "teu: the published torsion filter, needs MayaChemTools. "
                        "auto: teu when it is installed, else mmff")
    p.add_argument("--dielectric", default="distance", choices=["distance", "vacuum"],
                   help="mmff electrostatics. distance (default, eps from --epsilon) "
                        "stops the free minimisation collapsing polar molecules onto "
                        "themselves, which otherwise inflates the strain of flexible "
                        "compounds; vacuum reproduces the older numbers")
    p.add_argument("--epsilon", type=float, default=4.0,
                   help="dielectric constant for --dielectric distance (default 4)")
    p.add_argument("--confs", type=int, default=0,
                   help="mmff: embed this many conformers to approximate the global "
                        "minimum, adding strain_global_kcal (0 = local strain only, "
                        "much faster)")
    p.add_argument("--jobs", type=int, default=1,
                   help="processes for the mmff backend. The conformer search is "
                        "~1 s per molecule, so a big pool wants all the cores you "
                        "have")
    p.add_argument("--report", help="also write a CSV of the same numbers")
    teu = p.add_argument_group(
        "TEU backend (parameters of the MayaChemTools script itself; they shape "
        "the torsion alerts it annotates, not a pass/fail decision here)")
    teu.add_argument("--total", type=float, default=strain_mod.DEFAULT_TOTAL,
                     help=f"total-strain parameter in TEU (default "
                          f"{strain_mod.DEFAULT_TOTAL})")
    teu.add_argument("--max-single", type=float, default=strain_mod.DEFAULT_MAX_SINGLE,
                     dest="max_single",
                     help=f"worst single torsion, TEU (default "
                          f"{strain_mod.DEFAULT_MAX_SINGLE})")
    teu.add_argument("--alerts-mode", default="TotalOrMaxSingleEnergy",
                     choices=["TotalEnergy", "MaxSingleEnergy",
                              "TotalOrMaxSingleEnergy"],
                     dest="alerts_mode")
    teu.add_argument("--workdir", help="keep the intermediate files here")
    teu.add_argument("--mayachemtools", help="MayaChemTools directory (else "
                                             "$MAYACHEMTOOLS_DIR, else the usual places)")
    p.set_defaults(func=_strain)
