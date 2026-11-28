"""``chemflow strain`` — torsion strain on docked poses, and its installer.

    chemflow strain poses.sdf                 # MMFF strain in kcal/mol (RDKit only)
    chemflow strain poses.sdf --confs 20      # ... also against the global minimum
    chemflow strain poses.sdf --backend teu   # the published TEU filter instead
    chemflow strain poses.sdf --out kept.sdf  # write only what passes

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
        print("MayaChemTools not found. `chemflow strain-env install` fetches it, "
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
            max_local=args.max_local, max_global=args.max_global,
            n_confs=args.confs, dielectric=args.dielectric, epsilon=args.epsilon,
            rule=args.rule, jobs=args.jobs)
    except strain_mod.StrainUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(strain_mod.summarize(result, total_cutoff=args.total,
                               max_cutoff=args.max_single,
                               max_local=args.max_local,
                               max_global=args.max_global))
    report = strain_mod.write_report(result, args.report or
                                     src.with_suffix(".strain.csv"))
    print(f"  report -> {report}")

    if args.out or args.out_rejected:
        written = _write_split(src, result, args.out, args.out_rejected)
        if args.out:
            print(f"  {written[0]:,} passing pose(s) -> {args.out}")
        if args.out_rejected:
            print(f"  {written[1]:,} rejected pose(s) -> {args.out_rejected}")
    return 0


# the fields the filter adds to every record it writes out
_SD_FIELDS = ("strain_pass", strain_mod.LOCAL_COL, strain_mod.GLOBAL_COL,
              strain_mod.TOTAL_COL, strain_mod.MAX_COL, "rot_bonds",
              "strain_limit", "strain_limit_global", "strain_fails", "dielectric")


def _write_split(src: Path, result: dict, keep_path: str | None,
                 drop_path: str | None) -> tuple[int, int]:
    """Split the input SDF by verdict, annotating every record it writes.

    The numbers travel WITH the structures: open the output in Maestro or
    PyMOL and the strain is a property you can sort on, rather than something
    living in a CSV you have to join back by hand.
    """
    handles = {}
    if keep_path:
        handles[True] = open(Path(keep_path).expanduser(), "w", encoding="utf-8")
    if drop_path:
        handles[False] = open(Path(drop_path).expanduser(), "w", encoding="utf-8")
    counts = {True: 0, False: 0}
    try:
        with open(src, encoding="utf-8", errors="replace") as fh:
            block, title = [], None
            for line in fh:
                if title is None and line.strip():
                    title = line.strip()
                block.append(line)
                if not line.startswith("$$$$"):
                    continue
                row = result.get(title, {})
                verdict = row.get("pass")
                # a pose we could not evaluate is NOT silently a pass: it goes
                # to the rejected file with its note, for you to look at
                target = handles.get(bool(verdict) if verdict is not None else False)
                if target is not None:
                    target.writelines(block[:-1])
                    for field in _SD_FIELDS:
                        value = row.get(field)
                        if field == "strain_pass":
                            value = "" if verdict is None else int(bool(verdict))
                        if value in (None, ""):
                            continue
                        target.write(f">  <{field}>\n{value}\n\n")
                    if row.get("strain_note"):
                        target.write(f">  <strain_note>\n{row['strain_note']}\n\n")
                    target.write("$$$$\n")
                counts[bool(verdict) if verdict is not None else False] += 1
                block, title = [], None
    finally:
        for handle in handles.values():
            handle.close()
    return counts[True], counts[False]


def add_strain_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "strain",
        help="Torsion strain of docked poses (Gu et al. 2021 TEU thresholds)")
    p.add_argument("poses", help="SDF of DOCKED poses (not 2D structures)")
    p.add_argument("--backend", default="mmff", choices=["mmff", "teu", "auto"],
                   help="mmff: force-field strain in kcal/mol, RDKit only (default). "
                        "teu: the published torsion filter, needs MayaChemTools. "
                        "auto: teu when it is installed, else mmff")
    p.add_argument("--max-local", default=str(strain_mod.DEFAULT_MAX_LOCAL),
                   dest="max_local",
                   help="mmff: a number of kcal/mol, 'scaled' for "
                        f"min({strain_mod.SCALED_BASE} + {strain_mod.SCALED_SLOPE} x "
                        f"rotatable bonds, {strain_mod.SCALED_CAP}), or 'pNN' for a "
                        f"percentile of this run (default "
                        f"{strain_mod.DEFAULT_MAX_LOCAL}). A FLAT cutoff on docking "
                        "output behaves as a flexibility filter — 'scaled' is usually "
                        "what you want")
    p.add_argument("--max-global", default=str(strain_mod.DEFAULT_MAX_GLOBAL),
                   dest="max_global",
                   help=f"mmff: same forms, against the GLOBAL minimum, only checked "
                        f"with --confs (default {strain_mod.DEFAULT_MAX_GLOBAL})")
    p.add_argument("--dielectric", default="distance", choices=["distance", "vacuum"],
                   help="mmff electrostatics. distance (default, eps from --epsilon) "
                        "stops the free minimisation collapsing polar molecules onto "
                        "themselves, which otherwise inflates the strain of flexible "
                        "compounds; vacuum reproduces the older numbers")
    p.add_argument("--epsilon", type=float, default=4.0,
                   help="dielectric constant for --dielectric distance (default 4)")
    p.add_argument("--rule", default="either", choices=["either", "both"],
                   help="with --confs, how the two verdicts combine: either "
                        "(default, reject if local OR global is too high — they "
                        "catch different failures) or both (reject only when they "
                        "agree, the conservative choice)")
    p.add_argument("--jobs", type=int, default=1,
                   help="processes for the mmff backend. The conformer search is "
                        "~1 s per molecule, so a big pool wants all the cores you "
                        "have")
    p.add_argument("--confs", type=int, default=0,
                   help="mmff: embed this many conformers to approximate the global "
                        "minimum (0 = local strain only, much faster)")
    p.add_argument("--total", type=float, default=strain_mod.DEFAULT_TOTAL,
                   help=f"total strain cutoff in TEU (default {strain_mod.DEFAULT_TOTAL}; "
                        "the DOCK wiki example uses 6.5)")
    p.add_argument("--max-single", type=float, default=strain_mod.DEFAULT_MAX_SINGLE,
                   dest="max_single",
                   help=f"worst single torsion, TEU (default {strain_mod.DEFAULT_MAX_SINGLE})")
    p.add_argument("--alerts-mode", default="TotalOrMaxSingleEnergy",
                   choices=["TotalEnergy", "MaxSingleEnergy", "TotalOrMaxSingleEnergy"],
                   dest="alerts_mode",
                   help="which cutoff has to fail for a pose to be rejected")
    p.add_argument("--out", help="SDF of the poses that PASS, with the strain "
                                 "values attached as SD fields")
    p.add_argument("--out-rejected", dest="out_rejected",
                   help="SDF of the poses that fail (and any that could not be "
                        "evaluated), so you can look at what was removed")
    p.add_argument("--report", help="CSV of id, pass, strain_total, strain_max_torsion")
    p.add_argument("--workdir", help="keep the intermediate files here")
    p.add_argument("--mayachemtools", help="MayaChemTools directory (else "
                                           "$MAYACHEMTOOLS_DIR, else the usual places)")
    p.set_defaults(func=_strain)


def add_strain_env_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "strain-env", help="Install MayaChemTools (the torsion-strain calculator)")
    sub = p.add_subparsers(dest="strain_env_command", required=True)

    ins = sub.add_parser("install", help="clone MayaChemTools")
    ins.add_argument("--dir", help="where to put it (default ~/mayachemtools "
                                   "or $MAYACHEMTOOLS_DIR)")
    ins.add_argument("--force", action="store_true", help="re-clone over an existing copy")
    ins.set_defaults(func=_install)

    loc = sub.add_parser("where", help="show the installation ChemFlow will use")
    loc.add_argument("--mayachemtools", help="check this directory instead")
    loc.set_defaults(func=_where)
