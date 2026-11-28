"""``chemflow properties`` — RDKit properties, alerts and the property window.

    chemflow properties poses.sdf                          # annotate only
    chemflow properties poses.sdf --out annotated.sdf      # ... and tag the poses
    chemflow properties poses.sdf --max-mw 500 --drop-reactive \\
        --out passed.sdf --out-rejected failed.sdf
    chemflow properties hits.csv --smiles-column SMILES    # from a table instead

Computes MW, cLogP, TPSA, HBD, HBA, rotatable bonds, rings, aromatic rings,
Fsp3, heavy atoms, QED, the Bemis-Murcko scaffold, canonical SMILES and the
PAINS / Brenk alerts. Every column goes to the CSV *and* onto the records of
``--out``, so the annotated poses sort and filter directly in Maestro or PyMOL.

Brenk matches are split by ``Brenk_class``: ``reactive`` (acid halides,
aldehydes, Michael acceptors, epoxides, quinones, thiols ...) is worth dropping
from a purchase list; ``flag`` (aniline, nitro, catechol, long chains) is a
developability note and is recorded, never acted on unless you ask.

Nothing is thrown away silently: every compound keeps a ``fails`` column naming
the limits it broke, and with no limits the command simply annotates.

Pipeline: docking + rescoring -> ``chemflow strain`` -> THIS -> selection.
"""

from __future__ import annotations

import argparse
import csv as _csv
import sys
from pathlib import Path

from chemflow.selection import properties as prop


def _is_table(path: Path) -> bool:
    return path.suffix.lower() in {".csv", ".tsv", ".smi", ".txt"}


def _read_table(path: Path, column: str | None):
    """(names, smiles) from a CSV/TSV with a header, or a two-column .smi."""
    delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
    text = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if not text:
        return [], []
    if path.suffix.lower() in {".smi", ".txt"} and delimiter not in text[0]:
        names, smiles = [], []
        for line in text:
            parts = line.split()
            if not parts:
                continue
            smiles.append(parts[0])
            names.append(parts[1] if len(parts) > 1 else "")
        return names, smiles
    rows = list(_csv.DictReader(text, delimiter=delimiter))
    if not rows:
        return [], []
    header = list(rows[0])
    if column is None:
        for candidate in ("SMILES", "smiles", "Smiles", "canonical_smiles"):
            if candidate in header:
                column = candidate
                break
    if column is None or column not in header:
        raise SystemExit(f"no SMILES column in {path.name} "
                         f"(have: {', '.join(header)}); pass --smiles-column")
    ident = next((c for c in ("ligand_id", "ID", "id", "Name", "name", "Title")
                  if c in header), None)
    return ([r.get(ident, "") for r in rows] if ident else [""] * len(rows),
            [r[column] for r in rows])


def _properties(args: argparse.Namespace) -> int:
    source = Path(args.input).expanduser()
    if not source.exists():
        print(f"not found: {source}", file=sys.stderr)
        return 1

    limits = prop.window(max_mw=args.max_mw, max_tpsa=args.max_tpsa,
                         max_clogp=args.max_clogp, max_rotb=args.max_rotb,
                         max_hbd=args.max_hbd, min_qed=args.min_qed,
                         drop_pains=args.drop_pains, drop_brenk=args.drop_brenk,
                         drop_reactive=args.drop_reactive)
    alerts = not args.no_alerts

    if _is_table(source):
        if args.out or args.out_rejected:
            print("--out / --out-rejected need an SDF input (they copy poses)",
                  file=sys.stderr)
            return 1
        names, smiles = _read_table(source, args.smiles_column)
        rows = prop.describe_smiles(smiles, limits=limits, alerts=alerts, names=names)
        summary = prop.Summary(
            total=len(rows),
            failed=sum(1 for r in rows if r["fails"]),
            pains=sum(1 for r in rows if r["PAINS"]),
            reactive=sum(1 for r in rows if r["Brenk_class"] == "reactive"),
            flagged=sum(1 for r in rows if r["Brenk_class"] == "flag"))
        summary.passed = summary.total - summary.failed
        prop.write_csv(rows, args.csv)
    else:
        rows, summary = prop.annotate_sdf(
            source, csv_path=args.csv, out=args.out, out_rejected=args.out_rejected,
            limits=limits, alerts=alerts,
            progress=lambda n: print(f"  {n:,} …", flush=True))

    for line in summary.lines():
        print(line)
    print(f"wrote {args.csv}")
    if args.out:
        print(f"  passing  -> {args.out}")
    if args.out_rejected:
        print(f"  rejected -> {args.out_rejected}")
    if not any(v for k, v in limits.items() if k not in ("pains", "brenk", "reactive")) \
            and not (args.drop_pains or args.drop_brenk or args.drop_reactive):
        print("\nNo limits were given, so nothing was rejected — the run only "
              "annotated.\nAdd e.g. --max-mw 500 --drop-reactive to apply a window.")
    return 0


def add_properties_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "properties",
        help="RDKit properties, PAINS/Brenk alerts and the property window")
    p.add_argument("input", help="SDF of poses, or a CSV/TSV/SMI with a SMILES column")
    p.add_argument("--csv", default="properties.csv", help="table of every compound")
    p.add_argument("--smiles-column", dest="smiles_column",
                   help="column holding the SMILES (tables only; guessed otherwise)")
    p.add_argument("--out", help="SDF of the compounds that pass, with every "
                                 "property attached as an SD field")
    p.add_argument("--out-rejected", dest="out_rejected",
                   help="SDF of the ones that fail, so you can see what went")
    p.add_argument("--max-mw", type=float, default=None, dest="max_mw")
    p.add_argument("--max-tpsa", type=float, default=None, dest="max_tpsa")
    p.add_argument("--max-clogp", type=float, default=None, dest="max_clogp")
    p.add_argument("--max-rotb", type=int, default=None, dest="max_rotb")
    p.add_argument("--max-hbd", type=int, default=None, dest="max_hbd")
    p.add_argument("--min-qed", type=float, default=None, dest="min_qed")
    p.add_argument("--drop-reactive", action="store_true", dest="drop_reactive",
                   help="FAIL compounds whose Brenk alert is a reactive group "
                        "(acid halide, aldehyde, Michael acceptor, epoxide, "
                        "quinone, thiol ...). Developability flags such as "
                        "aniline or nitro are kept")
    p.add_argument("--drop-pains", action="store_true", dest="drop_pains",
                   help="FAIL compounds matching a PAINS substructure")
    p.add_argument("--drop-brenk", action="store_true", dest="drop_brenk",
                   help="FAIL every Brenk match, reactive or not (strict — in "
                        "catalogue space this removes a large share of the pool)")
    p.add_argument("--no-alerts", action="store_true",
                   help="skip the substructure catalogues entirely (faster)")
    p.set_defaults(func=_properties)
