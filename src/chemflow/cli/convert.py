"""``chemflow convert`` — file-format conversions.

    chemflow convert gpv2sdf docking_pv            # reads docking_pv.maegz
    chemflow convert gpv2sdf docking_pv.maegz      # same
    chemflow convert gpv2sdf docking_pv --out scores.csv

``gpv2sdf`` takes a Glide pose-viewer file (``<input>.maegz``; entry 1 is the
receptor, the rest are docked ligands) and writes, next to it:

    <input>.csv   ligand_id, smiles, docking_score, glide_score   (--out overrides)
    <input>.sdf   docked poses
    <input>.pdb   the receptor (first entry)

Needs Schrodinger (``$SCHRODINGER``; ``module load schrodinger`` on the cluster).
This is the CLI form of scripts/glide_pv_to_sdf.sh.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Runs under `$SCHRODINGER/run python3` (the Schrodinger API is not importable
# from the chemflow env), so it is kept as a self-contained script.
_SCHRODINGER_SCRIPT = r'''
import csv, subprocess, sys, tempfile, shutil
from pathlib import Path
from schrodinger import structure

pv, out_csv, out_sdf, out_pdb, sch = sys.argv[1:6]
conv = str(Path(sch) / "utilities" / "structconvert")
tmp = Path(tempfile.mkdtemp())
try:
    # 1. receptor (first entry) and ligands, tolerant of a truncated file
    reader = structure.StructureReader(pv)
    n = 0
    with structure.StructureWriter(str(tmp / "ligands.maegz")) as w:
        while True:
            try:
                st = next(reader)
            except StopIteration:
                break
            except Exception as exc:
                print(f"  file ends early after {n} entries: {exc}")
                break
            n += 1
            if n == 1:
                st.write(str(tmp / "receptor.maegz"))
            else:
                w.append(st)
    print(f"  {n - 1} ligands read")
    if n < 1:
        sys.exit("no structures in " + pv)

    # 2. receptor PDB, ligand SMILES + SDF
    subprocess.run([conv, str(tmp / "receptor.maegz"), out_pdb], check=True)
    subprocess.run([conv, str(tmp / "ligands.maegz"), str(tmp / "ligands.smi")], check=True)
    subprocess.run([conv, str(tmp / "ligands.maegz"), out_sdf], check=True)

    # 3. id, smiles, docking score, glide score
    def parse_smi_line(line):
        line = line.rstrip("\n")
        if not line.strip():
            return None
        if "\t" in line:
            left, _, right = line.rpartition("\t")
            smi_field, title = left.strip(), right.strip()
        else:
            parts = line.split()
            if len(parts) < 2:
                return None
            title, smi_field = parts[-1], " ".join(parts[:-1])
        smiles = smi_field.split(" |")[0].strip()
        return (title, smiles) if title and smiles else None

    smiles = {}
    for line in open(tmp / "ligands.smi"):
        rec = parse_smi_line(line)
        if rec:
            smiles[rec[0]] = rec[1]
    print(f"  {len(smiles)} SMILES parsed")

    reader = structure.StructureReader(pv)
    with open(out_csv, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["ligand_id", "smiles", "docking_score", "glide_score"])
        i = cnt = missing = 0
        while True:
            try:
                st = next(reader)
            except Exception:
                break
            i += 1
            if i == 1:
                continue
            smi = smiles.get(st.title, "")
            missing += not smi
            p = st.property
            wr.writerow([st.title, smi, p.get("r_i_docking_score", ""),
                         p.get("r_i_glide_gscore", "")])
            cnt += 1
    print(cnt, "ligands ->", out_csv, f"({missing} without SMILES)" if missing else "")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
'''


def _gpv2sdf(args: argparse.Namespace) -> int:
    stem = args.input[:-6] if args.input.endswith(".maegz") else args.input
    pv = Path(stem + ".maegz")
    if not pv.is_file():
        print(f"error: {pv} not found", file=sys.stderr)
        return 1
    sch = os.environ.get("SCHRODINGER", "").strip()
    runner = Path(sch) / "run" if sch else None
    if runner is None or not runner.exists():
        print("error: $SCHRODINGER is not set (try `module load schrodinger`)",
              file=sys.stderr)
        return 1

    out_csv = args.out or stem + ".csv"
    out_sdf, out_pdb = stem + ".sdf", stem + ".pdb"
    proc = subprocess.run(
        [str(runner), "python3", "-", str(pv), out_csv, out_sdf, out_pdb, sch],
        input=_SCHRODINGER_SCRIPT, text=True)
    if proc.returncode != 0:
        return proc.returncode
    print(f"wrote {out_csv}, {out_sdf} and {out_pdb}")
    return 0


def add_convert_parser(subparsers) -> None:
    p = subparsers.add_parser("convert", help="File-format conversions")
    sub = p.add_subparsers(dest="convert_command", required=True)

    g = sub.add_parser(
        "gpv2sdf",
        help="Glide pose-viewer .maegz -> scores CSV + poses SDF + receptor PDB")
    g.add_argument("input", help="Glide docking result, <input>.maegz "
                                 "(the extension is optional)")
    g.add_argument("--out", help="scores CSV (default: <input>.csv); the .sdf and "
                                 ".pdb always follow <input>")
    g.set_defaults(func=_gpv2sdf)
