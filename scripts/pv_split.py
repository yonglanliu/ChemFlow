#!/usr/bin/env python
"""Split a Glide pose-viewer file into a receptor PDB + a ligand SDF for GNINA.

GNINA rescoring needs the two separately: ``-r receptor.pdb -l ligands.sdf``. A
pose-viewer file holds the receptor as entry 1 and the docked poses after it, so this
pulls them apart and carries the Glide scores onto the ligands as SD fields, which
means the GNINA results CSV comes back with ``r_i_docking_score`` alongside the CNN
columns — one table, no join needed.

    $SCHRODINGER/run python3 scripts/pv_split.py vsw_SP_OUT_1_pv.maegz --outdir gnina_in

Writes ``<outdir>/receptor.pdb`` and ``<outdir>/ligands.sdf``.

Hydrogens are kept exactly as Glide produced them. Do not route the ligands through a
tool that strips them (GNINA's own output does) before anything force-field based such
as MM-GBSA. A truncated .maegz is read as far as it goes and reported.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def read_entries(pv: Path):
    """Yield (index, structure); stops cleanly on a truncated file."""
    from schrodinger import structure

    reader = structure.StructureReader(str(pv))
    index = 0
    while True:
        try:
            st = next(reader)
        except StopIteration:
            return
        except Exception as exc:
            print(f"WARNING: {pv.name} ends early after {index} entries: {exc}")
            return
        yield index, st
        index += 1


def clean_title(raw: str) -> str:
    """Recover the compound id from a title mangled by a CXSMILES-built file."""
    name = str(raw or "").strip()
    if "\t" in name:
        name = name.rpartition("\t")[2].strip()
    if name.startswith("|"):
        close = name.find("|", 1)
        if close != -1:
            name = name[close + 1:].strip()
        parts = name.split()
        name = parts[-1] if parts else name
    return name


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose_viewer", type=Path, help="Glide pose-viewer .maegz")
    ap.add_argument("--outdir", type=Path, default=Path("."))
    ap.add_argument("--receptor-name", default="receptor.pdb")
    ap.add_argument("--ligands-name", default="ligands.sdf")
    ap.add_argument("--best-only", action="store_true",
                    help="keep only the first (best) pose per compound")
    args = ap.parse_args(argv)

    if not args.pose_viewer.is_file():
        raise SystemExit(f"pose-viewer file not found: {args.pose_viewer}")

    from schrodinger import structure

    args.outdir.mkdir(parents=True, exist_ok=True)
    receptor_path = args.outdir / args.receptor_name
    ligands_path = args.outdir / args.ligands_name

    seen: set[str] = set()
    n_lig = n_dup = 0
    writer = structure.StructureWriter(str(ligands_path))
    try:
        for index, st in read_entries(args.pose_viewer):
            if index == 0:                              # entry 1 = the receptor
                st.write(str(receptor_path), format="pdb")
                n_rec_atoms = st.atom_total
                n_rec_h = sum(1 for a in st.atom if a.element == "H")
                print(f"receptor: {st.title}  {n_rec_atoms:,} atoms "
                      f"({n_rec_h:,} H) -> {receptor_path}")
                if n_rec_h == 0:
                    print("  WARNING: the receptor has NO hydrogens — prepare it before "
                          "any force-field step (GNINA tolerates this, MM-GBSA will not)")
                continue
            title = clean_title(st.title)
            if title and title != st.title:
                st.title = title
            if args.best_only:
                if title in seen:
                    n_dup += 1
                    continue
                seen.add(title)
            writer.append(st)
            n_lig += 1
    finally:
        writer.close()

    print(f"ligands: {n_lig:,} pose(s)"
          + (f", {n_dup:,} extra poses dropped (--best-only)" if n_dup else "")
          + f" -> {ligands_path}")

    first = next(structure.StructureReader(str(ligands_path)), None)
    if first is not None:
        n_h = sum(1 for a in first.atom if a.element == "H")
        keys = [k for k in first.property
                if not k.startswith(("s_m_", "i_m_", "r_m_", "b_m_"))]
        print(f"first ligand: {first.title}  {first.atom_total} atoms ({n_h} H)")
        print(f"  carried properties: {', '.join(keys[:8])}"
              + (" …" if len(keys) > 8 else ""))
        if n_h == 0:
            print("  WARNING: ligands have no hydrogens — check the pose-viewer source")

    print("\nNext: GNINA rescoring of these poses, e.g.")
    print(f"  chemflow alchemfold dock-batch --engine gnina --ligands {ligands_path} \\")
    print(f"      --receptor {receptor_path} --out gnina_scores.csv --workdir gnina_run \\")
    print("      --gnina-mode score")
    return 0


if __name__ == "__main__":
    sys.exit(main())
