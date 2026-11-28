#!/usr/bin/env python
"""Glide pose-viewer -> training dataset (append one docking round at a time).

After every Glide round, pull ``id, smiles, docking_score, glide_score`` out of the
pose-viewer file and merge them into a growing CSV that the surrogate model trains on::

    $SCHRODINGER/run python3 scripts/glide_pv_to_dataset.py round3_pv.maegz \\
        --dataset training_data.csv --round 3

The dataset is keyed on compound id, so re-running is safe: a compound already in the
file is updated according to ``--keep`` (default: keep whichever pose scored better)
rather than duplicated. Entry 1 of a pose-viewer file is the receptor and is skipped.

A truncated .maegz (killed job, full disk) is read as far as it goes and reported,
instead of raising — you keep the compounds that were written.

Run it with ``$SCHRODINGER/run python3`` so the Schrodinger API is importable.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

FIELDS = ["id", "smiles", "docking_score", "glide_score", "round", "source"]
# Glide writes the ranking score under either name; the docking score equals GlideScore
# unless Epik state penalties were applied, in which case it includes the penalty.
DOCK_KEYS = ("r_i_docking_score",)
GSCORE_KEYS = ("r_i_glide_gscore", "r_glide_gscore")


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_poses(pv: Path):
    """Yield every ligand structure in a pose-viewer file, skipping the receptor.

    Stops cleanly (with a message) if the file is truncated.
    """
    from schrodinger import structure

    reader = structure.StructureReader(str(pv))
    index = 0
    while True:
        try:
            st = next(reader)
        except StopIteration:
            break
        except Exception as exc:                      # truncated / corrupt file
            print(f"  WARNING: {pv.name} ends early after {index} entries: {exc}")
            break
        index += 1
        if index == 1:                                # entry 1 = receptor
            continue
        yield st


def smiles_for(pv: Path, schrodinger: Path) -> dict[str, str]:
    """SMILES per compound id, via structconvert on a ligand-only copy."""
    from schrodinger import structure

    with tempfile.TemporaryDirectory() as tmp:
        ligands = Path(tmp) / "ligands.maegz"
        smi = Path(tmp) / "ligands.smi"
        with structure.StructureWriter(str(ligands)) as w:
            for st in read_poses(pv):
                w.append(st)
        subprocess.run([str(schrodinger / "utilities" / "structconvert"),
                        str(ligands), str(smi)], check=True,
                       stdout=subprocess.DEVNULL)
        out = {}
        for line in smi.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                out[parts[1]] = parts[0]              # 'SMILES title'
        return out


def extract(pv: Path, schrodinger: Path, round_label: str) -> dict[str, dict]:
    smiles = smiles_for(pv, schrodinger)
    rows: dict[str, dict] = {}
    for st in read_poses(pv):
        prop = st.property
        dock = next((prop[k] for k in DOCK_KEYS if k in prop), "")
        gscore = next((prop[k] for k in GSCORE_KEYS if k in prop), "")
        rows[st.title] = {"id": st.title, "smiles": smiles.get(st.title, ""),
                          "docking_score": dock, "glide_score": gscore,
                          "round": round_label, "source": pv.name}
    return rows


def load_dataset(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8") as fh:
        return {r["id"]: r for r in csv.DictReader(fh) if r.get("id")}


def better(new: dict, old: dict) -> bool:
    """True if ``new`` has the better (more negative) score. Missing scores never win."""
    n = _float(new.get("docking_score")) or _float(new.get("glide_score"))
    o = _float(old.get("docking_score")) or _float(old.get("glide_score"))
    if n is None:
        return False
    if o is None:
        return True
    return n < o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pose_viewer", nargs="+", type=Path,
                    help="Glide pose-viewer file(s) (.maegz) from this round")
    ap.add_argument("--dataset", type=Path, default=Path("training_data.csv"),
                    help="CSV to create or append to (default: training_data.csv)")
    ap.add_argument("--round", default="", help="round label written to the 'round' column")
    ap.add_argument("--keep", choices=["best", "new", "old"], default="best",
                    help="when a compound is already in the dataset: keep the better score "
                         "(default), always take the new row, or never overwrite")
    ap.add_argument("--schrodinger", type=Path, default=None,
                    help="$SCHRODINGER (default: from the environment)")
    args = ap.parse_args(argv)

    import os

    schrodinger = args.schrodinger or Path(os.environ.get("SCHRODINGER", ""))
    if not (schrodinger / "utilities" / "structconvert").is_file():
        raise SystemExit("$SCHRODINGER is not set (or --schrodinger is wrong): "
                         "structconvert not found")

    dataset = load_dataset(args.dataset)
    print(f"Dataset {args.dataset}: {len(dataset)} compounds before")

    added = updated = skipped = 0
    for pv in args.pose_viewer:
        if not pv.is_file():
            raise SystemExit(f"pose-viewer file not found: {pv}")
        rows = extract(pv, schrodinger, args.round or pv.stem)
        print(f"  {pv.name}: {len(rows)} ligands")
        for cid, row in rows.items():
            if cid not in dataset:
                dataset[cid] = row
                added += 1
            elif args.keep == "new" or (args.keep == "best" and better(row, dataset[cid])):
                dataset[cid] = row
                updated += 1
            else:
                skipped += 1

    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    with args.dataset.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        for cid in sorted(dataset):
            writer.writerow(dataset[cid])

    no_smiles = sum(1 for r in dataset.values() if not r.get("smiles"))
    print(f"Added {added}, updated {updated}, kept existing {skipped}")
    print(f"Dataset {args.dataset}: {len(dataset)} compounds total"
          + (f"  ({no_smiles} without SMILES)" if no_smiles else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
