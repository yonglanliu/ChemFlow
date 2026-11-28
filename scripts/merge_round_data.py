#!/usr/bin/env python
"""Merge a round's scores into the growing training dataset.

Joins any number of per-round score tables on the compound id, drops duplicates and
unusable rows, and appends the result to the dataset the surrogate trains on:

    python scripts/merge_round_data.py \\
        --scores round1/glide_scores.csv round1/gnina_scores.csv \\
        --dataset training_data.csv --round 1

Cleaning, in order, each step reported:

  * rows with no SMILES                      -> dropped (nothing to train on)
  * rows with no value for ANY target        -> dropped (nothing to learn from)
  * duplicate ids within the round           -> best primary score kept
  * duplicate canonical SMILES               -> best primary score kept (optional,
                                                needs RDKit: --dedup-structure)
  * ids already in the dataset               -> updated or kept, per --keep

A row missing SOME targets is kept: Chemprop masks absent targets per task, so a
compound with a docking score but no CNNscore still trains the docking task. Only
rows missing every target are useless.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ID_NAMES = ("id", "ligand_id", "ID", "name", "title", "compound_id")
SMILES_NAMES = ("smiles", "SMILES", "smi", "canonical_smiles")


def _float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_table(path: Path) -> dict[str, dict]:
    """One score table -> {id: row}. Later columns win on a repeated id."""
    rows: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        id_key = next((c for c in ID_NAMES if c in names), None)
        if id_key is None:
            raise SystemExit(f"{path}: no id column (looked for {list(ID_NAMES)})")
        smi_key = next((c for c in SMILES_NAMES if c in names), None)
        for row in reader:
            cid = (row.get(id_key) or "").strip()
            if not cid:
                continue
            clean = {"id": cid}
            if smi_key:
                clean["smiles"] = (row.get(smi_key) or "").strip()
            for k, v in row.items():
                if k in (id_key, smi_key) or k is None:
                    continue
                value = (v or "").strip()
                if value != "":
                    clean[k] = value
            rows[cid] = {**rows.get(cid, {}), **clean}
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", nargs="+", required=True, type=Path,
                    help="this round's score CSVs (Glide, GNINA, …) joined on id")
    ap.add_argument("--dataset", type=Path, default=Path("training_data.csv"),
                    help="dataset to create or append to")
    ap.add_argument("--targets", nargs="*",
                    default=["docking_score", "glide_gscore", "cnn_score", "cnn_affinity"],
                    help="columns that count as targets (a row needs at least one)")
    ap.add_argument("--primary", default="docking_score",
                    help="column used to break ties between duplicates")
    ap.add_argument("--primary-lower-is-better", action="store_true", default=True)
    ap.add_argument("--higher-is-better", dest="primary_lower_is_better",
                    action="store_false")
    ap.add_argument("--round", default="", help="value for the 'round' column")
    ap.add_argument("--keep", choices=["best", "new", "old"], default="best",
                    help="when an id is already in the dataset")
    ap.add_argument("--dedup-structure", action="store_true",
                    help="also drop duplicate canonical SMILES (needs RDKit)")
    args = ap.parse_args(argv)

    merged: dict[str, dict] = {}
    for path in args.scores:
        if not path.is_file():
            raise SystemExit(f"score file not found: {path}")
        table = read_table(path)
        print(f"  {path.name}: {len(table):,} rows")
        for cid, row in table.items():
            merged.setdefault(cid, {}).update(row)
    print(f"joined on id: {len(merged):,} compounds")

    # ---- clean
    no_smiles = [c for c, r in merged.items() if not r.get("smiles")]
    for cid in no_smiles:
        del merged[cid]
    no_target = [c for c, r in merged.items()
                 if not any(_float(r.get(t)) is not None for t in args.targets)]
    for cid in no_target:
        del merged[cid]
    print(f"  dropped {len(no_smiles):,} without SMILES, "
          f"{len(no_target):,} without any target value")
    if not merged:
        raise SystemExit("nothing left after cleaning — check --targets names")

    if args.dedup_structure:
        from rdkit import Chem

        by_canon: dict[str, str] = {}
        drop: list[str] = []
        for cid, row in merged.items():
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                drop.append(cid)
                continue
            canon = Chem.MolToSmiles(mol)
            first = by_canon.get(canon)
            if first is None:
                by_canon[canon] = cid
                continue
            keep_new = better(merged[cid], merged[first], args.primary,
                              args.primary_lower_is_better)
            drop.append(first if keep_new else cid)
            if keep_new:
                by_canon[canon] = cid
        for cid in drop:
            merged.pop(cid, None)
        print(f"  dropped {len(drop):,} duplicate/unparsable structures")

    for row in merged.values():
        row.setdefault("round", args.round)

    # ---- merge into the dataset
    dataset: dict[str, dict] = {}
    if args.dataset.is_file():
        with args.dataset.open(newline="", encoding="utf-8") as fh:
            dataset = {r["id"]: r for r in csv.DictReader(fh) if r.get("id")}
    print(f"dataset {args.dataset}: {len(dataset):,} compounds before")

    added = updated = kept = 0
    for cid, row in merged.items():
        if cid not in dataset:
            dataset[cid] = row
            added += 1
        elif args.keep == "new" or (args.keep == "best" and better(
                row, dataset[cid], args.primary, args.primary_lower_is_better)):
            dataset[cid] = {**dataset[cid], **row}
            updated += 1
        else:
            kept += 1

    columns = ["id", "smiles"]
    for row in dataset.values():
        for k in row:
            if k not in columns:
                columns.append(k)
    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    with args.dataset.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for cid in sorted(dataset):
            w.writerow(dataset[cid])

    print(f"  added {added:,}, updated {updated:,}, kept existing {kept:,}")
    print(f"dataset {args.dataset}: {len(dataset):,} compounds total")
    for target in args.targets:
        n = sum(1 for r in dataset.values() if _float(r.get(target)) is not None)
        if n:
            print(f"  {target:16s} {n:,} labelled ({n / len(dataset):.0%})")
    return 0


def better(new: dict, old: dict, primary: str, lower_is_better: bool) -> bool:
    n, o = _float(new.get(primary)), _float(old.get(primary))
    if n is None:
        return False
    if o is None:
        return True
    return n < o if lower_is_better else n > o


if __name__ == "__main__":
    sys.exit(main())
