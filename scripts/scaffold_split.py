#!/usr/bin/env python
"""Scaffold split a compound CSV into train / validation (and, if asked, test).

Groups molecules by Bemis-Murcko scaffold and keeps every scaffold wholly inside one
split, so the test set contains chemotypes the model has never seen. That is a much
harder — and much more honest — estimate of how a surrogate will do on a fresh library
than a random split, where near-identical analogues straddle the boundary.

    python scripts/scaffold_split.py pde4b_all.csv --outdir splits \\
        --targets docking_score cnn_score

Default sizes are 80/10/10. Assignment is deterministic: scaffold groups are sorted
largest first and each is given to whichever split is furthest below its quota, so the
big common scaffolds land in train and the rare ones spread across val/test.
``--balanced`` instead shuffles groups larger than half a split (Chemprop's scheme),
which trades a little determinism for more similar size distributions.

Needs RDKit (present in the ``chemflow`` env).
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str | None:
    """Bemis-Murcko scaffold SMILES, or None if the molecule cannot be parsed.

    An acyclic molecule has an empty scaffold; those are grouped together under "" so
    they do not each become their own singleton group.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        return None


def scaffold_groups(smiles_list, include_chirality=False):
    """``({scaffold: [row index, ...]}, [unparsable row index, ...])``."""
    groups: dict[str, list[int]] = defaultdict(list)
    bad: list[int] = []
    for i, smi in enumerate(smiles_list):
        scaffold = murcko_scaffold(smi, include_chirality)
        if scaffold is None:
            bad.append(i)
        else:
            groups[scaffold].append(i)
    return groups, bad


def assign(groups: dict[str, list[int]], sizes, n_total, balanced=False, seed=0):
    """Place whole scaffold groups into as many buckets as ``sizes`` asks for."""
    quota = [s * n_total for s in sizes]
    n_bucket = len(sizes)
    buckets: list[list[int]] = [[] for _ in range(n_bucket)]
    counts = [0] * n_bucket

    ordered = sorted(groups.values(), key=len, reverse=True)
    if balanced:
        # Chemprop's scheme: only the big groups are placed largest-first; the rest are
        # shuffled, which evens out the size distribution across splits.
        rng = random.Random(seed)
        big_cut = max(quota[1:]) / 2
        big = [g for g in ordered if len(g) > big_cut]
        small = [g for g in ordered if len(g) <= big_cut]
        rng.shuffle(small)
        ordered = big + small

    for group in ordered:
        # the split furthest below its quota takes the group
        target = min(range(n_bucket),
                     key=lambda k: (counts[k] - quota[k]) / max(1.0, quota[k]))
        buckets[target].extend(group)
        counts[target] += len(group)
    return buckets


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="input CSV (one row per compound)")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--id-col", default="ligand_id")
    ap.add_argument("--outdir", type=Path, default=Path("splits"))
    ap.add_argument("--sizes", type=float, nargs="+", default=(0.9, 0.1),
                    metavar="FRACTION",
                    help="TRAIN VAL, or TRAIN VAL TEST for a held-out set. Default "
                         "0.9 0.1: in an active-learning loop the next round's batch "
                         "is already an unbiased test set — it was scored before the "
                         "answers existed — so a static test split just costs "
                         "expensive labelled compounds. Ask for a third fraction only "
                         "when you need ROUND-TO-ROUND comparability, and then keep "
                         "the same one frozen across rounds.")
    ap.add_argument("--balanced", action="store_true",
                    help="shuffle the smaller scaffold groups (Chemprop-style)")
    ap.add_argument("--include-chirality", action="store_true",
                    help="treat stereoisomers as different scaffolds")
    ap.add_argument("--targets", nargs="*", default=[],
                    help="columns to summarise per split, to check they are comparable")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if not 2 <= len(args.sizes) <= 3:
        raise SystemExit("--sizes takes TRAIN VAL, or TRAIN VAL TEST")
    sizes = [s / sum(args.sizes) for s in args.sizes]
    names = ("train", "val", "test")[:len(sizes)]
    df = pd.read_csv(args.csv)
    if args.smiles_col not in df.columns:
        raise SystemExit(f"no '{args.smiles_col}' column in {args.csv} "
                         f"(columns: {list(df.columns)[:10]})")
    print(f"{len(df):,} compounds from {args.csv}")

    groups, bad = scaffold_groups(df[args.smiles_col].tolist(), args.include_chirality)
    if bad:
        print(f"  WARNING: {len(bad)} SMILES could not be parsed and are dropped")
        df = df.drop(index=bad).reset_index(drop=True)
        groups, _ = scaffold_groups(df[args.smiles_col].tolist(), args.include_chirality)

    singles = sum(1 for g in groups.values() if len(g) == 1)
    biggest = max(groups.values(), key=len)
    print(f"  {len(groups):,} distinct Murcko scaffolds "
          f"({singles:,} seen once, largest group {len(biggest):,} compounds)")

    buckets = assign(groups, sizes, len(df), balanced=args.balanced, seed=args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)

    scaffolds = pd.Series(
        [murcko_scaffold(s, args.include_chirality) for s in df[args.smiles_col]])
    frames = {}
    for name, idx in zip(names, buckets):
        part = df.iloc[sorted(idx)].copy()
        part.insert(1, "scaffold", scaffolds.iloc[sorted(idx)].values)
        out = args.outdir / f"{name}.csv"
        part.to_csv(out, index=False)
        frames[name] = part
        print(f"  {name:5s} {len(part):6,} compounds ({len(part)/len(df):5.1%})  "
              f"{part['scaffold'].nunique():5,} scaffolds -> {out}")

    # A scaffold in two splits would mean leakage; this must print 0.
    sets = {k: set(v["scaffold"]) for k, v in frames.items()}
    overlap = set()
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap |= sets[a] & sets[b]
    print(f"  scaffolds shared between splits: {len(overlap)}"
          + ("  <-- LEAKAGE" if overlap else "  (clean)"))

    for col in args.targets:
        if col in df.columns:
            print(f"\n  {col}")
            for name, part in frames.items():
                s = pd.to_numeric(part[col], errors="coerce")
                print(f"    {name:5s} n={len(s):6,}  mean {s.mean():8.3f}  "
                      f"sd {s.std():7.3f}  min {s.min():8.3f}  max {s.max():8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
