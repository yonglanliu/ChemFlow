#!/usr/bin/env python
"""Pick the next docking batch from library predictions, skipping what is already docked.

Streams sharded prediction files, drops every compound that already has a label, keeps a
running top-N by acquisition value, and writes a ``batch.smi`` ready for Glide/GNINA.

    python scripts/select_next_batch.py "preds/*.csv" \\
        --exclude training_data.csv labels.csv \\
        --n 1000000 --score-col docking_score_pred --lower-is-better \\
        --uncertainty-col docking_score_unc --kappa 0.5 \\
        --out round2

Acquisition (lower-is-better shown; higher-is-better flips the signs):

    greedy : predicted score
    ucb    : predicted score - kappa * uncertainty   (kappa > 0 prefers uncertain
             compounds, which is what keeps later rounds from collapsing onto the
             chemotype the current model happens to like)

``--per-cluster`` additionally caps how many compounds may come from one Butina cluster.
Clustering runs on the selected batch only (not the library), so it stays affordable;
the script over-selects by ``--oversample`` first so the cap has candidates to draw on.

Memory is bounded: only the running top-N and the exclusion id set are held.
"""

from __future__ import annotations

import argparse
import bz2
import csv
import glob
import gzip
import heapq
import sys
from pathlib import Path


def _open(path: Path):
    name = str(path)
    if name.endswith(".gz"):
        return gzip.open(name, "rt", encoding="utf-8", errors="replace")
    if name.endswith(".bz2"):
        return bz2.open(name, "rt", encoding="utf-8", errors="replace")
    return open(name, encoding="utf-8", errors="replace")


def load_exclude(paths, id_col: str) -> set[str]:
    """Ids already docked — from any CSV with an id column (labels.csv, training_data.csv)."""
    seen: set[str] = set()
    for path in paths:
        p = Path(path)
        if not p.is_file():
            raise SystemExit(f"--exclude file not found: {p}")
        with _open(p) as fh:
            reader = csv.DictReader(fh)
            field = next((c for c in (id_col, "id", "ligand_id", "ID", "name")
                          if reader.fieldnames and c in reader.fieldnames), None)
            if field is None:
                raise SystemExit(f"{p}: no id column (looked for {id_col}, id, ligand_id)")
            n0 = len(seen)
            for row in reader:
                value = (row.get(field) or "").strip()
                if value:
                    seen.add(value)
            print(f"  exclude {p.name}: {len(seen) - n0:,} ids")
    return seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", help="glob of prediction CSVs, e.g. 'preds/*.csv'")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="CSVs of already-docked compounds (their ids are skipped)")
    ap.add_argument("--n", type=int, default=100000, help="batch size to select")
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--smiles-col", default="smiles")
    ap.add_argument("--score-col", required=True, help="predicted score column")
    ap.add_argument("--uncertainty-col", default=None,
                    help="predicted uncertainty / ensemble sd (enables ucb)")
    ap.add_argument("--kappa", type=float, default=0.0,
                    help="weight on uncertainty; 0 = greedy")
    ap.add_argument("--lower-is-better", action="store_true",
                    help="set for docking scores; omit for CNNaffinity")
    ap.add_argument("--per-cluster", type=int, default=0,
                    help="max compounds per Butina cluster (0 = no cap; needs RDKit)")
    ap.add_argument("--cutoff", type=float, default=0.6, help="Butina distance cutoff")
    ap.add_argument("--oversample", type=float, default=3.0,
                    help="select this multiple of --n before the per-cluster cap")
    ap.add_argument("--out", default="next_batch", help="output prefix")
    args = ap.parse_args(argv)

    files = sorted(glob.glob(args.predictions))
    if not files:
        raise SystemExit(f"no files matched {args.predictions!r}")
    print(f"{len(files)} prediction file(s)")

    excluded = load_exclude(args.exclude, args.id_col) if args.exclude else set()
    print(f"excluding {len(excluded):,} already-docked compounds")

    want = int(args.n * args.oversample) if args.per_cluster else args.n
    sign = -1.0 if args.lower_is_better else 1.0       # heap keeps the LARGEST key

    heap: list[tuple[float, str, str, float]] = []      # (key, id, smiles, score)
    n_seen = n_skipped = n_bad = 0
    for path in files:
        with _open(Path(path)) as fh:
            for row in csv.DictReader(fh):
                n_seen += 1
                cid = (row.get(args.id_col) or "").strip()
                if not cid or cid in excluded:
                    n_skipped += 1
                    continue
                try:
                    score = float(row[args.score_col])
                except (KeyError, TypeError, ValueError):
                    n_bad += 1
                    continue
                key = sign * score
                if args.kappa and args.uncertainty_col:
                    try:
                        key += args.kappa * float(row[args.uncertainty_col])
                    except (KeyError, TypeError, ValueError):
                        pass
                item = (key, cid, (row.get(args.smiles_col) or "").strip(), score)
                if len(heap) < want:
                    heapq.heappush(heap, item)
                elif key > heap[0][0]:
                    heapq.heapreplace(heap, item)
        print(f"  {Path(path).name}: {n_seen:,} rows read", end="\r", flush=True)

    print(f"\n{n_seen:,} predictions read | {n_skipped:,} already docked"
          + (f" | {n_bad:,} unparsable" if n_bad else ""))
    if not heap:
        raise SystemExit("nothing selected — check --score-col and --exclude")

    picked = sorted(heap, key=lambda t: -t[0])          # best first
    if args.per_cluster:
        picked = cap_per_cluster(picked, args.n, args.per_cluster, args.cutoff)
    picked = picked[:args.n]

    smi_path, csv_path = Path(f"{args.out}.smi"), Path(f"{args.out}.csv")
    with smi_path.open("w", encoding="utf-8") as fh:
        for _key, cid, smi, _score in picked:
            if smi:
                fh.write(f"{smi}\t{cid}\n")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "smiles", "predicted_score", "acquisition"])
        for key, cid, smi, score in picked:
            w.writerow([cid, smi, score, sign * key])
    missing = sum(1 for _k, _c, s, _s in picked if not s)
    print(f"selected {len(picked):,} -> {smi_path} and {csv_path}"
          + (f"  ({missing:,} without SMILES, omitted from the .smi)" if missing else ""))
    scores = [p[3] for p in picked]
    print(f"predicted score range: {min(scores):.3f} .. {max(scores):.3f}")
    return 0


def cap_per_cluster(picked, n, per_cluster, cutoff):
    """Butina-cluster the shortlist and take at most ``per_cluster`` from each."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, keep = [], []
    for item in picked:
        mol = Chem.MolFromSmiles(item[2]) if item[2] else None
        if mol is not None:
            fps.append(gen.GetFingerprint(mol))
            keep.append(item)
    if len(fps) < 2:
        return picked
    print(f"clustering {len(fps):,} shortlisted compounds (cutoff {cutoff}) …")
    dists = []
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)
    label = {}
    for cid, members in enumerate(clusters):
        for m in members:
            label[m] = cid
    counts: dict[int, int] = {}
    out = []
    for i, item in enumerate(keep):                     # already best-first
        c = label.get(i, -1)
        if counts.get(c, 0) < per_cluster:
            counts[c] = counts.get(c, 0) + 1
            out.append(item)
        if len(out) >= n:
            break
    print(f"  {len(clusters):,} clusters; kept {len(out):,} with <= {per_cluster} each")
    return out


if __name__ == "__main__":
    sys.exit(main())
