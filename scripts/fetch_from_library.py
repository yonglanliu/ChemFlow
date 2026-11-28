#!/usr/bin/env python
"""Pull specific compounds out of a sharded library (Enamine REAL, ZINC) by id.

One streaming pass per shard: every line is read once, and a line is kept only if its id
is in the wanted set. Nothing is held in memory except the wanted ids and the matches, so
it works on the full multi-billion-compound REAL.

    python scripts/fetch_from_library.py round2.csv \\
        --library "screen_db/enamine_real/*.cxsmiles.bz2" -o round2.smi

The wanted ids come from a .csv (an ``id`` column) or a plain text file (one per line).
CXSMILES extension blocks (``SMILES |&1:2,4,r| id``) are stripped, so the output is a
clean ``SMILES<TAB>id`` file ready for docking.

Enamine REAL is shipped split by heavy-atom count and each shard is large, so scanning
them all sequentially takes a while. Run one shard per array task and concatenate:

    #SBATCH --array=0-5
    SHARDS=(screen_db/enamine_real/*.cxsmiles.bz2)
    python scripts/fetch_from_library.py ids.csv \\
        --library "${SHARDS[$SLURM_ARRAY_TASK_ID]}" -o part_${SLURM_ARRAY_TASK_ID}.smi
"""

from __future__ import annotations

import argparse
import bz2
import csv
import glob
import gzip
import sys
import time
from pathlib import Path


def _open(path: str):
    if path.endswith(".bz2"):
        return bz2.open(path, "rt", encoding="utf-8", errors="replace")
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def read_wanted(path: Path, id_col: str) -> set[str]:
    """Ids to pull: a CSV with an id column, or one id per line."""
    text_head = ""
    with _open(str(path)) as fh:
        text_head = fh.readline()
    if "," in text_head or "\t" in text_head:
        with _open(str(path)) as fh:
            reader = csv.DictReader(fh)
            names = reader.fieldnames or []
            field = next((c for c in (id_col, "id", "ligand_id", "ID", "name", "title")
                          if c in names), None)
            if field:
                return {(r.get(field) or "").strip() for r in reader if (r.get(field) or "").strip()}
    with _open(str(path)) as fh:
        return {line.split()[0].strip() for line in fh if line.strip()}


def parse_line(line: str, smiles_col: int, id_col: int):
    """'SMILES[ |cx|]<TAB>id ...' -> (id, smiles), or None."""
    line = line.rstrip("\n")
    if not line.strip():
        return None
    fields = line.split("\t") if "\t" in line else line.split()
    if max(smiles_col, id_col) >= len(fields):
        return None
    smiles = fields[smiles_col].strip().split(" |")[0].strip().split()[0:1]
    cid = fields[id_col].strip()
    if not smiles or not cid or smiles[0].lower() == "smiles":
        return None
    return cid, smiles[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", type=Path, help="CSV (id column) or text file of ids to fetch")
    ap.add_argument("--library", required=True,
                    help="shard path or glob, e.g. 'screen_db/enamine_real/*.cxsmiles.bz2'")
    ap.add_argument("--id-col", default="id", help="id column name when ids is a CSV")
    ap.add_argument("--smiles-column", type=int, default=0, help="column index in the shards")
    ap.add_argument("--id-column", type=int, default=1, help="column index in the shards")
    ap.add_argument("-o", "--output", type=Path, default=Path("fetched.smi"))
    ap.add_argument("--stop-when-found", action="store_true",
                    help="stop scanning a shard once every wanted id has been found")
    args = ap.parse_args(argv)

    if not args.ids.is_file():
        raise SystemExit(
            f"id file not found: {args.ids}  (cwd: {Path.cwd()})\n"
            "  Give a CSV with an 'id' column (e.g. the output of select_next_batch.py)\n"
            "  or a text file with one id per line. To SAMPLE compounds instead of\n"
            "  looking up specific ids, use: chemflow active-learn seed --library enamine_real")
    wanted = read_wanted(args.ids, args.id_col)
    if not wanted:
        raise SystemExit(f"no ids read from {args.ids}")
    print(f"{len(wanted):,} ids wanted")

    shards = sorted(glob.glob(args.library))
    if not shards:
        raise SystemExit(f"no shards matched {args.library!r}")
    print(f"{len(shards)} shard(s) to scan")

    found: dict[str, str] = {}
    started = time.time()
    for shard in shards:
        n_lines = 0
        with _open(shard) as fh:
            for line in fh:
                n_lines += 1
                record = parse_line(line, args.smiles_column, args.id_column)
                if record and record[0] in wanted and record[0] not in found:
                    found[record[0]] = record[1]
                    if args.stop_when_found and len(found) == len(wanted):
                        break
                if n_lines % 5_000_000 == 0:
                    print(f"  {Path(shard).name}: {n_lines:,} lines, "
                          f"{len(found):,}/{len(wanted):,} found "
                          f"({time.time() - started:.0f}s)", flush=True)
        print(f"  {Path(shard).name}: {n_lines:,} lines scanned, {len(found):,} found so far")
        if args.stop_when_found and len(found) == len(wanted):
            print("  every id found — stopping early")
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for cid, smi in found.items():
            fh.write(f"{smi}\t{cid}\n")

    missing = len(wanted) - len(found)
    print(f"\nwrote {len(found):,} compounds -> {args.output}  ({time.time() - started:.0f}s)")
    if missing:
        print(f"WARNING: {missing:,} ids were not found in the library — wrong shard set, "
              "a different REAL release, or ids from elsewhere")
        miss_path = args.output.with_suffix(".missing.txt")
        miss_path.write_text("\n".join(sorted(wanted - set(found))) + "\n", encoding="utf-8")
        print(f"         ids listed in {miss_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
