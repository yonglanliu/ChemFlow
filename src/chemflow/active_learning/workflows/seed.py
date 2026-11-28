"""Seed (round-0) compound selection for active-learning screening.

Round 0 has no surrogate yet, so the seed is chosen by EXPLORATION (coverage),
not prediction. Three methods, selected by ``method``:

  * "random"   — fast random byte-offset sample across the shards.
  * "diverse"  — (DEFAULT) random oversample -> Morgan fingerprints -> RDKit
                 MaxMin pick of the most diverse ``n`` (best scaffold coverage).
  * "scaffold" — random oversample -> Butina cluster -> one representative per
                 cluster (alternative diversity flavor).

An optional ``include_file`` (.smi 'SMILES id' / bare SMILES, or a .csv/.tsv that MUST
have a SMILES column) force-includes
specific compounds in the seed - a reference series, in-house compounds, literature
hits. They are NOT treated as actives: like every other seed compound they are simply
scored by the oracle, and the surrogate learns from that score.

RDKit is imported lazily; if it's missing, "diverse"/"scaffold" fall back to
"random" with a warning. All shard parsing matches the loop (SMILES col / id col;
header skipped; CXSMILES '|...|' blocks stripped).
"""

from __future__ import annotations

import bz2
import gzip
import os
import random
import sys
import time
from pathlib import Path


def _open_text(path):
    """Open a shard as text, transparently decompressing .bz2 / .gz."""
    p = str(path)
    if p.endswith(".bz2"):
        return bz2.open(p, "rt", encoding="utf-8", errors="replace")
    if p.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return open(p, encoding="utf-8", errors="replace")


def _is_compressed(path) -> bool:
    p = str(path)
    return p.endswith(".bz2") or p.endswith(".gz")


# A library shard is either a SMILES TABLE (one compound per line, SMILES and id
# in columns — .smi/.cxsmiles/.txt/.csv, optionally .bz2/.gz) or an SDF. Everything
# else is refused rather than parsed into nonsense: read line-by-line, a molfile
# yields "compounds" named END and 1, which is far worse than an error.
_SDF_SUFFIXES = (".sdf", ".sd", ".mol")
# A .csv/.tsv library is read BY HEADER, not by column position: it must name its
# SMILES column. (Enamine .cxsmiles is a tab table with fixed columns and keeps the
# positional reader.)
_CSV_SUFFIXES = (".csv", ".tsv", ".tab")
_UNREADABLE_SUFFIXES = (".mol2", ".mae", ".maegz", ".pdb", ".pdbqt")

# Where an SDF keeps the compound id, in order of preference. The title line
# (_Name) wins when it is not blank; vendor SDFs often leave it empty and put the
# catalogue number in a property instead.
_SDF_ID_PROPS = ("id", "ID", "Name", "name", "title", "Title", "catalog_id",
                 "Catalog ID", "catalogue_id", "compound_id", "idnumber", "ID_Number",
                 "zinc_id", "ZINC_ID")


def _bare_suffix(path) -> str:
    """The suffix with any compression extension removed: a.sdf.gz -> '.sdf'."""
    name = str(path)
    for z in (".bz2", ".gz", ".zst"):
        if name.endswith(z):
            name = name[: -len(z)]
    return Path(name).suffix.lower()


def is_sdf(path) -> bool:
    return _bare_suffix(path) in _SDF_SUFFIXES


def is_csv(path) -> bool:
    return _bare_suffix(path) in _CSV_SUFFIXES


def needs_conversion(path) -> bool:
    """True for formats that are read into a SMILES table before the screen runs."""
    return is_sdf(path) or is_csv(path)


def check_library_format(shards) -> None:
    """Raise if a shard is a format the library readers cannot handle at all."""
    bad = [Path(str(s)).name for s in shards
           if _bare_suffix(s) in _UNREADABLE_SUFFIXES]
    if bad:
        raise ValueError(
            f"{len(bad)} library shard(s) are in a format the screen cannot read: "
            f"{', '.join(bad[:3])}" + (" …" if len(bad) > 3 else "") + "\n"
            "Accepted: a SMILES table (.smi / .cxsmiles / .txt / .csv with SMILES and "
            "id in columns) or .sdf — any of them optionally .bz2 or .gz.")
    if any(is_sdf(s) for s in shards):
        try:
            import rdkit  # noqa: F401
        except ImportError:
            raise ValueError(
                "this library is SDF, which needs RDKit to read. Install it, or "
                "convert the library to a SMILES table once — it is ~50x faster to "
                "stream and the screen never uses the 3D coordinates anyway."
            ) from None


def _open_binary(path):
    p = str(path)
    if p.endswith(".bz2"):
        return bz2.open(p, "rb")
    if p.endswith(".gz"):
        return gzip.open(p, "rb")
    return open(p, "rb")


def _sdf_records(shard):
    """Stream ``(id, smiles)`` out of an SDF.

    ForwardSDMolSupplier, so a multi-GB file is never held in memory. Molecules
    RDKit cannot sanitize are skipped — in a vendor SDF that is a handful of
    valence errors, and silently dropping them beats aborting the screen.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")        # per-molecule parse noise, by the thousand
    stem = Path(str(shard)).name.split(".")[0]
    with _open_binary(shard) as fh:
        for index, mol in enumerate(Chem.ForwardSDMolSupplier(fh, sanitize=True)):
            if mol is None:
                continue
            cid = (mol.GetProp("_Name").strip()
                   if mol.HasProp("_Name") and mol.GetProp("_Name").strip() else "")
            if not cid:
                for prop in _SDF_ID_PROPS:
                    if mol.HasProp(prop) and mol.GetProp(prop).strip():
                        cid = mol.GetProp(prop).strip()
                        break
            if not cid:
                cid = f"{stem}_{index}"   # positional fallback: stable per file
            smiles = Chem.MolToSmiles(mol)
            if smiles:
                yield cid, smiles


def to_smi(src, dest) -> int:
    """Write ``dest`` as 'SMILES<TAB>id' from an SDF or a CSV. Returns the count.

    Streamed, so a multi-GB source is never held in memory, and written to a .part
    file that is renamed at the end — an interrupted conversion then leaves no half
    file that a later run would mistake for a finished one.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    n = 0
    with tmp.open("w", encoding="utf-8") as out:
        for cid, smiles in iter_records(src):
            out.write(f"{smiles}\t{cid}\n")
            n += 1
    tmp.replace(dest)
    return n


sdf_to_smi = to_smi          # the older name, kept for existing callers


def ensure_smiles_library(shards, cache_dir=None, *, progress=True) -> list:
    """Return shard paths the line readers can use, converting SDF/CSV first.

    An SDF or a header-CSV is converted ONCE to ``<cache_dir>/<name>.smi`` and
    reused while it is newer than the source. Converting beats reading in place: every later step
    — the seed draw, the id lookup, the sharded prediction splitter — is a plain
    line scan with no RDKit and no molfile parsing, which is where the ~50x is.
    """
    out: list = []
    for shard in shards:
        shard = Path(str(shard))
        if not needs_conversion(shard):
            out.append(shard)
            continue
        target = Path(cache_dir or shard.parent) / (shard.name.split(".")[0] + ".smi")
        if target.is_file() and target.stat().st_mtime >= shard.stat().st_mtime:
            if progress:
                print(f"  library: reusing {target.name} "
                      f"({sum(1 for _ in target.open()):,} compounds)", flush=True)
            out.append(target)
            continue
        if progress:
            print(f"  library: converting {shard.name} -> {target.name} …", flush=True)
        count = to_smi(shard, target)
        if progress:
            print(f"  library: {count:,} compounds written to {target}", flush=True)
        out.append(target)
    return out


def _csv_records(shard):
    """Stream ``(id, smiles)`` out of a delimited file with a header.

    The SMILES column is found BY NAME, so column order does not matter and a file
    whose first column is the id reads correctly — the thing a positional reader
    gets silently wrong. An id column is used when present; otherwise ids are
    generated from the file name and row number so they stay stable across runs.
    """
    import csv as _csv

    stem = Path(str(shard)).name.split(".")[0]
    with _open_text(shard) as fh:
        sample = fh.read(8192)
        fh.seek(0)
        try:
            dialect = _csv.Sniffer().sniff(sample, delimiters=",\t;")
        except _csv.Error:
            dialect = _csv.excel
        reader = _csv.DictReader(fh, dialect=dialect)
        header = [h.strip() for h in (reader.fieldnames or [])]
        lower = {h.lower(): h for h in header}
        smi_key = next((lower[h] for h in _SMILES_HEADERS if h in lower), None)
        if smi_key is None:
            raise ValueError(
                f"{Path(str(shard)).name}: a CSV library MUST have a SMILES column "
                f"named one of {list(_SMILES_HEADERS)} (case-insensitive). "
                f"Found: {header or 'no header row'}")
        id_key = next((lower[h] for h in _ID_HEADERS if h in lower), None)
        for index, row in enumerate(reader):
            raw = (row.get(smi_key) or "").strip()
            if not raw:
                continue
            smiles = raw.split()[0]                  # drop any CXSMILES |...| block
            cid = str(row.get(id_key) or "").strip() if id_key else ""
            yield (cid or f"{stem}_{index}"), smiles


def iter_records(shard, smiles_col: int = 0, id_col: int = 1):
    """``(id, smiles)`` for every compound in one shard, whatever its format."""
    if is_sdf(shard):
        yield from _sdf_records(shard)
        return
    if is_csv(shard):
        yield from _csv_records(shard)
        return
    with _open_text(shard) as fh:
        for line in fh:
            rec = _parse_record(line, smiles_col, id_col)
            if rec is not None:
                yield rec


def _parse_record(line: str, smiles_col: int, id_col: int):
    line = line.strip()
    if not line:
        return None
    fields = line.split("\t") if "\t" in line else line.split()
    if max(smiles_col, id_col) >= len(fields):
        return None
    smiles = fields[smiles_col].strip().split()[0]   # strip CXSMILES |...| block
    cid = fields[id_col].strip()
    if not smiles or not cid or smiles.lower() == "smiles":
        return None
    return cid, smiles


def _reservoir_pool(shards, n, smiles_col, id_col, rng, scan_cap=0, progress=True,
                    exclude=None):
    """Streaming reservoir sample of ``n`` (id, smiles) from (possibly compressed)
    shards — used when byte-offset seeking is impossible (.bz2/.gz).

    Decompresses line by line. ``scan_cap`` bounds how many records are read PER
    SHARD so a seed doesn't have to stream hundreds of GB; with Enamine REAL split
    by heavy-atom count across files, reading a chunk of each shard still spreads
    the pool across the size range. 0 = auto (~40x n per shard).

    Decompressing tens of millions of records takes minutes to hours, so this
    reports as it goes: silence here used to be indistinguishable from a hang.
    """
    per_shard = scan_cap or max(40 * n, 500_000)
    if progress:
        print(f"  scanning {len(shards)} shard(s), up to {per_shard:,} records each "
              f"(reservoir: {n:,}) — use --scan-cap to read less", flush=True)
    exclude = exclude or set()
    reservoir: list[tuple[str, str]] = []
    seen = skipped = 0
    t0 = time.monotonic()
    for si, shard in enumerate(shards, 1):
        read = 0
        try:
            records = iter_records(shard, smiles_col, id_col)
        except OSError:
            continue
        for rec in records:
            if rec[0] in exclude:            # already drawn in an earlier round
                skipped += 1
                continue
            read += 1
            seen += 1
            if len(reservoir) < n:
                reservoir.append(rec)
            else:
                j = rng.randint(0, seen - 1)
                if j < n:
                    reservoir[j] = rec
            if progress and read % 1_000_000 == 0:
                dt = max(time.monotonic() - t0, 1e-9)
                print(f"    [{si}/{len(shards)}] {Path(shard).name}: "
                      f"{read:,}/{per_shard:,} records  "
                      f"({seen / dt:,.0f} rec/s, {seen:,} total)", flush=True)
            if read >= per_shard:
                break
        if progress:
            print(f"    [{si}/{len(shards)}] {Path(shard).name}: {read:,} records read",
                  flush=True)
    if progress:
        print(f"  pool: {seen:,} records scanned, {len(reservoir):,} sampled "
              f"in {time.monotonic() - t0:.0f} s"
              + (f" ({skipped:,} already-seen compounds skipped)" if skipped else ""),
              flush=True)
    # dedupe by id, preserve order
    out: dict[str, str] = {}
    for cid, smi in reservoir:
        out.setdefault(cid, smi)
    return list(out.items())


def _random_offset_pool(shards, n, smiles_col, id_col, rng, scan_cap=0, progress=True,
                        exclude=None):
    """~uniform random sample of ``n`` (id, smiles).

    Fast random byte-offset seek for plain-text shards; falls back to a streaming
    reservoir sample when any shard is compressed (.bz2/.gz can't be seeked)."""
    if any(_is_compressed(s) or is_sdf(s) for s in shards):
        # An SDF record spans many lines, so seeking to a random byte lands in the
        # middle of a molecule; stream it instead.
        return _reservoir_pool(shards, n, smiles_col, id_col, rng, scan_cap, progress,
                               exclude)
    sizes = [(s, os.path.getsize(s)) for s in shards]
    total = sum(sz for _, sz in sizes)
    if total == 0:
        return []
    exclude = exclude or set()
    out: dict[str, str] = {}
    attempts, cap = 0, n * 30
    while len(out) < n and attempts < cap:
        attempts += 1
        r = rng.randint(0, total - 1)
        shard, off = sizes[0][0], r
        for s, sz in sizes:
            if off < sz:
                shard, off = s, off
                break
            off -= sz
        with open(shard, "rb") as fh:
            fh.seek(off)
            fh.readline()
            raw = fh.readline()
        if not raw:
            continue
        rec = _parse_record(raw.decode("utf-8", "replace"), smiles_col, id_col)
        if rec and rec[0] not in exclude:
            out[rec[0]] = rec[1]
    return list(out.items())


_ID_HEADERS = ("id", "name", "title", "compound_id", "compound", "mol_id", "ligand_id",
               "catalog_id", "zinc_id")
_SMILES_HEADERS = ("smiles", "smi", "canonical_smiles", "isomeric_smiles", "cxsmiles")


def _read_include_csv(path):
    """Read a CSV/TSV of compounds to force into the seed.

    REQUIRES a SMILES column, named one of ``smiles / smi / canonical_smiles /
    isomeric_smiles / cxsmiles`` (case-insensitive). An id column (``id / name / title /
    compound_id / ...``) is used when present; otherwise ids are generated.
    """
    import csv as _csv

    with _open_text(path) as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = _csv.Sniffer().sniff(sample, delimiters=",\t;")
        except _csv.Error:
            dialect = _csv.excel
        reader = _csv.DictReader(fh, dialect=dialect)
        header = [h.strip() for h in (reader.fieldnames or [])]
        lower = {h.lower(): h for h in header}
        smi_key = next((lower[h] for h in _SMILES_HEADERS if h in lower), None)
        if smi_key is None:
            raise ValueError(
                f"{Path(path).name}: no SMILES column found. A CSV of compounds to include "
                f"MUST have a column named one of {list(_SMILES_HEADERS)} "
                f"(found: {header or 'no header row'})")
        id_key = next((lower[h] for h in _ID_HEADERS if h in lower), None)
        recs = []
        for i, row in enumerate(reader):
            smi = (row.get(smi_key) or "").strip().split()[0:1]
            if not smi:
                continue
            cid = str(row.get(id_key) or "").strip() if id_key else ""
            recs.append((cid or f"include_{i}", smi[0]))
    return recs


def _read_include(path, smiles_col, id_col):
    """Compounds to force into the seed, from a .csv/.tsv (needs a SMILES column) or a
    whitespace/tab .smi ('SMILES id', or bare SMILES)."""
    name = str(path)
    for z in (".bz2", ".gz"):
        if name.endswith(z):
            name = name[: -len(z)]
    suffix = Path(name).suffix.lower()
    if suffix in (".csv", ".tsv", ".tab"):
        return _read_include_csv(path)
    recs = []
    with _open_text(path) as fh:
        for i, line in enumerate(fh):
            rec = _parse_record(line, smiles_col, id_col)
            if rec is None:                      # allow bare 'SMILES' per line
                s = line.strip().split()
                if s:
                    rec = (f"include_{i}", s[0])
            if rec:
                recs.append(rec)
    return recs


def _fps(records, radius, nbits, progress=True):
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
    fps, keep = [], []
    t0 = time.monotonic()
    for i, (cid, smi) in enumerate(records, 1):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fps.append(gen.GetFingerprint(mol))
            keep.append((cid, smi))
        if progress and i % 200_000 == 0:
            dt = max(time.monotonic() - t0, 1e-9)
            print(f"    fingerprints: {i:,}/{len(records):,} ({i / dt:,.0f} mol/s)",
                  flush=True)
    if progress:
        print(f"  fingerprinted {len(keep):,} of {len(records):,} in "
              f"{time.monotonic() - t0:.0f} s", flush=True)
    return fps, keep


def _diverse(records, n, radius, nbits, seed):
    from rdkit.SimDivFilters.rdSimDivPickers import MaxMinPicker

    fps, keep = _fps(records, radius, nbits)
    if len(keep) <= n:
        return keep
    print(f"  MaxMin: picking {n:,} of {len(keep):,} "
          f"(~{n * len(keep):.1e} comparisons) …", flush=True)
    t0 = time.monotonic()
    idx = MaxMinPicker().LazyBitVectorPick(fps, len(fps), n, seed=seed)
    print(f"  MaxMin done in {time.monotonic() - t0:.0f} s", flush=True)
    return [keep[i] for i in idx]


def _scaffold(records, n, radius, nbits, cutoff=0.65):
    from array import array

    from rdkit import DataStructs
    from rdkit.ML.Cluster import Butina

    fps, keep = _fps(records, radius, nbits)
    if len(keep) <= n:
        return keep
    # Butina needs the full lower-triangle distance list: len(fps)^2/2 values. A Python
    # list of floats costs ~28 bytes each, an array('d') 8 — the difference between
    # 1.4 GB and 400 MB at the 10k pool cap.
    print(f"  Butina: {len(fps) * (len(fps) - 1) // 2:,} pairwise distances …", flush=True)
    dists = array("d")
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    clusters = Butina.ClusterData(dists, len(fps), cutoff, isDistData=True)
    print(f"  Butina: {len(clusters):,} clusters at cutoff {cutoff}", flush=True)
    picks = []
    for cl in clusters:                      # one representative (centroid) per cluster
        picks.append(keep[cl[0]])
        if len(picks) >= n:
            break
    return picks


# How much work the diversity methods may do before they stop being worth it.
# MaxMin is O(picks x pool) similarity comparisons and Butina materialises the full
# O(pool^2) distance list, so both go from "minutes" to "weeks" with no warning in
# between. These budgets are what a login node finishes in a few minutes.
_MAXMIN_BUDGET = 2_000_000_000      # picks x pool comparisons
_BUTINA_MAX_POOL = 10_000           # pool^2/2 distances, all held in memory


def _plan_pool(method: str, need: int, pool: int) -> tuple[str, int]:
    """Decide the oversample pool, or downgrade the method when it cannot finish.

    Returns ``(method, pool)``. A random pick of 1M compounds out of a library is
    already about as diverse as the library itself — MaxMin earns its cost when the
    seed is small relative to the pool, not when it IS the pool.
    """
    requested = pool or max(20 * need, 50_000)
    if method == "scaffold":
        if need > _BUTINA_MAX_POOL // 2:
            print(f"[seed] 'scaffold' clusters a pool of ~{requested:,} with Butina, which "
                  f"needs ~{requested ** 2 // 2:.1e} pairwise distances in memory. "
                  f"Falling back to 'random' for n={need:,}; 'scaffold' is for seeds up to "
                  f"~{_BUTINA_MAX_POOL // 2:,}.", file=sys.stderr)
            return "random", requested
        return method, min(requested, _BUTINA_MAX_POOL)

    affordable = max(need, _MAXMIN_BUDGET // max(need, 1))
    if affordable < need * 2:
        print(f"[seed] 'diverse' (MaxMin) would need ~{need * requested:.1e} comparisons to "
              f"pick {need:,} from {requested:,} — days of CPU. Falling back to 'random', "
              f"which at this size gives essentially the same coverage.\n"
              f"       Use 'diverse' for seeds up to ~{int(_MAXMIN_BUDGET ** 0.5 / 4):,} "
              f"compounds.", file=sys.stderr)
        return "random", requested
    if requested > affordable:
        print(f"[seed] pool capped {requested:,} -> {affordable:,} to keep MaxMin inside "
              f"~{_MAXMIN_BUDGET:.0e} comparisons (override with --pool).", flush=True)
        return method, affordable
    return method, requested


def select_seed(shards, n, *, method="diverse", pool=0, smiles_col=0, id_col=1,
                include_file=None, radius=2, nbits=2048, seed=0, scan_cap=0,
                actives_file=None, exclude=None):
    """Return ``[(id, smiles), ...]`` of up to ``n`` seed compounds.

    ``pool`` is the random oversample MaxMin/Butina pick from (0 = auto, ~20x n,
    capped so the pick actually finishes — see ``_plan_pool``).
    ``scan_cap`` bounds records read per shard for compressed libraries (0 = auto).
    Compounds from ``include_file`` are force-included and COUNT TOWARD ``n`` (they take
    places from the sampled picks, they are not added on top).

    ``exclude`` is a set of ids never to draw — pass the compounds earlier rounds
    already took and consecutive draws are disjoint BY CONSTRUCTION, not merely by
    using a different ``seed`` (two random draws from the same library overlap by
    chance; with 1M out of 10M that is ~10% of the batch wasted on repeats).

    ``actives_file`` is the old name of ``include_file``, kept so existing configs run.
    """
    check_library_format(shards)
    rng = random.Random(seed)
    include_file = include_file or actives_file          # back-compat
    forced = _read_include(include_file, smiles_col, id_col) if include_file else []
    if exclude:
        # Compounds that already carry scores are not part of the seed BUDGET: they
        # cost no docking, so they must not eat into the n compounds this draw is
        # meant to send to the oracle.
        before = len(forced)
        forced = [rec for rec in forced if rec[0] not in exclude]
        if before != len(forced):
            print(f"  {before - len(forced)} included compound(s) already have scores "
                  f"— not counted against the seed size of {n}", flush=True)
    need = max(0, n - len(forced))
    method = (method or "diverse").lower()
    if method not in ("random", "diverse", "scaffold"):
        raise ValueError(f"unknown seed method: {method!r}")
    if method != "random" and need:
        method, pool = _plan_pool(method, need, pool)

    if method == "random" or need == 0:
        picks = (_random_offset_pool(shards, need, smiles_col, id_col, rng, scan_cap,
                                     exclude=exclude) if need else [])
    else:
        p = pool
        candidates = _random_offset_pool(shards, p, smiles_col, id_col, rng, scan_cap,
                                         exclude=exclude)
        try:
            if method == "diverse":
                picks = _diverse(candidates, need, radius, nbits, seed)
            else:
                picks = _scaffold(candidates, need, radius, nbits)
        except ImportError:
            print(f"[seed] RDKit unavailable; '{method}' falling back to random.",
                  file=sys.stderr)
            picks = candidates[:need]

    # Forced compounds first (deduped by id), then fill with the method's picks.
    out: dict[str, str] = {}
    for cid, smi in forced + picks:
        if cid not in out:
            out[cid] = smi
        if len(out) >= n:
            break
    return list(out.items())
