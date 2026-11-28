from __future__ import annotations

import csv
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from chemflow.active_learning.config import _DEFAULTS
from chemflow.active_learning.config_v2 import from_v2, is_v2
from chemflow.active_learning.workflows.chemical_library import _LIBRARY_PRESETS
# Shard lines are parsed by the seed stage (CXSMILES blocks, header skipping) and
# re-exported here, so there is one parser rather than two that can drift. seed
# imports nothing from utils, so this cannot cycle.
from chemflow.active_learning.workflows.seed import _open_text, _parse_record  # noqa: F401


def load_config(path) -> dict:
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    # Schema 2 writes the pipeline as the stages that run it; translate it into
    # the flat keys every stage module already reads. A file with no `stages:`
    # key is schema 1 and is used exactly as before.
    if is_v2(data):
        data = from_v2(data)
    conf = dict(_DEFAULTS)
    # Apply the library preset's defaults first, so explicit user keys still win.
    lib = str(data.get("library", conf["library"])).lower()
    preset = _LIBRARY_PRESETS.get(lib)
    if preset is None:
        raise ValueError(
            f"library must be one of {sorted(_LIBRARY_PRESETS)}; got {lib!r}")
    conf.update(preset)
    conf.update({k: v for k, v in data.items() if v is not None})
    conf["library"] = lib
    return conf

def _chemflow_root() -> Path | None:
    """Repo/install root that contains `screen_db/` (walk up from the package)."""
    try:
        import chemflow
        p = Path(chemflow.__file__).resolve()
    except Exception:
        return None
    for parent in p.parents:
        if (parent / "screen_db").is_dir():
            return parent
    return None



def _shard_paths(pattern: str, base: Path) -> list[Path]:
    p = Path(pattern)
    if p.is_absolute():
        return sorted(Path(p.parent).glob(p.name))
    hits = sorted(base.glob(pattern))
    if hits:
        return hits
    # Fallback: resolve a relative `screen_db/...` glob against the ChemFlow install
    # root, so `active-learn run/seed` works regardless of the current directory.
    root = _chemflow_root()
    if root is not None:
        hits = sorted(root.glob(pattern))
    return hits

def _fetch_smiles(shards, wanted: set[str], smiles_col: int, id_col: int,
                  progress: bool = True) -> dict[str, str]:
    """One-pass scan to recover SMILES for a set of ids (slow on huge libs).

    Enamine REAL shards are billions of lines, so progress is reported as it goes —
    without it a lookup looks indistinguishable from a hang. Returns as soon as every
    wanted id has been seen.
    """
    import time

    from chemflow.active_learning.workflows.seed import check_library_format

    check_library_format(shards)
    found: dict[str, str] = {}
    started = time.time()
    for shard in shards:
        n = 0
        with _open_text(shard) as fh:
            for line in fh:
                n += 1
                rec = _parse_record(line, smiles_col, id_col)
                if rec and rec[0] in wanted and rec[0] not in found:
                    found[rec[0]] = rec[1]
                    if len(found) == len(wanted):
                        if progress:
                            print(f"  all {len(wanted):,} ids found after {n:,} lines of "
                                  f"{Path(shard).name} ({time.time() - started:.0f}s)",
                                  flush=True)
                        return found
                if progress and n % 5_000_000 == 0:
                    print(f"  {Path(shard).name}: {n:,} lines, "
                          f"{len(found):,}/{len(wanted):,} found "
                          f"({time.time() - started:.0f}s)", flush=True)
        if progress:
            print(f"  {Path(shard).name}: {n:,} lines scanned, "
                  f"{len(found):,}/{len(wanted):,} found", flush=True)
    return found

def _write_batch(path: Path, records) -> None:
    """Write a dock-ready .smi: 'SMILES<TAB>id' per line."""
    path.write_text("".join(f"{smi}\t{cid}\n" for cid, smi in records), encoding="utf-8")


def _pass_count(value, n: int) -> int:
    """How many of ``n`` compounds go on to the next oracle.

    ``value`` may be a percentage ("50%", "100%"), a fraction (0.5), or an absolute
    count (500). Anything unparsable means "all of them". The result is clamped to
    ``1..n`` so a funnel can never empty the batch completely.
    """
    if value is None or value == "":
        return n
    text = str(value).strip()
    try:
        if text.endswith("%"):
            frac = float(text[:-1]) / 100.0
        else:
            num = float(text)
            frac = num if num <= 1.0 else None
            if frac is None:
                return max(1, min(n, int(num)))
    except ValueError:
        return n
    return max(1, min(n, int(round(frac * n))))


_ENV_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")


def _split_env(cmd: str) -> tuple[dict[str, str], list[str]]:
    """``VAR=1 VAR2=x prog args`` -> ``({VAR: 1, VAR2: x}, [prog, args])``.

    Commands are run WITHOUT a shell (no quoting surprises, no accidental
    globbing), which means a leading ``VAR=value`` is not an assignment but the
    name of a program that does not exist. The stage wrapper writes its
    resources that way precisely so they show up in the printed command, so the
    runner has to understand the shell's oldest idiom itself.
    """
    parts = shlex.split(cmd)
    env: dict[str, str] = {}
    while parts and _ENV_ASSIGNMENT.match(parts[0]):
        key, _, value = parts.pop(0).partition("=")
        env[key] = value
    return env, parts


def _run(cmd: str, *, dry_run: bool, modules: list | None = None) -> None:
    """Run a command. If ``modules`` is given, run it in a login shell after
    ``module load``-ing them (HPC lmod), since `module` is a shell function."""
    modules = modules or []
    if modules:
        full = " && ".join([f"module load {m}" for m in modules] + [cmd])
        print("$ " + full)
        if dry_run:
            return
        rc = subprocess.run(["bash", "-lc", full], check=False).returncode
    else:
        print("$ " + cmd)
        if dry_run:
            return
        env_prefix, argv = _split_env(cmd)
        if not argv:
            raise RuntimeError(f"nothing to run in: {cmd}")
        env = {**os.environ, **env_prefix} if env_prefix else None
        rc = subprocess.run(argv, check=False, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {cmd}")

#: header spellings accepted for each training target. People paste tables from
#: Schrodinger, GNINA and their own scripts, and "CNNscore" is the same number as
#: "cnn_score" — refusing it teaches nobody anything.
_HEADER_ALIASES = {
    "docking_score": ("docking_score", "dockingscore", "docking score",
                      "r_i_docking_score", "dock_score", "gscore_docking"),
    "cnn_score": ("cnn_score", "cnnscore", "cnn score"),
    "cnn_affinity": ("cnn_affinity", "cnnaffinity", "cnn affinity", "cnn_aff"),
    "cnn_vs": ("cnn_vs", "cnnvs", "cnn vs"),
    "gnina_affinity": ("gnina_affinity", "affinity", "minimizedaffinity"),
    "vina_score": ("vina_score", "vinascore", "vina"),
    "diffdock_confidence": ("diffdock_confidence", "confidence"),
    "glide_score": ("glide_score", "glidescore", "r_i_glide_gscore"),
}


def header_names(metric: str) -> tuple[str, ...]:
    """Column names that mean ``metric``, lowercase, canonical first."""
    key = str(metric).strip().lower()
    return _HEADER_ALIASES.get(key, (key,))


def _column_for(metric: str, lowered: dict) -> str | None:
    """The key in ``lowered`` (a lowercased header->value map) holding ``metric``."""
    for name in header_names(metric):
        if name in lowered:
            return name
    return None


def file_header(path) -> list[str]:
    """The column names of a delimited file, as written. [] when unreadable."""
    try:
        p = Path(path)
        if not p.is_file():
            return []
        with open(p, encoding="utf-8", errors="replace") as fh:
            head = fh.readline()
    except OSError:
        return []
    if not head:
        return []
    sep = "\t" if head.count("\t") > head.count(",") else ","
    return [c.strip().strip('"') for c in head.rstrip("\n").split(sep)]


def score_columns(path, metrics: list[str]) -> list[str]:
    """Which of ``metrics`` a delimited file already has columns for.

    Used to spot the common case where one CSV is both the compound list and the
    score table — it has smiles plus docking_score, so there is no second file to
    ask for. Reads only the header line, and never raises: an unreadable or
    non-tabular file simply has no score columns.
    """
    if Path(path).suffix.lower() not in (".csv", ".tsv", ".tab", ".txt"):
        return []
    names = {c.lower() for c in file_header(path)}
    if not names:
        return []
    found = [m for m in metrics if any(n in names for n in header_names(m))]
    if not found and "score" in names:          # the generic 'id,score' table
        found = [metrics[0]] if metrics else []
    return found

def _read_prescored(path, metrics: list[str]) -> tuple[dict[str, dict], dict[str, str]]:
    """Read scores for compounds you already docked with this oracle.

    CSV with an ``id`` column, an optional ``smiles`` column, and either one column per
    metric name or a generic ``score`` column (mapped to the first metric). Returns
    ``(rows_by_id, smiles_by_id)``; these compounds are never sent to the oracle again.
    """
    rows: dict[str, dict] = {}
    smiles: dict[str, str] = {}
    with open(Path(path).expanduser(), encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            low = {(k or "").strip().lower(): v for k, v in row.items()}
            # ligand_id is what the Glide/GNINA tables in this project are keyed
            # on; id/name/title come from everything else.
            cid = next((low[k] for k in ("id", "ligand_id", "compound_id",
                                         "molecule_id", "name", "title")
                        if low.get(k) not in (None, "")), None)
            if not cid:
                continue
            cid = str(cid).strip()
            smi = (low.get("smiles") or low.get("smi") or "").strip()
            if smi:
                smiles[cid] = smi
            d: dict[str, float] = {}
            for m in metrics:
                column = _column_for(m, low)
                v = low.get(column) if column else None
                if v not in (None, ""):
                    try:
                        d[m] = float(v)
                    except ValueError:
                        pass
            if not d and metrics and low.get("score") not in (None, ""):
                try:
                    d[metrics[0]] = float(low["score"])
                except ValueError:
                    pass
            if d:
                rows[cid] = d
    return rows, smiles

def _write_labels_multi(path: Path, rows: dict[str, dict], metrics: list[str],
                        smiles: dict[str, str] | None = None) -> None:
    """Write the training table: ``id, smiles`` + one column per oracle metric.

    The SMILES column is what the surrogate actually learns from, so it is written for
    every labelled compound (seed, acquired, or supplied via seed_include_scores).
    """
    smiles = smiles or {}
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "smiles"] + metrics)
        for cid in sorted(rows):
            r = rows[cid]
            w.writerow([cid, smiles.get(cid, "")] + [r.get(m, "") for m in metrics])

#: derived targets: a metric the oracle did not write, computed from ones it did.
#: ``cnn_vs`` is GNINA's virtual-screening composite — CNNscore x CNNaffinity —
#: the number its own papers recommend for triage. gnina writes it as CNN_VS in
#: an SDF; nothing writes it into a CSV, and a table you assembled yourself
#: (results_clean.csv) will not have it either, so the loop fills it in.
DERIVED_METRICS = {"cnn_vs": ("cnn_score", "cnn_affinity")}


def passes_rule(value, rule) -> bool:
    """Does a MEASURED value satisfy a gate like ``">= 0.5"``, ``0.5`` or ``"<0"``?

    Gates run on what the oracle reported, not on predictions, and a compound
    with no value at all fails: "we never measured it" is not "it passed".
    Accepted forms: a bare number (treated as a minimum), or a comparison
    string with >=, >, <=, <, == .
    """
    if value in (None, ""):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    text = str(rule).strip()
    for op, test in ((">=", lambda a, b: a >= b), ("<=", lambda a, b: a <= b),
                     ("==", lambda a, b: a == b), (">", lambda a, b: a > b),
                     ("<", lambda a, b: a < b)):
        if text.startswith(op):
            try:
                return test(number, float(text[len(op):].strip()))
            except ValueError:
                return False
    try:
        return number >= float(text)          # a bare number is a minimum
    except ValueError:
        return False


def canonical_metric(name: str) -> str:
    """``CNNscore`` -> ``cnn_score``: the loop's spelling of a metric name."""
    from chemflow.active_learning.config_v2 import _canon_metric

    return _canon_metric(name)


def derive_metrics(rows: dict[str, dict]) -> int:
    """Fill in the derived targets wherever their inputs are present.

    Returns how many values were added. Idempotent: a row that already carries
    the metric (because the oracle reported it) is left alone, so a real
    measurement always beats a reconstruction.
    """
    added = 0
    for row in rows.values():
        for metric, (left, right) in DERIVED_METRICS.items():
            if metric in row or left not in row or right not in row:
                continue
            try:
                row[metric] = float(row[left]) * float(row[right])
                added += 1
            except (TypeError, ValueError):
                pass
    return added


def drop_positive_scores(rows: dict[str, dict], metrics: list[str]) -> int:
    """Forget scores at or above zero for ``metrics`` (keep_positive_score: false).

    A docking score >= 0 says the compound did not fit the site; the number itself
    is an artefact of the scoring function, and a surrogate that learns to predict
    it spends capacity on noise. The compound's ROW stays (so it counts as docked
    and is never re-picked) — only the value goes.
    """
    dropped = 0
    for row in rows.values():
        for metric in metrics:
            value = row.get(metric)
            if isinstance(value, (int, float)) and value >= 0:
                del row[metric]
                dropped += 1
    return dropped


def _scaffold_key(smiles: str) -> str:
    """Bemis-Murcko scaffold, or the SMILES itself when RDKit cannot parse it."""
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol)) or smiles
    except Exception:
        return smiles


def sample_labels_file(labels: Path, out: Path, *, size: int, method: str = "random",
                       max_per_cluster: int = 0, seed: int = 0) -> Path:
    """Write a capped training table from ``labels.csv``; return what to train on.

    The training set does not have to be every compound ever docked — past some
    size each extra near-duplicate buys nothing, and a round's batch is biased
    towards one region by construction. ``size`` caps the rows; ``diverse``
    spreads them over Bemis-Murcko scaffolds (round-robin, at most
    ``max_per_cluster`` from any one), which is O(N) — unlike MaxMin or Butina,
    which at 10^5 labels would cost more than the training itself.

    Returns ``labels`` unchanged when no cap applies, so the caller can always
    pass the result to the trainer.
    """
    import random

    if size <= 0:
        return labels
    with open(labels, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        rows = list(reader)
    if len(rows) <= size and not max_per_cluster:
        return labels

    rng = random.Random(seed)
    rng.shuffle(rows)
    if str(method).lower() == "diverse":
        buckets: dict[str, list[dict]] = {}
        for row in rows:
            buckets.setdefault(_scaffold_key(row.get("smiles", "")), []).append(row)
        order = sorted(buckets.values(), key=len, reverse=True)
        picked: list[dict] = []
        depth = 0
        while len(picked) < size and any(len(b) > depth for b in order):
            for bucket in order:
                if max_per_cluster and depth >= max_per_cluster:
                    break
                if len(bucket) > depth:
                    picked.append(bucket[depth])
                    if len(picked) >= size:
                        break
            depth += 1
        print(f"  training set: {len(picked):,} of {len(rows):,} labelled compounds "
              f"({len(order):,} scaffolds"
              + (f", max {max_per_cluster} each" if max_per_cluster else "") + ")")
    else:
        picked = rows[:size]
        print(f"  training set: a random {len(picked):,} of {len(rows):,} "
              "labelled compounds")

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(picked)
    return out


#: what a submitted stage asks for when the config does not say. Docking is CPU
#: and scratch; the two model stages want a GPU and little else; everything the
#: loop does in Python needs neither, which is why those default to inline.
_STAGE_DEFAULTS = {
    "dock":    {"cpus": 32, "mem": "120g", "time": "2-00:00:00",
                "gres": "lscratch:400", "partition": "norm"},
    "rescore": {"cpus": 8, "mem": "64g", "time": "12:00:00", "gres": "gpu:1"},
    "train":   {"cpus": 8, "mem": "64g", "time": "12:00:00", "gres": "gpu:1"},
    "predict": {"cpus": 8, "mem": "64g", "time": "12:00:00", "gres": "gpu:1"},
    "seed":    {"cpus": 4, "mem": "32g", "time": "08:00:00"},
    "fetch":   {"cpus": 4, "mem": "32g", "time": "04:00:00"},
}

#: `stage_jobs: submit` as shorthand means the three that actually cost money
_HEAVY_STAGES = ("dock", "rescore", "train")


def stage_policy(conf: dict) -> dict[str, bool]:
    """``{stage: submit?}`` from ``stage_jobs``, in any of its spellings."""
    raw = conf.get("stage_jobs") or {}
    if isinstance(raw, str):
        choice = raw.strip().lower()
        if choice in ("submit", "all", "true", "yes", "1"):
            return {s: True for s in _HEAVY_STAGES}
        return {}
    if isinstance(raw, (list, tuple)):
        return {str(s).strip().lower(): True for s in raw}
    out = {}
    for stage, value in raw.items():
        text = str(value).strip().lower()
        out[str(stage).strip().lower()] = text in ("submit", "true", "yes", "1", "on")
    return out


def stage_wrap(command: str, stage: str, conf: dict) -> str:
    """Send one stage out to its own SLURM job, or leave it in the driver's.

    Returns the command unchanged unless ``stage_jobs`` asks for this stage to
    be submitted, in which case the resources ride in front of it as environment
    assignments — so the dry run prints exactly what will be requested instead
    of hiding it in a script the user has not seen yet.
    """
    cmd = (command or "").strip()
    if not cmd or not stage_policy(conf).get(stage) or "stage_job.sh" in cmd:
        return cmd
    res = dict(_STAGE_DEFAULTS.get(stage, {}))
    res.update((conf.get("stage_resources") or {}).get(stage) or {})
    env = []
    for key, name in (("partition", "STAGE_PARTITION"), ("cpus", "STAGE_CPUS"),
                      ("mem", "STAGE_MEM"), ("time", "STAGE_TIME"),
                      ("gres", "STAGE_GRES"), ("env", "STAGE_ENV"),
                      ("modules", "STAGE_MODULES"), ("extra", "STAGE_EXTRA")):
        value = res.get(key)
        if value in (None, "", []):
            continue
        if isinstance(value, (list, tuple)):
            value = " ".join(str(v) for v in value)
        env.append(f'{name}="{value}"')
    prefix = (" ".join(env) + " ") if env else ""
    return f"{prefix}bash stage_job.sh {stage} {cmd}"


def _read_labels_multi(path: Path, metrics: list[str]) -> tuple[dict[str, dict], dict[str, str]]:
    """Read back ``labels.csv`` -> ``(rows_by_id, smiles_by_id)``.

    Tolerates the older id-only layout (no smiles column), so a run started before the
    SMILES column existed still resumes.
    """
    rows: dict[str, dict] = {}
    smiles: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = row.get("id") or row.get("ID") or row.get("name")
            if not cid:
                continue
            d: dict[str, float] = {}
            for m in metrics:
                v = row.get(m)
                if v not in (None, ""):
                    try:
                        d[m] = float(v)
                    except ValueError:
                        pass
            if not d and row.get("score") not in (None, "") and metrics:
                try:
                    d[metrics[0]] = float(row["score"])
                except ValueError:
                    pass
            smi = (row.get("smiles") or row.get("SMILES") or "").strip()
            if smi:
                smiles[str(cid)] = smi
            if d:
                rows[str(cid)] = d
    return rows, smiles

def _write_labels(path: Path, scored: dict[str, float]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "score"])
        w.writerows(sorted(scored.items()))

def _resume_summary(outdir: Path, labels_rows: dict, scored: dict, metrics: list[str]) -> None:
    """Print what already exists in the job folder, so a re-run's reuse is visible.

    Everything a later round needs lives under <workdir>/<job_name>/ and survives the
    job that made it: labels.csv (all labels so far), round_NN/batch.smi (what was sent
    to the oracle), round_NN/oracle_scores*.csv (what came back), round_NN/preds.csv
    (library predictions that choose the NEXT batch) and round_NN/model/ (the surrogate).
    Scratch under $SCHRODINGER_TMPDIR is NOT part of this and may be wiped.
    """
    rounds = sorted(p for p in outdir.glob("round_*") if p.is_dir())
    if not rounds and not labels_rows:
        print("Fresh job folder — starting at round 0.")
        return
    print(f"Resuming in {outdir}:")
    print(f"  labels.csv: {len(labels_rows):,} compounds, "
          f"{len(scored):,} with the primary metric")
    for rdir in rounds:
        have = []
        batch = rdir / "batch.smi"
        if batch.is_file():
            have.append(f"batch({sum(1 for _ in open(batch, encoding='utf-8')):,})")
        for csv_path in sorted(rdir.glob("oracle_scores*.csv")):
            have.append(csv_path.stem.replace("oracle_scores", "scores") or "scores")
        if (rdir / "preds.csv").is_file():
            have.append("preds")
        elif (rdir / "preds.cleaned").is_file():
            have.append("preds(cleaned)")
        if (rdir / "model").is_dir():
            have.append("model")
        print(f"  {rdir.name}: {', '.join(have) if have else 'empty — will be redone'}")
    print("  (a round with batch+scores+preds is skipped; an incomplete one resumes)")

def _write_manifest(outdir: Path, rnd: int, labels_csv: Path, rdir: Path,
                    n_scored: int, metrics: list[str]) -> None:
    """Record where this round's outputs are, for the next round and for you."""
    import json

    manifest = outdir / "manifest.json"
    data = {}
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    data.setdefault("rounds", {})[f"round_{rnd:02d}"] = {
        "dir": str(rdir),
        "batch": str(rdir / "batch.smi"),
        "scores": sorted(str(p) for p in rdir.glob("oracle_scores*.csv")),
        "preds": str(rdir / "preds.csv") if (rdir / "preds.csv").is_file() else "",
        "model": str(rdir / "model") if (rdir / "model").is_dir() else "",
        "labelled_total": n_scored,
    }
    data["labels"] = str(labels_csv)
    data["metrics"] = metrics
    data["latest_round"] = f"round_{rnd:02d}"
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

def _du(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())

def _cleanup_round(outdir: Path, rnd: int, mode: str, keep_rounds: int) -> None:
    """Delete the large, regenerable leftovers once a round is finished.

    Two kinds of bulk, with very different value:

    * ``preds`` — the library-wide prediction CSVs. These are the big ones (a row per
      compound in the library) and they are dead the moment the next batch has been
      selected. Regenerating one is a predict run, no docking.
    * ``work`` — the oracle/gate working directories, i.e. the POSES. Cheap to delete,
      expensive to recreate, and you need them for MM-GBSA, clustering or a look in
      PyMOL — so this is opt-in and never the default.

    The scores (``oracle_scores*.csv``), the batch, ``labels.csv`` and the model
    checkpoints are never touched: the loop resumes from those.
    """
    import shutil

    mode = (mode or "none").strip().lower()
    if mode in ("", "none", "off", "false"):
        return
    freed = 0
    removed: list[str] = []
    if mode in ("preds", "all"):
        for prev in range(0, max(0, rnd - keep_rounds + 1)):
            pdir = outdir / f"round_{prev:02d}"
            gone = []
            for p in sorted(pdir.glob("preds*.csv")):
                size = _du(p)
                freed += size
                removed.append(f"{pdir.name}/{p.name}")
                gone.append(f"{p.name}\t{size}")
                p.unlink()
            if gone:
                # Without this marker a resumed job would see "no preds.csv" and
                # re-run train+predict for a round that is actually finished — hours
                # of GPU per round at library scale.
                (pdir / "preds.cleaned").write_text(
                    "deleted by cleanup; this round is complete\n" + "\n".join(gone) + "\n",
                    encoding="utf-8")
    if mode in ("work", "all"):
        rdir = outdir / f"round_{rnd:02d}"
        for d in sorted(list(rdir.glob("oracle_*")) + list(rdir.glob("gate"))):
            if d.is_dir():
                freed += _du(d)
                removed.append(f"{rdir.name}/{d.name}/")
                shutil.rmtree(d, ignore_errors=True)
    if removed:
        print(f"  cleanup ({mode}): freed {freed / 1e9:.2f} GB — "
              + ", ".join(removed[:4]) + (f", +{len(removed) - 4} more" if len(removed) > 4 else ""))

def _spearman(x: list[float], y: list[float]) -> float | None:
    """Spearman rank correlation (stdlib); None if it is undefined."""
    n = len(x)
    if n < 5:
        return None

    def ranks(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else None
