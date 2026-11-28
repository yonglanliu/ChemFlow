"""AlchemFold virtual screening: shard a library, dock on a SLURM array, rank.

``stage`` splits the combined ligand library into shards, writes a per-shard
docking config, a SLURM **array** job (one task per shard, no concurrency cap),
and a dependent **ranking** job. ``rank`` scrapes a score from every predicted
complex, sorts them, and writes the top hits.

Run headlessly::

    python -m alchemfold.screen --config screen.yaml           # stage
    python -m alchemfold.screen --config screen.yaml --rank    # rank
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

from alchemfold.dock_config import load_ligands_from_file
from alchemfold.screen_config import load_config, validate_config

# Score keys we know how to read, with the sort direction that means "better".
# True => higher is better (descending); False => lower is better (ascending).
_SCORE_DIRECTION = {
    "confidence": True,
    "confidence_score": True,
    "ptm": True,
    "iptm": True,
    "plddt": True,
    "aggregate_score": True,
    "affinity_probability_binary": True,
    "affinity_pred_value": False,  # predicted ΔG-like, lower = stronger binder
    # GNINA (see alchemfold.gnina.batch)
    "cnn_affinity": True,          # predicted pK — higher = tighter
    "cnn_score": True,             # CNN pose quality 0..1 — higher = more plausible
    "cnn_vs": True,                # CNNscore x CNNaffinity (gnina's CNN_VS) — higher
    "affinity": False,             # empirical Vina/Vinardo kcal/mol — lower = better
}

_AUTO_METRIC = {
    "boltz": ("affinity_pred_value", "confidence_score"),
    "chai": ("aggregate_score", "ptm", "confidence"),
    "diffdock": ("confidence",),
    # CNNaffinity ranks COMPOUNDS against each other; CNNscore only says whether a
    # pose is geometrically plausible, so it is the fallback, not the default.
    "gnina": ("cnn_affinity", "cnn_score", "cnn_vs", "affinity"),
}


# --------------------------------------------------------------------------- shard


def _iter_lines(path):
    import bz2
    import gzip

    name = str(path).lower()
    opener = bz2.open if name.endswith(".bz2") else gzip.open if name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s and not s.startswith("#") and s.split()[0].lower() != "smiles":  # skip header
                yield s


def _is_csv(path) -> bool:
    from alchemfold.dock_config import _inner_suffix

    return _inner_suffix(Path(path)) == ".csv"


def _sample_stream(files, n: int, mode: str, seed: int) -> list[tuple[str, str]]:
    """Take n lines from huge SMILES/CXSMILES files without loading them whole.

    ``head``: the first n lines (instant). ``random``: a uniform reservoir sample
    over all files (Li's Algorithm L) — has to decompress every line, so on
    billion-ligand catalogs it is bounded by bz2 speed (hours).
    """
    import math
    import random

    rng = random.Random(seed)
    if mode == "head":
        out: list[tuple[str, str]] = []
        for f in files:
            for line in _iter_lines(f):
                out.append((str(f), line))
                if len(out) >= n:
                    return out
        return out

    res: list[tuple[str, str]] = []
    seen = 0
    w = math.exp(math.log(rng.random()) / n)
    next_i = 0
    for f in files:
        for line in _iter_lines(f):
            seen += 1
            if seen <= n:
                res.append((str(f), line))
                if seen == n:
                    next_i = n + int(math.log(rng.random()) / math.log(1 - w)) + 1
                continue
            if seen == next_i:
                res[rng.randrange(n)] = (str(f), line)
                w *= math.exp(math.log(rng.random()) / n)
                next_i += int(math.log(rng.random()) / math.log(1 - w)) + 1
            if seen % 100_000_000 == 0:
                print(f"  ... scanned {seen / 1e6:.0f}M ligands", flush=True)
    return res


def combine_ligands(conf) -> list[dict]:
    """Merge library files into one deduplicated [{id, smiles}] list.

    With ``max_ligands`` > 0 only a subset (``sample``: random | head) is taken,
    streamed so catalog-size files (Enamine REAL) are never loaded whole.
    """
    from alchemfold.dock_config import _sanitize_id, _split_smiles_line

    files = list(getattr(conf, "ligand_files", []) or [])
    n_max = int(getattr(conf, "max_ligands", 0) or 0)
    fmt = str(getattr(conf, "ligand_file_format", "auto"))
    entries: list[dict] = []

    if n_max > 0 and files and not any(_is_csv(f) for f in files) and fmt in ("auto", "smiles", "cxsmiles"):
        mode = str(getattr(conf, "sample", "random"))
        print(f"Sampling {n_max} ligand(s) ({mode}) from {len(files)} file(s) ...")
        picked = _sample_stream(files, n_max, mode, int(getattr(conf, "sample_seed", 1)))
        for k, (f, line) in enumerate(picked, start=1):
            cx = fmt == "cxsmiles" or str(f).lower().replace(".bz2", "").replace(".gz", "").endswith(".cxsmiles")
            smi, name = _split_smiles_line(line, cx)
            if smi:
                entries.append({"id": _sanitize_id(name, f"lig{k}"), "smiles": smi})
    else:
        for path in files:
            entries.extend(load_ligands_from_file(path, fmt))
        if n_max > 0 and len(entries) > n_max:
            import random

            if str(getattr(conf, "sample", "random")) == "random":
                entries = random.Random(int(getattr(conf, "sample_seed", 1))).sample(entries, n_max)
            else:
                entries = entries[:n_max]

    merged: list[dict] = []
    seen: set[str] = set()
    for entry in entries:
        cid, base, k = entry["id"], entry["id"], 2
        while cid in seen:
            cid = f"{base}_{k}"
            k += 1
        seen.add(cid)
        merged.append({"id": cid, "smiles": entry["smiles"]})
    return merged


def split_shards(ligands: list[dict], n_shards: int, shard_size: int) -> list[list[dict]]:
    """Split into shards by count (n_shards) or by size (shard_size)."""
    total = len(ligands)
    if total == 0:
        return []
    if n_shards and n_shards > 0:
        n = min(n_shards, total)
        # Round-robin keeps shard sizes balanced.
        shards: list[list[dict]] = [[] for _ in range(n)]
        for i, lig in enumerate(ligands):
            shards[i % n].append(lig)
        return [s for s in shards if s]
    size = shard_size if shard_size and shard_size > 0 else total
    return [ligands[i:i + size] for i in range(0, total, size)]


def _shard_dock_yaml(conf, shard_smi: Path, shard_workdir: Path,
                     poses_dir: Path | None = None, results_csv: Path | None = None) -> dict:
    """Build a single-shard docking config (screened as a library)."""
    engine = str(conf.engine)
    gpus = int(getattr(getattr(conf, "slurm", None), "gpus_per_task", 1) or 0)
    cfg: dict = {
        "engine": engine,
        "workdir": str(shard_workdir),
        "out_dir": "docking_output",
        **({"poses_dir": str(poses_dir)} if poses_dir else {}),
        **({"results_csv": str(results_csv)} if results_csv else {}),
        "keep_raw": bool(getattr(conf, "keep_raw", False)),
        **({"diffdock_trajectory": True,
            "trajectories_dir": str(poses_dir.parent / "trajectories") if poses_dir else None}
           if getattr(conf, "diffdock_trajectory", False) else {}),
        "no_kernels": bool(getattr(conf, "no_kernels", False)),
        **({"cache_dir": str(conf.cache_dir)} if getattr(conf, "cache_dir", None) else {}),
        "output_format": getattr(conf, "output_format", "pdb"),
        "use_msa_server": bool(getattr(conf, "use_msa_server", True)),
        "seed": int(getattr(conf, "seed", 1)),
        "accelerator": str(getattr(conf, "accelerator", "gpu")),
        # GPUs per shard task: >1 makes Boltz run DDP across them.
        "devices": 1 if engine == "diffdock" else (
            max(1, gpus) if str(getattr(conf, "accelerator", "gpu")) == "gpu"
            else int(getattr(conf, "devices", 1))),
        "diffusion_samples": int(getattr(conf, "diffusion_samples", 1)),
        "recycling_steps": int(getattr(conf, "recycling_steps", 3)),
        "sampling_steps": int(getattr(conf, "sampling_steps", 200)),
        "predict_affinity": bool(getattr(conf, "predict_affinity", False)),
        "ligand_file": str(shard_smi),
        "ligand_file_format": "smiles",
        "proteins": [
            {k: v for k, v in (("id", getattr(p, "id", "A")),
                               ("sequence", getattr(p, "sequence", None)),
                               ("msa", getattr(p, "msa", None))) if v is not None}
            for p in (getattr(conf, "proteins", []) or [])
        ],
    }
    for key in ("receptor_pdb", "diffdock_command", "diffdock_inference_steps",
                "diffdock_model_dir", "diffdock_config", "boltz_command", "chai_command",
                "diffdock_python", "diffdock_dir", "diffdock_samples", "diffdock_batch_size"):
        value = getattr(conf, key, None)
        if value:
            cfg[key] = value
    if engine == "diffdock":
        cfg["diffdock_dedupe_esm"] = bool(getattr(conf, "diffdock_dedupe_esm", True))
    pocket = getattr(conf, "pocket", None)
    if pocket:
        cfg["pocket"] = {
            "max_distance": float(getattr(pocket, "max_distance", 6.0)),
            "force": bool(getattr(pocket, "force", False)),
            "contacts": [{"chain": c.chain, "residue": int(c.residue)}
                         for c in (getattr(pocket, "contacts", []) or [])],
        }
    # Receptor template + contact/bond constraints apply to every shard alike.
    if getattr(conf, "templates", None):
        cfg["templates"] = _plain(conf.templates)
    if getattr(conf, "constraints", None):
        cfg["constraints"] = _plain(conf.constraints)
    return cfg


def _plain(obj):
    """Namespaces (from the loaded config) -> plain dict/list for YAML."""
    from types import SimpleNamespace

    if isinstance(obj, SimpleNamespace):
        return {k: _plain(v) for k, v in vars(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj


def _slurm_ntasks(slurm) -> str:
    """Multi-GPU shard: one SLURM task per GPU (Lightning DDP is launched via srun)."""
    g = int(getattr(slurm, "gpus_per_task", 1))
    return f"#SBATCH --ntasks-per-node={g}\n" if g > 1 else ""


def _slurm_gres(slurm) -> str:
    g = int(getattr(slurm, "gpus_per_task", 1))
    if g <= 0:
        return ""
    gtype = str(getattr(slurm, "gpu_type", "") or "").strip()
    prefix = f"{gtype}:" if gtype else ""
    return f"#SBATCH --gres=gpu:{prefix}{g}\n"


def _conda_activate(slurm) -> str:
    env = str(getattr(slurm, "conda_env", "") or "").strip()
    if not env:
        return ""
    return (
        'source "$(conda info --base)/etc/profile.d/conda.sh"\n'
        f"conda activate {env}\n"
    )


def stage(config_path) -> int:
    conf = load_config(config_path)
    validate_config(conf)
    config_path = Path(config_path).expanduser().resolve()

    workdir = Path(conf.workdir).expanduser().resolve()
    shard_dir = workdir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Keep a copy of the exact config next to the results (reproducibility).
    if config_path.parent != workdir:
        try:
            shutil.copy2(config_path, workdir / "screen_config.yaml")
        except (OSError, shutil.SameFileError):
            pass

    ligands = combine_ligands(conf)
    if not ligands:
        raise ValueError("no ligands found in ligand_files")
    shards = split_shards(ligands, int(conf.n_shards), int(conf.shard_size))
    n = len(shards)
    width = max(4, len(str(n - 1)))

    for i, shard in enumerate(shards):
        tag = str(i).zfill(width)
        smi = shard_dir / f"shard_{tag}.smi"
        smi.write_text(
            "".join(f"{lig['smiles']} {lig['id']}\n" for lig in shard), encoding="utf-8"
        )
        shard_work = shard_dir / f"work_{tag}"
        import yaml

        (shard_dir / f"shard_{tag}.yaml").write_text(
            yaml.safe_dump(
                _shard_dock_yaml(conf, smi, shard_work, workdir / "poses",
                                 workdir / "results" / f"shard_{tag}.csv"),
                sort_keys=False),
            encoding="utf-8",
        )

    slurm = conf.slurm
    # SLURM job names follow the assigned job name (e.g. Boltz_dock / Boltz_dock_rank).
    job = str(getattr(conf, "jobname", "") or "").strip()
    dock_name = job or "screen_dock"
    rank_name = f"{job}_rank" if job else "screen_rank"
    account = f"#SBATCH --account={slurm.account}\n" if str(getattr(slurm, "account", "")).strip() else ""
    python = sys.executable

    array_sh = workdir / "dock_array.sh"
    array_sh.write_text(
        "#!/bin/bash\n"
        f"#SBATCH --job-name={dock_name}\n"
        f"#SBATCH --partition={slurm.partition}\n"
        f"{account}"
        f"#SBATCH --array=0-{n - 1}\n"
        f"#SBATCH --nodes={int(slurm.nodes)}\n"
        f"#SBATCH --cpus-per-task={int(slurm.cpus_per_task)}\n"
        f"{_slurm_ntasks(slurm)}"
        f"{_slurm_gres(slurm)}"
        f"#SBATCH --mem={slurm.mem}\n"
        f"#SBATCH --time={slurm.time}\n"
        "set -euo pipefail\n"
        "trap 'echo \"[FAILED] line $LINENO: $BASH_COMMAND (exit $?)\" >&2' ERR\n"
        f"{_conda_activate(slurm)}"
        f'SHARD=$(printf "%0{width}d" "$SLURM_ARRAY_TASK_ID")\n'
        f'exec {python} -m alchemfold.dock_run --config "{shard_dir}/shard_${{SHARD}}.yaml"\n',
        encoding="utf-8",
    )
    array_sh.chmod(array_sh.stat().st_mode | 0o100)

    rp = str(getattr(slurm, "rank_partition", "") or "").strip()
    rank_partition = f"#SBATCH --partition={rp}\n" if rp else ""
    rank_sh = workdir / "rank.sh"
    rank_sh.write_text(
        "#!/bin/bash\n"
        f"#SBATCH --job-name={rank_name}\n"
        # Ranking is CPU-only: never use the GPU partition (clusters reject a gpu
        # partition request with no GPU). Use rank_partition, else the cluster default.
        f"{rank_partition}"
        f"{account}"
        "#SBATCH --nodes=1\n"
        "#SBATCH --cpus-per-task=2\n"
        "#SBATCH --mem=8G\n"
        "#SBATCH --time=2:00:00\n"
        "set -euo pipefail\n"
        f"{_conda_activate(slurm)}"
        f'exec {python} -m alchemfold.screen --config "{config_path}" --rank\n',
        encoding="utf-8",
    )
    rank_sh.chmod(rank_sh.stat().st_mode | 0o100)

    submit_sh = workdir / "submit_screen.sh"
    submit_sh.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        f'cd "{workdir}"\n'
        "if ! ARRAY_ID=$(sbatch --parsable dock_array.sh); then\n"
        '    echo "ERROR: docking array submission failed" >&2; exit 1\n'
        "fi\n"
        'echo "Docking array job: $ARRAY_ID"\n'
        "sbatch --dependency=afterok:${ARRAY_ID} rank.sh\n"
        'echo "Ranking job queued (runs after the array completes)."\n',
        encoding="utf-8",
    )
    submit_sh.chmod(submit_sh.stat().st_mode | 0o100)

    if str(conf.engine) == "diffdock":
        from alchemfold.diffdock.engine import preflight

        for w in preflight(conf):
            print(f"WARNING (before you submit): {w}")
    print(f"Job folder: {workdir}")
    print(f"Staged {len(ligands)} ligand(s) into {n} shard(s) under {shard_dir}")
    print(f"Submit the screen (array + ranking) with:\n    bash {submit_sh}")
    return 0


# --------------------------------------------------------------------------- rank


def _parse_diffdock_confidence(ligand_dir: Path) -> tuple[float | None, Path | None]:
    best, best_path = None, None
    for sdf in ligand_dir.rglob("*.sdf"):
        m = re.search(r"confidence(-?\d+\.?\d*)", sdf.name)
        if m:
            value = float(m.group(1))
            if best is None or value > best:
                best, best_path = value, sdf
    return best, best_path


def _scrape_json_scores(ligand_dir: Path) -> dict[str, float]:
    found: dict[str, float] = {}
    for jf in ligand_dir.rglob("*.json"):
        try:
            data = json.loads(jf.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            k = str(key).lower()
            if k in _SCORE_DIRECTION and isinstance(value, (int, float)):
                # Keep the best value seen for each key.
                better = _SCORE_DIRECTION[k]
                if k not in found or (value > found[k]) == better:
                    found[k] = float(value)
    return found


def _pick_metric(conf, scores: dict[str, float], diffdock_conf: float | None):
    requested = str(getattr(conf.ranking, "metric", "auto"))
    # Friendly aliases -> the real score names written by Boltz/Chai.
    requested = {"affinity": "affinity_pred_value", "binder": "affinity_probability_binary",
                 "confidence": "confidence_score" if scores and "confidence_score" in scores
                 else "confidence", "plddt": "complex_plddt" if scores and "complex_plddt" in scores
                 else "plddt"}.get(requested, requested)
    if requested != "auto":
        if requested == "confidence" and diffdock_conf is not None and not scores:
            return "confidence", diffdock_conf
        return requested, scores.get(requested)
    # auto: try the engine's priority list, then diffdock filename confidence.
    for key in _AUTO_METRIC.get(str(conf.engine), ()):  # noqa: B007
        if key in scores:
            return key, scores[key]
    if diffdock_conf is not None:
        return "confidence", diffdock_conf
    # fall back to any known score
    for key, value in scores.items():
        return key, value
    return "none", None


def _rank_batched(conf, workdir: Path) -> int | None:
    """Merge per-shard results CSVs (batched Boltz). Returns None if none exist."""
    import csv as _csv

    files = sorted((workdir / "results").glob("shard_*.csv"))
    if not files:
        return None
    rows: list[dict] = []
    failed = 0
    for f in files:
        with f.open(newline="", encoding="utf-8") as fh:
            for r in _csv.DictReader(fh):
                if r.get("status") != "ok":
                    failed += 1
                    continue
                scores = {}
                for k, v in r.items():
                    if k in _SCORE_DIRECTION and v not in ("", None):
                        scores[k] = float(v)
                metric, value = _pick_metric(conf, scores, None)
                if value is None:
                    continue
                r.update(metric=metric, score=value, shard=f.stem)
                rows.append(r)
    if not rows:
        print("No scored predictions found to rank.", file=sys.stderr)
        return 1
    order = str(getattr(conf.ranking, "order", "auto"))
    metric_name = rows[0]["metric"]
    descending = _SCORE_DIRECTION.get(metric_name, True) if order == "auto" else (order == "desc")
    rows.sort(key=lambda r: r["score"], reverse=descending)
    out_csv = workdir / str(getattr(conf.ranking, "output", "ranking.csv"))
    cols = ["rank", "ligand_id", "smiles", "metric", "score",
            *[c for c in rows[0] if c in _SCORE_DIRECTION or c in (
                "ligand_iptm", "protein_iptm", "complex_plddt", "complex_iplddt")], "pose", "trajectory"]
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(dict.fromkeys(cols)), extrasaction="ignore")
        w.writeheader()
        for i, r in enumerate(rows, start=1):
            w.writerow({**r, "rank": i})
    print(f"Ranked {len(rows)} ligand(s) by '{metric_name}' "
          f"({'desc' if descending else 'asc'}); {failed} failed/unscored.")
    print(f"All results: {out_csv}\nAll poses:   {workdir / 'poses'}")
    return 0


def cleanup(config_path, *, force: bool = False) -> int:
    """Delete intermediate files (split library + per-shard work folders).

    Keeps poses/, results/, ranking.csv, screen.yaml and the submit scripts. Unless
    ``force``, it only cleans when every staged ligand has a result row and none
    failed (a failed run keeps ``shards/`` so it can be re-run).
    """
    import csv as _csv

    conf = load_config(config_path)
    workdir = Path(conf.workdir).expanduser().resolve()
    shard_dir = workdir / "shards"
    if not shard_dir.is_dir():
        print("Nothing to clean (no shards/ folder).")
        return 0
    if not force:
        staged = 0
        for f in shard_dir.glob("shard_*.smi"):
            staged += sum(1 for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
        done = failed = 0
        for f in (workdir / "results").glob("shard_*.csv"):
            with f.open(newline="", encoding="utf-8") as fh:
                for r in _csv.DictReader(fh):
                    done += 1
                    failed += r.get("status") != "ok"
        if done < staged or failed:
            print(f"Keeping intermediate files: {done}/{staged} ligand(s) have results, "
                  f"{failed} failed (re-run the array to resume, then rank again; "
                  "or `screen clean --force`).")
            return 0
    size = sum(p.stat().st_size for p in shard_dir.rglob("*") if p.is_file())
    shutil.rmtree(shard_dir, ignore_errors=True)
    print(f"Removed intermediate files: {shard_dir} ({size / 1e6:.1f} MB). "
          "Kept poses/, results/, ranking.csv, screen.yaml.")
    return 0


def status(config_path) -> int:
    """Report how many compounds have finished, out of the total staged.

    A screen runs asynchronously as a SLURM array, so this scans the shard work
    folders and counts ligands that produced a usable score. Safe to run at any
    time, including while the array is still going.
    """
    from chemflow.utils.progress import Progress, format_clock

    conf = load_config(config_path)
    validate_config(conf)
    workdir = Path(conf.workdir).expanduser().resolve()
    shard_dir = workdir / "shards"

    # Batched engines keep one results.csv instead of per-ligand folders.
    results_csv = workdir / "results.csv"
    if results_csv.is_file():
        import csv as _csv

        with results_csv.open(encoding="utf-8") as fh:
            rows = list(_csv.DictReader(fh))
        ok = sum(1 for r in rows if (r.get("status") or "").lower() == "ok")
        print(f"{results_csv}: {len(rows)} compound(s) recorded, {ok} ok, "
              f"{len(rows) - ok} failed")
        return 0

    staged = scored = failed = 0
    per_shard = []
    for ligands_root in sorted(shard_dir.glob("work_*/ligands")):
        dirs = [p for p in ligands_root.iterdir() if p.is_dir()]
        shard_ok = 0
        for ligand_dir in dirs:
            scores = _scrape_json_scores(ligand_dir)
            dd_conf, _ = _parse_diffdock_confidence(ligand_dir)
            _metric, value = _pick_metric(conf, scores, dd_conf)
            shard_ok += value is not None
        staged += len(dirs)
        scored += shard_ok
        failed += len(dirs) - shard_ok
        per_shard.append((ligands_root.parent.name, shard_ok, len(dirs)))

    if not staged:
        print(f"No staged ligands found under {shard_dir}. "
              "Has `alchemfold screen stage` run?", file=sys.stderr)
        return 1

    for name, ok, total in per_shard:
        bar_len = 20
        filled = int(bar_len * ok / total) if total else 0
        print(f"  {name:<14} [{'#' * filled}{'.' * (bar_len - filled)}] "
              f"{ok}/{total}")
    pct = 100.0 * scored / staged
    print(f"\nFinished {scored}/{staged} compounds ({pct:.1f}%); "
          f"{staged - scored} still running or failed.")
    if scored == staged:
        print("All compounds complete — rank them with: "
              f"alchemfold screen rank {config_path}")
    return 0


def rank(config_path) -> int:
    conf = load_config(config_path)
    validate_config(conf)
    workdir = Path(conf.workdir).expanduser().resolve()
    shard_dir = workdir / "shards"

    batched = _rank_batched(conf, workdir)
    if batched is not None:
        if batched == 0 and bool(getattr(conf, "cleanup", True)):
            cleanup(config_path)
        return batched

    rows: list[dict] = []
    for ligands_root in shard_dir.glob("work_*/ligands"):
        for ligand_dir in sorted(p for p in ligands_root.iterdir() if p.is_dir()):
            scores = _scrape_json_scores(ligand_dir)
            dd_conf, dd_path = _parse_diffdock_confidence(ligand_dir)
            metric, value = _pick_metric(conf, scores, dd_conf)
            if value is None:
                continue
            structure = None
            for pattern in ("*.pdb", "*.cif", "*.sdf"):
                hits = sorted(ligand_dir.rglob(pattern))
                if hits:
                    structure = dd_path if (dd_path and pattern == "*.sdf") else hits[0]
                    break
            rows.append({
                "ligand_id": ligand_dir.name,
                "shard": ligands_root.parent.name,
                "metric": metric,
                "score": value,
                "structure": str(structure) if structure else "",
            })

    if not rows:
        print("No scored predictions found to rank (check the docking outputs).",
              file=sys.stderr)
        return 1

    # Sort: order 'auto' uses the metric's natural direction.
    order = str(getattr(conf.ranking, "order", "auto"))
    metric_name = rows[0]["metric"]
    descending = _SCORE_DIRECTION.get(metric_name, True) if order == "auto" else (order == "desc")
    rows.sort(key=lambda r: r["score"], reverse=descending)

    top_k = int(conf.ranking.top_k)
    out_csv = workdir / str(getattr(conf.ranking, "output", "ranking.csv"))
    import csv as _csv

    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = _csv.writer(handle)
        writer.writerow(["rank", "ligand_id", "shard", "metric", "score", "structure"])
        for i, r in enumerate(rows, start=1):
            writer.writerow([i, r["ligand_id"], r["shard"], r["metric"], r["score"], r["structure"]])

    top_dir = workdir / "top"
    top_dir.mkdir(exist_ok=True)
    for r in rows[:top_k]:
        if r["structure"] and Path(r["structure"]).is_file():
            dest = top_dir / f"{r['ligand_id']}{Path(r['structure']).suffix}"
            try:
                shutil.copy(r["structure"], dest)
            except OSError:
                pass

    print(f"Ranked {len(rows)} ligand(s) by '{metric_name}' "
          f"({'desc' if descending else 'asc'}).")
    print(f"Full ranking: {out_csv}")
    print(f"Top {min(top_k, len(rows))} structures copied to: {top_dir}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="AlchemFold virtual screening (shard + SLURM array + rank).",
    )
    parser.add_argument("--config", required=True, help="Screening YAML configuration")
    parser.add_argument("--rank", action="store_true",
                        help="Rank completed results instead of staging")
    args = parser.parse_args(argv)
    return rank(args.config) if args.rank else stage(args.config)


if __name__ == "__main__":
    raise SystemExit(main())
