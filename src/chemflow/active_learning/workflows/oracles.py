"""The docking stage: which engine, what it needs, and what it leaves behind.

An engine is described once in ``_ENGINES`` — the receptor it takes, the target
columns it writes and which way each one points, and whether its poses can feed
the GNINA rescore pass. Everything downstream reads that registry instead of
hard-coding engine names, so the loop cannot promise a metric the oracle never
produces, or rank a kcal/mol energy as if higher were better.

Also here: the optional DiffDock pose GATE, a cheap docking pass that decides
which compounds are worth the expensive one.
"""

from __future__ import annotations

import csv
import os
import random
import shutil
from pathlib import Path

from chemflow.active_learning.workflows.fetch_batch import _read_batch
from chemflow.active_learning.workflows.utils import (
    _pass_count,
    _run,
    _spearman,
    _write_batch,
    stage_wrap,
)


# What each docking engine needs as input, what it produces, and where its poses land.
#   receptor     what `receptor:` must point at
#   metric       the training target its score becomes
#   lower        True if a lower score is better
#   columns      {metric: column in the oracle's CSV}
#   poses        glob (relative to the round dir) where its poses end up, or "" if the
#                engine cannot feed the GNINA rescore step
#   pose_kind    "pv" = Schrodinger pose-viewer (needs splitting), "sdf_dir" = a folder
#                of per-ligand .sdf
_ENGINES: dict[str, dict] = {
    "vsw": {"receptor": "Glide grid .zip", "metric": "docking_score", "lower": True,
            "columns": {"docking_score": "score"},
            "poses": "*SP_OUT_1*pv.maegz", "pose_kind": "pv"},
    "glide": {"receptor": "Glide grid .zip", "metric": "docking_score", "lower": True,
              "columns": {"docking_score": "score"},
              "poses": "*_pv.maegz", "pose_kind": "pv"},
    "vina": {"receptor": "receptor .pdbqt", "metric": "vina_score", "lower": True,
             "columns": {"vina_score": "score"},
             "poses": "", "pose_kind": ""},
    "gnina": {"receptor": "receptor .pdb (+ a box in oracle_options)",
              "metric": "cnn_affinity", "lower": False,
              # cnn_vs is GNINA's own virtual-screening composite,
              # CNNscore x CNNaffinity: pose confidence times predicted affinity.
              # gnina writes it as CNN_VS; when it does not, the loop derives it.
              "columns": {"cnn_affinity": "cnn_affinity", "cnn_score": "cnn_score",
                          "cnn_vs": "CNN_VS", "gnina_affinity": "affinity"},
              # The CNN numbers are predicted pK-like scores (higher = better) but
              # gnina_affinity is the Vina-style energy in kcal/mol — the opposite.
              "lower_by": {"gnina_affinity": True, "cnn_vs": False},
              "poses": "oracle_gnina/poses", "pose_kind": "sdf_dir"},
    # Column names follow what the screen actually writes (alchemfold.screen); the
    # metric name on the left is the training-target label.
    "diffdock": {"receptor": "receptor .pdb", "metric": "diffdock_confidence",
                 "lower": False, "columns": {"diffdock_confidence": "confidence"},
                 "poses": "oracle_diffdock/poses", "pose_kind": "sdf_dir"},
    # Boltz-2's affinity_pred_value is dG-like: LOWER = stronger binder. (Its
    # affinity_probability_binary is the higher-is-better one.)
    "boltz2": {"receptor": "protein sequence / FASTA", "metric": "affinity_pred_value",
               "lower": True,
               "columns": {"affinity_pred_value": "affinity_pred_value",
                           "affinity_probability_binary": "affinity_probability_binary"},
               "lower_by": {"affinity_probability_binary": False},
               "poses": "", "pose_kind": ""},
}


# Built-in oracle wrapper contracts (you provide the wrapper scripts): each reads
# the batch .smi (SMILES<TAB>id), runs **ligand preparation then docking**, and
# writes {out} as CSV 'id,score'. Enamine REAL is raw SMILES, so prep is required.
#   - glide : LigPrep -> Glide SP
#   - vina  : Meeko/OpenBabel -> pdbqt -> AutoDock Vina
#   - vsw   : Schrodinger Virtual Screening Workflow (LigPrep + HTVS->SP->XP in one)
#
# `gnina` is the exception: it needs no wrapper script, because ChemFlow drives GNINA
# itself (RDKit 3D prep + one batched docking call). Its {options} come from the config's
# `oracle_options` (or a per-oracle `options:`) and MUST carry a box, e.g.
#   oracle_options: "--gnina-autobox-ligand crystal.sdf --gnina-exhaustiveness 8"
_BUILTIN_ORACLE = {
    "glide": "glide_dock.sh {batch} {receptor} {out}",
    "vina": "vina_dock.sh {batch} {receptor} {out}",
    "vsw": "vsw_dock.sh {batch} {receptor} {out}",
    # ML co-folding affinity (AlchemFold / Boltz-2): {receptor} is the protein
    # sequence/FASTA; the wrapper co-folds each ligand and writes id,score (pIC50).
    "boltz2": "boltz2_screen.sh {batch} {receptor} {out}",
    # GNINA CNN docking, run directly by ChemFlow — no wrapper script needed.
    # NOTE: the default score is CNNaffinity, where HIGHER is better, so a gnina
    # oracle normally wants `lower_is_better: false`.
    "gnina": ("chemflow alchemfold dock-batch --engine gnina --ligands {batch} "
              "--receptor {receptor} --out {out} --workdir {workdir} {options}"),
    # DiffDock-L, also run directly. Its score is the pose CONFIDENCE (higher = better),
    # NOT an affinity — it says "this pose looks right", not "this compound binds". It is
    # usually better used as the cheap `gate:` than as the primary oracle; as an oracle it
    # earns its place in a multi-oracle run, or as a pose source for a later GNINA rescore
    # (its poses land in <round>/oracle_diffdock/poses).
    "diffdock": ("chemflow alchemfold dock-batch --engine diffdock --ligands {batch} "
                 "--receptor {receptor} --out {out} --workdir {workdir} {options}"),
}

_HIGHER_IS_BETTER_ORACLES = {"gnina", "diffdock"}

_RESCORE_LOWER = {"cnn_affinity": False, "cnn_score": False,
                  "cnn_vs": False}

_RESCORE_GNINA = {
    "name": "gnina_rescore",
    "metrics": {"cnn_affinity": "cnn_affinity", "cnn_score": "cnn_score",
                "cnn_vs": "CNN_VS"},
    "lower_is_better": False,
    "command": ("chemflow alchemfold dock-batch --engine gnina --ligands {poses} "
                "--receptor {receptor} --out {out} --workdir {workdir} "
                "--gnina-mode score {options}"),
}

def metric_directions(engine: str) -> dict[str, bool]:
    """{target column: lower_is_better} for one engine, per-column overrides applied.

    An engine's ``lower`` flag describes its PRIMARY metric; auxiliary columns can
    run the other way (gnina_affinity, affinity_probability_binary), and a run that
    acquires on one of those must not be inverted.
    """
    spec = _ENGINES[engine]
    lower = {m: bool(spec["lower"]) for m in spec["columns"]}
    lower.update(spec.get("lower_by", {}))
    return lower

def _engine_spec(name: str, conf: dict) -> dict:
    """One docking engine -> an oracle spec, with its input/output contract applied."""
    engine = _ENGINES.get(name)
    if engine is None:
        raise ValueError(f"docking_engine must be one of {sorted(_ENGINES)} (got {name!r})")
    lower = bool(conf.get("lower_is_better_override", engine["lower"]))
    directions = metric_directions(name)
    if "lower_is_better_override" in conf:      # the override speaks for the PRIMARY metric
        directions[engine["metric"]] = lower
    return {
        "name": name,
        "receptor": conf.get("receptor", ""),
        "metric": engine["metric"],
        "metrics": dict(engine["columns"]),
        "lower_is_better": lower,
        "lower_by": directions,
        "modules": list(conf.get("modules") or []),
        # Docking is the stage worth submitting first: it is the one that
        # wants 32 cores and scratch for hours.
        "command": stage_wrap((conf.get("oracle_command") or "").strip(),
                              "dock", conf),
        "options": (conf.get("oracle_options") or "").strip(),
        "pass_to_next": conf.get("oracle_pass_to_next", "100%"),
        "poses": engine["poses"],
        "pose_kind": engine["pose_kind"],
        "receptor_kind": engine["receptor"],
    }

def _rescore_spec(conf: dict, docking: dict) -> dict | None:
    """The optional GNINA rescore oracle, or None when rescoring is off."""
    choice = str(conf.get("rescore", "gnina") or "none").strip().lower()
    if choice in ("", "none", "no", "false", "0"):
        return None
    if choice != "gnina":
        raise ValueError(f"rescore must be 'gnina' or 'none' (got {choice!r})")
    if docking["name"] == "gnina":
        # Rescoring GNINA poses with GNINA would re-derive the columns the docking
        # step already wrote. Skip it rather than pay twice for the same numbers.
        print("rescore: skipped — the gnina oracle already reports cnn_affinity and "
              "cnn_score, so there is nothing to add.", flush=True)
        return None
    if not docking["poses"]:
        raise ValueError(
            f"rescore: gnina needs poses, but the '{docking['name']}' oracle does not "
            "expose any. Set rescore: none, or dock with an engine that writes poses "
            "(vsw/glide/gnina/diffdock).")
    receptor = str(conf.get("rescore_receptor") or "").strip()
    if not receptor:
        candidate = str(conf.get("receptor") or "")
        if candidate.lower().endswith((".pdb", ".ent")):
            receptor = candidate            # the docking receptor is already a PDB
        elif docking["pose_kind"] == "pv":
            receptor = ""                   # split out of the pose-viewer file at run time
        else:
            raise ValueError(
                "rescore: gnina needs a receptor .pdb — set rescore_receptor "
                f"(the docking receptor is {candidate!r}, which GNINA cannot read).")
    spec = dict(_RESCORE_GNINA)
    spec.update({
        "receptor": receptor,
        "metric": "cnn_affinity",
        "lower_by": dict(_RESCORE_LOWER),
        "modules": list(conf.get("rescore_modules") or []),
        "options": (conf.get("rescore_options") or "").strip(),
        "pass_to_next": "100%",             # a rescore never filters
        "poses": "",
        "pose_kind": "",
        "from_poses_of": docking["name"],
    })
    # The rescore is the other GPU stage; with gpu_jobs: submit it goes out to
    # its own job so the driver's allocation can be CPU-only.
    spec["command"] = stage_wrap(spec["command"], "rescore", conf)
    return spec

def _parse_oracles(conf: dict) -> list[dict]:
    """Normalize the config's oracle(s) into a list of spec dicts.

    Accepts structured ``oracles: [{name, receptor, metric, lower_is_better,
    modules, command}]``, a plain ``oracles: [name, ...]``, or the single-oracle
    top-level fields (oracle/receptor/modules/oracle_command/lower_is_better).
    """
    engine = str(conf.get("docking_engine") or "").strip().lower()
    if engine:
        docking = _engine_spec(engine, conf)
        specs = [docking]
        rescore = _rescore_spec(conf, docking)
        if rescore is not None:
            specs.append(rescore)
        _warn_on_score_direction(specs)
        return specs

    raw = conf.get("oracles")
    specs: list[dict] = []
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        for o in raw:
            specs.append({
                "name": str(o.get("name", "")).lower(),
                "receptor": o.get("receptor", conf.get("receptor", "")),
                "metric": o.get("metric") or "score",
                "lower_is_better": bool(o.get("lower_is_better", conf.get("lower_is_better", True))),
                "modules": list(o.get("modules") or []),
                "command": (o.get("command") or "").strip(),
                "options": (o.get("options") or conf.get("oracle_options") or "").strip(),
                "pass_to_next": o.get("pass_to_next",
                                      conf.get("oracle_pass_to_next", "100%")),
            })
    elif isinstance(raw, list) and raw:
        for name in raw:
            specs.append({"name": str(name).lower(), "receptor": conf.get("receptor", ""),
                          "metric": "score", "lower_is_better": bool(conf.get("lower_is_better", True)),
                          "modules": list(conf.get("modules") or []), "command": "",
                          "options": (conf.get("oracle_options") or "").strip(),
                          "pass_to_next": conf.get("oracle_pass_to_next", "100%")})
    if not specs:
        specs.append({"name": str(conf.get("oracle", "glide")).lower(),
                      "receptor": conf.get("receptor", ""), "metric": "score",
                      "lower_is_better": bool(conf.get("lower_is_better", True)),
                      "modules": list(conf.get("modules") or []),
                      # Docking is the stage worth submitting first: it is the one that
        # wants 32 cores and scratch for hours.
        "command": stage_wrap((conf.get("oracle_command") or "").strip(),
                              "dock", conf),
                      "options": (conf.get("oracle_options") or "").strip(),
                      "pass_to_next": conf.get("oracle_pass_to_next", "100%")})
    for spec in specs:                       # legacy specs: fill the new fields
        spec.setdefault("metrics", {spec["metric"]: "score"})
        engine = _ENGINES.get(spec["name"], {})
        spec.setdefault("poses", engine.get("poses", ""))
        spec.setdefault("pose_kind", engine.get("pose_kind", ""))
    _warn_on_score_direction(specs)
    return specs

def _warn_on_score_direction(specs: list[dict]) -> None:
    """Catch the easiest way to silently invert an active-learning run.

    Every classical docking oracle reports an energy where LOWER is better, so
    ``lower_is_better`` defaults to true. GNINA's CNNaffinity and Boltz-2's pIC50 are the
    opposite. Getting this wrong does not crash — it just optimises for the worst
    compounds in the library for however many rounds the job lasts, so it is worth a loud
    warning rather than a silent default.
    """
    for spec in specs:
        if spec["name"] in _HIGHER_IS_BETTER_ORACLES and spec["lower_is_better"]:
            print(f"WARNING: oracle '{spec['name']}' reports a score where HIGHER is better "
                  f"(GNINA CNNaffinity / DiffDock confidence), but "
                  f"lower_is_better is true. Acquisition will chase the WORST compounds. "
                  f"Set lower_is_better: false (or switch the metric, e.g. "
                  f"--gnina-metric affinity for kcal/mol).",
                  flush=True)

def _read_scores(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = row.get("id") or row.get("ID") or row.get("name")
            sc = row.get("score") or row.get("glide_score") or row.get("r_i_docking_score")
            if cid is not None and sc not in (None, ""):
                out[str(cid)] = float(sc)
    return out

def _read_scores_multi(path: Path, columns: dict[str, str]) -> dict[str, dict]:
    """Read an oracle CSV into {id: {metric: value}} using a {metric: column} map.

    A column that is absent is skipped, so an oracle that reports fewer fields than
    its registry entry promises still contributes what it has.
    """
    rows: dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        names = reader.fieldnames or []
        resolved = {}
        for metric, column in columns.items():
            match = next((c for c in (column, metric, "score", "glide_score",
                                      "r_i_docking_score") if c in names), None)
            if match:
                resolved[metric] = match
        for row in reader:
            cid = row.get("id") or row.get("ID") or row.get("name") or row.get("ligand_id")
            if not cid:
                continue
            values = {}
            for metric, column in resolved.items():
                raw = row.get(column)
                if raw not in (None, ""):
                    try:
                        values[metric] = float(raw)
                    except ValueError:
                        pass
            if values:
                rows[str(cid).strip()] = values
    return rows

def _resolve_poses(rdir: Path, source: dict | None, dry_run: bool) -> tuple[str, str]:
    """Find the docking engine's poses for the rescore step.

    Returns ``(poses_path, receptor_pdb)``. A Schrodinger pose-viewer file is split
    into receptor.pdb + ligands.sdf (GNINA needs them apart, and the split carries the
    docking scores onto the ligands' SD fields); an engine that writes a folder of
    per-ligand .sdf is passed through as-is.
    """
    if source is None or not source.get("poses"):
        raise FileNotFoundError("rescore: the docking oracle exposes no poses")
    if dry_run:
        return str(rdir / source["poses"]), ""

    matches = sorted(rdir.glob(source["poses"]))
    if not matches:
        matches = sorted(rdir.glob("**/" + source["poses"].lstrip("*/")))
    if not matches:
        raise FileNotFoundError(
            f"rescore: no poses matched {source['poses']!r} under {rdir}. "
            "Did the docking step keep them? (VSW needs VSW_KEEP=1 / -no_cleanup.)")
    poses = matches[0]

    if source.get("pose_kind") == "pv":
        out_dir = rdir / "rescore_in"
        receptor_pdb, ligands = out_dir / "receptor.pdb", out_dir / "ligands.sdf"
        if not (receptor_pdb.is_file() and ligands.is_file()):
            out_dir.mkdir(parents=True, exist_ok=True)
            script = Path(__file__).resolve().parents[3] / "scripts" / "pv_split.py"
            schrodinger = os.environ.get("SCHRODINGER", "")
            runner = [f"{schrodinger}/run", "python3"] if schrodinger else [sys.executable]
            cmd = " ".join(runner + [str(script), str(poses), "--outdir", str(out_dir)])
            print(f"  rescore: splitting {poses.name} -> receptor.pdb + ligands.sdf")
            _run(cmd, dry_run=False)
        return str(ligands), str(receptor_pdb)
    return str(poses), ""

def _oracle_command_for(spec: dict) -> str:
    tmpl = (spec.get("command") or "").strip()
    if tmpl:
        return tmpl
    name = spec["name"]
    if name not in _BUILTIN_ORACLE:
        raise ValueError(
            f"oracle must be one of {sorted(_BUILTIN_ORACLE)} (or set a command); got {name!r}")
    return _BUILTIN_ORACLE[name]

def _oracle_template(conf: dict) -> str:
    tmpl = (conf.get("oracle_command") or "").strip()
    if tmpl:
        return tmpl
    oracle = str(conf.get("oracle", "glide")).lower()
    if oracle not in _BUILTIN_ORACLE:
        raise ValueError(
            f"oracle must be one of {sorted(_BUILTIN_ORACLE)} (or set oracle_command); got {oracle!r}")
    return _BUILTIN_ORACLE[oracle]

def _run_oracle_chain(rdir: Path, run_specs: list[dict], all_specs: list[dict],
                      batch: Path, records: list[tuple[str, str]],
                      labels_rows: dict, *, dry_run: bool, label: str) -> None:
    """Dock (and rescore) one batch, writing every metric into ``labels_rows``.

    The oracles run IN ORDER as a funnel: each scores its input batch, then only its
    top ``pass_to_next`` compounds (by its own score) go to the next one — Glide SP
    then GNINA rescoring, in miniature. Resumable: a finished
    ``oracle_scores*.csv`` in ``rdir`` is reused rather than re-docked, which is what
    lets a run survive the 10-day walltime.

    ``run_specs`` is what to run now (empty when there is nothing to dock);
    ``all_specs`` is the full chain, needed to find the oracle a rescore step takes
    its poses from.
    """
    single = len(all_specs) == 1
    cascade_batch = Path(batch)
    cascade_records = (_read_batch(cascade_batch)
                       if (not dry_run and cascade_batch.is_file()) else list(records))
    for pos, spec in enumerate(run_specs):
        out_name = "oracle_scores.csv" if single else f"oracle_scores_{spec['name']}.csv"
        scores_csv = rdir / out_name
        n_batch = len(cascade_records)
        if not dry_run and scores_csv.exists() and scores_csv.stat().st_size > 0:
            print(f"  {label} {spec['name']} already scored — reusing {scores_csv.name}")
        else:
            receptor = spec.get("receptor", "")
            fields = {"batch": cascade_batch, "receptor": receptor, "out": scores_csv,
                      "workdir": rdir / f"oracle_{spec['name']}",
                      "options": spec.get("options", "")}
            if spec.get("from_poses_of"):          # the GNINA rescore step
                source = next((o for o in all_specs
                               if o["name"] == spec["from_poses_of"]), None)
                poses, split_receptor = _resolve_poses(rdir, source, dry_run)
                fields["poses"] = poses
                if not receptor and split_receptor:
                    fields["receptor"] = split_receptor
                if not fields["receptor"]:
                    if dry_run and (source or {}).get("pose_kind") == "pv":
                        # Nothing has been docked yet, so the receptor cannot be
                        # split out of a pose file that does not exist. Show the
                        # path the real run will use instead of refusing to plan.
                        fields["receptor"] = str(rdir / "rescore_in" / "receptor.pdb")
                    else:
                        raise FileNotFoundError(
                            "rescore: gnina has no receptor .pdb — set rescore_receptor")
            cmd = _oracle_command_for(spec).format(**fields)
            _run(cmd, dry_run=dry_run, modules=spec.get("modules") or [])
        if not dry_run and scores_csv.exists():
            returned_rows = _read_scores_multi(
                scores_csv, spec.get("metrics", {spec["metric"]: "score"}))
            returned = {cid: v[spec["metric"]] for cid, v in returned_rows.items()
                        if spec["metric"] in v}
            # How many of the compounds we sent did this oracle actually score?
            if n_batch:
                pct = 100.0 * len(returned) / n_batch
                missing = n_batch - len(returned)
                print(f"  oracle {spec['name']}: {len(returned)}/{n_batch} "
                      f"compounds scored ({pct:.1f}%)"
                      + (f", {missing} missing — check the docking logs"
                         if missing else ""))
            for cid, values in returned_rows.items():
                labels_rows.setdefault(cid, {}).update(values)

            # Funnel: keep this oracle's TOP compounds for the next oracle.
            if pos + 1 < len(run_specs):
                nxt = run_specs[pos + 1]["name"]
                ranked = [cid for cid, _ in cascade_records if cid in returned]
                ranked.sort(key=lambda c: returned[c],
                            reverse=not spec["lower_is_better"])
                keep = _pass_count(spec.get("pass_to_next", "100%"), len(ranked))
                if keep < len(cascade_records):
                    keep_ids = set(ranked[:keep])
                    cascade_records = [(c, s) for c, s in cascade_records if c in keep_ids]
                    cascade_batch = rdir / f"batch_{nxt}.smi"
                    _write_batch(cascade_batch, cascade_records)
                    print(f"  funnel: top {keep} by {spec['metric']} "
                          f"({spec.get('pass_to_next', '100%')}) -> oracle {nxt}"
                          + (f"; {len(ranked) - keep} dropped, "
                             f"{n_batch - len(ranked)} unscored also dropped"
                             if n_batch - len(ranked) else ""))

GATE_METRIC = "diffdock_confidence"     # labels.csv column holding the DiffDock confidence

def extract_round_outputs(rdir: Path, specs: list[dict], conf: dict, rnd: int,
                          labels_rows: dict, smiles_by_id: dict, *,
                          dry_run: bool, poses: bool = True) -> list[Path]:
    """Leave a round's docking results in files you can open.

    The loop's own currency is ``labels.csv``, but a round is also a docking run
    you will want to look at: the receptor as a PDB, the poses as one SDF with
    the scores on them, and a flat CSV of this round's numbers. The pose-viewer
    split already exists for the rescore step, so this reuses it rather than
    reading Schrodinger files twice.

    Names come from the config and may carry ``{number}`` (the round index).
    Returns what was written; missing Schrodinger is a warning, not a failure —
    the campaign must not stop because a convenience file could not be made.
    """
    want_receptor = bool(conf.get("extract_receptor_pdb")) and poses
    want_poses = bool(conf.get("extract_ligand_pose")) and poses
    csv_name = str(conf.get("docking_csv") or "")
    if dry_run or not (want_receptor or want_poses or csv_name):
        return []

    def named(template: str) -> Path:
        return rdir / template.format(number=rnd, round=rnd)

    written: list[Path] = []
    docking = next((s for s in specs if not s.get("from_poses_of")), None)

    if (want_receptor or want_poses) and docking is not None:
        try:
            poses, receptor_pdb = _resolve_poses(rdir, docking, dry_run=False)
            if want_poses and Path(poses).is_file():
                target = named(str(conf.get("ligand_pose") or "poses_round{number}.sdf"))
                shutil.copyfile(poses, target)
                written.append(target)
            if want_receptor and receptor_pdb and Path(receptor_pdb).is_file():
                target = named(str(conf.get("receptor_pdb") or "receptor_round{number}.pdb"))
                shutil.copyfile(receptor_pdb, target)
                written.append(target)
        except (FileNotFoundError, OSError, RuntimeError) as exc:
            print(f"  WARNING: could not extract poses/receptor for round {rnd}: {exc}")

    if csv_name:
        metrics: list[str] = []
        for spec in specs:
            for metric in spec.get("metrics", {spec["metric"]: "score"}):
                if metric not in metrics:
                    metrics.append(metric)
        target = named(csv_name)
        batch_ids = [cid for cid, _ in _read_batch(rdir / "batch.smi")] \
            if (rdir / "batch.smi").is_file() else sorted(labels_rows)
        with open(target, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["ligand_id", "smiles"] + metrics)
            for cid in batch_ids:
                row = labels_rows.get(cid)
                if not row:
                    continue
                writer.writerow([cid, smiles_by_id.get(cid, "")]
                                + [row.get(m, "") for m in metrics])
        written.append(target)

    if written:
        print("  round outputs: " + ", ".join(p.name for p in written))
    return written


def apply_strain_filter(rdir: Path, specs: list[dict], conf: dict, rnd: int,
                        labels_rows: dict, *, dry_run: bool) -> int:
    """Drop the scores of poses that are too strained to be real.

    A compound can rank well purely by adopting a conformer it would never
    occupy; those are a known class of docking false positive, and the
    published filter (Gu et al. 2021, in Torsion Energy Units) removes them.
    The compound's ROW stays — it is still "docked", so acquisition will not
    offer it again — but its measurements go, exactly like a positive docking
    score. Returns how many compounds were cleared.

    Needs MayaChemTools; if it is missing this WARNS and changes nothing,
    because losing a round to a missing side tool is worse than keeping a few
    strained poses.
    """
    if dry_run or str(conf.get("strain_filter", "off")).lower() != "round":
        return 0
    from chemflow.selection import strain as strain_mod

    docking = next((s for s in specs if not s.get("from_poses_of")), None)
    if docking is None:
        return 0
    try:
        poses, _ = _resolve_poses(rdir, docking, dry_run=False)
        result = strain_mod.compute_strain(
            poses, backend=str(conf.get("strain_backend", "mmff")),
            mayachemtools=conf.get("mayachemtools") or None,
            total_cutoff=float(conf.get("strain_total", strain_mod.DEFAULT_TOTAL)),
            max_cutoff=float(conf.get("strain_max_torsion",
                                      strain_mod.DEFAULT_MAX_SINGLE)),
            mode=str(conf.get("strain_mode", "TotalOrMaxSingleEnergy")),
            workdir=rdir / "strain",
            max_local=conf.get("strain_max_local", strain_mod.DEFAULT_MAX_LOCAL),
            max_global=conf.get("strain_max_global", strain_mod.DEFAULT_MAX_GLOBAL),
            n_confs=int(conf.get("strain_confs", 0) or 0),
            dielectric=str(conf.get("strain_dielectric", "distance")),
            epsilon=float(conf.get("strain_epsilon", 4.0)),
            rule=str(conf.get("strain_rule", "either")),
            jobs=int(conf.get("strain_jobs", 1) or 1))
    except (strain_mod.StrainUnavailable, FileNotFoundError, OSError) as exc:
        print(f"  WARNING: torsion strain not applied this round — {exc}")
        return 0

    print("  " + strain_mod.summarize(
        result, total_cutoff=float(conf.get("strain_total", strain_mod.DEFAULT_TOTAL)),
        max_cutoff=float(conf.get("strain_max_torsion", strain_mod.DEFAULT_MAX_SINGLE)),
        max_local=conf.get("strain_max_local", strain_mod.DEFAULT_MAX_LOCAL),
        max_global=conf.get("strain_max_global", strain_mod.DEFAULT_MAX_GLOBAL)))
    strain_mod.write_report(result, rdir / f"strain_round{rnd}.csv")

    cleared = 0
    for cid, row in result.items():
        target = labels_rows.get(cid)
        if target is None:
            continue
        # keep the strain numbers themselves — they are useful later even when
        # the compound passed
        for key in (strain_mod.TOTAL_COL, strain_mod.MAX_COL,
                    strain_mod.LOCAL_COL, strain_mod.GLOBAL_COL):
            if row.get(key) is not None:
                target[key] = row[key]
        if row.get("pass") is False and any(k for k in target
                                            if not k.startswith("strain_")):
            for key in [k for k in target if not k.startswith("strain_")]:
                del target[key]
            cleared += 1
    if cleared:
        print(f"  {cleared} strained compound(s) cleared from the training labels "
              "(they stay marked as docked)")
    return cleared


def _read_gate_scores(path: Path) -> dict[str, float]:
    """``{id: confidence}`` from the gate command's CSV (rows without a pose are skipped)."""
    out: dict[str, float] = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = row.get("id") or row.get("ID") or row.get("name")
            v = row.get("confidence") or row.get("score")
            if cid and v not in (None, ""):
                try:
                    out[str(cid)] = float(v)
                except ValueError:
                    pass
    return out

def apply_gate(records, conf_by_id: dict[str, float], *, threshold, pass_fraction: float,
               audit_fraction: float, rng: random.Random):
    """Split a batch by DiffDock confidence (higher = better pose).

    Returns ``(passed, audited, report)``. ``passed``/``audited`` are (id, smiles) record lists
    that go to the oracle; ``report`` has one ``(id, smiles, confidence, gate, audit)`` row per
    compound. Compounds without a DiffDock pose are rejected (confidence blank).
    """
    scored = [(cid, smi, conf_by_id[cid]) for cid, smi in records if cid in conf_by_id]
    unscored = [(cid, smi, None) for cid, smi in records if cid not in conf_by_id]
    if threshold is not None:
        keep = {cid for cid, _, c in scored if c >= float(threshold)}
    else:
        n_keep = int(round(max(0.0, min(1.0, float(pass_fraction))) * len(records)))
        ranked = sorted(scored, key=lambda t: t[2], reverse=True)
        keep = {cid for cid, _, _ in ranked[:n_keep]}
    rejected = [(cid, smi, c) for cid, smi, c in scored + unscored if cid not in keep]
    n_audit = int(round(max(0.0, min(1.0, float(audit_fraction))) * len(rejected)))
    audit_ids = {cid for cid, _, _ in rng.sample(rejected, n_audit)} if n_audit else set()
    passed, audited, report = [], [], []
    for cid, smi, c in scored + unscored:
        if cid in keep:
            passed.append((cid, smi)); report.append((cid, smi, c, 1, 0))
        elif cid in audit_ids:
            audited.append((cid, smi)); report.append((cid, smi, c, 0, 1))
        else:
            report.append((cid, smi, c, 0, 0))
    return passed, audited, report

def _gate_quality(labels_rows, report, primary_metric: str, lower_is_better: bool) -> None:
    """Print how well the gate agrees with the oracle (needs oracle scores for passed + audited)."""
    both = [(r[2], labels_rows.get(r[0], {}).get(primary_metric)) for r in report
            if r[2] is not None and primary_metric in labels_rows.get(r[0], {})]
    audited = [labels_rows[r[0]][primary_metric] for r in report
               if r[4] and primary_metric in labels_rows.get(r[0], {})]
    passed = [labels_rows[r[0]][primary_metric] for r in report
              if r[3] and primary_metric in labels_rows.get(r[0], {})]
    if len(both) >= 5:
        rho = _spearman([c for c, _ in both], [v for _, v in both])
        # confidence is higher=better; the oracle score is better when LOWER (docking) -> expect rho < 0
        good = (-rho if lower_is_better else rho) if rho is not None else None
        if good is not None:
            print(f"  gate check: Spearman(confidence, {primary_metric}) = {rho:+.2f} over {len(both)} "
                  f"compounds ({'agrees' if good > 0 else 'DISAGREES'} with the oracle; "
                  f"|rho| near 0 = the gate is not informative)")
    if passed and audited:
        mp, ma = sum(passed) / len(passed), sum(audited) / len(audited)
        print(f"  gate audit: mean {primary_metric} passed={mp:.2f} (n={len(passed)}) vs "
              f"rejected-audit={ma:.2f} (n={len(audited)}) — if these are close, the gate is not "
              f"separating good from bad")

def _load_gate_seen(outdir: Path) -> set[str]:
    """Ids already evaluated by the gate in earlier rounds (never re-acquire them)."""
    seen: set[str] = set()
    for rep in sorted(outdir.glob("round_*/gate_report.csv")):
        with open(rep, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("id"):
                    seen.add(row["id"])
    return seen
