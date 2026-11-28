"""Active-learning screening loop (orchestrator).

Deep-Docking-style loop for ultra-large libraries: a cheap surrogate (Chemprop)
scores the whole sharded library each round; Glide (the oracle) only docks the
batch that acquisition selects. The oracle / train / predict steps are **pluggable
command templates** in the config, so the Glide wrapper and the ChemFlow
train/predict CLI slot in without hard-coding either.

Optional **DiffDock pose gate** between "select the batch" and "run the oracle(s)":
the (cheap) DiffDock-L docking scores every selected compound; only the compounds with a
high pose confidence (plus a small random *audit* sample of the rest) go to the expensive
oracle(s). The DiffDock confidence is also recorded for ALL compounds as an extra column
(`diffdock_confidence`) in labels.csv — a multitask training target whose oracle columns are
simply empty for compounds that were gated out.

This module is the ORCHESTRATOR and nothing else: every step it calls lives in
``chemflow.active_learning.workflows`` (seed, oracles, ml_train, ml_predict,
fetch_batch, acquisition, utils), so the order of the round is readable in one
place. Only stdlib + PyYAML are imported here; the heavy work happens in the
subprocess commands you configure. Use ``--dry-run`` to print the plan without
executing.
"""

from __future__ import annotations

import csv
import os
import random
import time
from pathlib import Path

from chemflow.active_learning.workflows.acquisition import select_batch, top_hits
from chemflow.active_learning.workflows.fetch_batch import (
    _apply_predict_filter,
    _parse_filter,
    _read_batch,
)
from chemflow.active_learning.workflows.ml_predict import _read_preds
from chemflow.active_learning.workflows.ml_train import (
    _render_train_config,
    _warm_start_checkpoint,
)
from chemflow.active_learning.workflows.oracles import (
    GATE_METRIC,
    _gate_quality,
    _load_gate_seen,
    _parse_oracles,
    _read_gate_scores,
    _run_oracle_chain,
    apply_gate,
    apply_strain_filter,
    extract_round_outputs,
)
from chemflow.active_learning.workflows.seed import (
    _read_include,
    check_library_format,
    ensure_smiles_library,
    select_seed,
)
from chemflow.active_learning.workflows.utils import (
    _cleanup_round,
    _fetch_smiles,
    _read_labels_multi,
    _read_prescored,
    _resume_summary,
    _run,
    _shard_paths,
    _write_batch,
    _write_labels_multi,
    _write_manifest,
    canonical_metric as _canon,
    derive_metrics,
    drop_positive_scores,
    file_header,
    stage_policy,
    stage_wrap,
    load_config,
    passes_rule as _passes,
    sample_labels_file,
    score_columns,
)


def run_loop(config_path, *, dry_run: bool = False) -> int:
    conf = load_config(config_path)
    base = Path(config_path).expanduser().resolve().parent
    # Run from <workdir> (default: the current dir) and write everything into the
    # <workdir>/<job_name>/ output folder.
    workdir = (base / str(conf["workdir"])).resolve()
    job_name = str(conf.get("job_name") or "").strip()
    outdir = (workdir / job_name).resolve() if job_name else workdir
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"Output folder: {outdir}")
    rng = random.Random(int(conf["seed"]))

    shards = _shard_paths(conf["library_shards"], base)
    if not shards and not dry_run:
        raise FileNotFoundError(f"no library shards matched {conf['library_shards']!r}")
    # Fail now, not three hours into round 0 with a labels.csv full of nonsense.
    check_library_format(shards)
    if shards and not dry_run:
        # An SDF library is converted ONCE to a SMILES table in the job folder, and
        # every later step — seed draw, id lookup, the prediction splitter, which
        # has no RDKit — reads that instead.
        converted = ensure_smiles_library(shards, outdir / "library")
        if converted != shards:
            shards = converted
            conf["library_shards"] = str(outdir / "library" / "*.smi")
            print(f"Library: using the converted table {conf['library_shards']}")
    print(f"Library shards: {len(shards)}")

    # Oracle(s): each has its own input + output metric (a training target). The
    # PRIMARY metric drives acquisition; the rest are auxiliary multitask targets.
    oracle_specs = _parse_oracles(conf)
    metrics: list[str] = list(dict.fromkeys(
        m for o in oracle_specs for m in o.get("metrics", {o["metric"]: "score"})))
    primary_metric = str(conf.get("primary_metric") or metrics[0])
    if primary_metric not in metrics:
        primary_metric = metrics[0]
    # Direction is per METRIC, not per oracle: an engine's auxiliary column can run
    # the other way (gnina_affinity in kcal/mol, affinity_probability_binary), and
    # acquiring on one of those with the engine's flag would invert the whole run.
    directions: dict[str, bool] = {}
    for o in oracle_specs:
        per_metric = o.get("lower_by") or {}
        for m in o.get("metrics", {o["metric"]: "score"}):
            directions[m] = per_metric.get(m, o["lower_is_better"])
    primary_lower = directions.get(primary_metric, bool(conf.get("lower_is_better", True)))
    print(f"Oracles: {', '.join(o['name'] + '→' + '+'.join(o.get('metrics', {})) for o in oracle_specs)}")
    # A Glide grid that cannot be opened fails at round 0, hours later, with a
    # Schrodinger error. Say it here, where a dry run will show it.
    if str(conf.get("docking_engine") or "") in ("vsw", "glide"):
        from chemflow.active_learning.glide.grid import grid_problem

        grid_issue = grid_problem(conf.get("receptor") or "")
        if grid_issue:
            print(f"WARNING: the Glide grid cannot be read — {grid_issue}")
    print(f"Training targets ({len(metrics)}): {', '.join(metrics)} "
          f"— {'MULTITASK' if len(metrics) > 1 else 'single-task'}; "
          f"acquisition uses {primary_metric} (lower_is_better={primary_lower})")

    # Compounds you already docked with this oracle (seed_include_docked): keep their
    # scores, skip the docking. They join the training labels, not the oracle batch.
    prescored: dict[str, dict] = {}
    prescored_smiles: dict[str, str] = {}
    _want_prescored = str(conf.get("seed_include_docked", "")).strip().lower() in ("1", "true", "yes")
    _prescored_path = str(conf.get("seed_include_scores") or "").strip()
    _include_path = str(conf.get("seed_include") or conf.get("seed_actives") or "").strip()
    if not _prescored_path and _include_path:
        # One file, both jobs: a CSV that already carries smiles AND score columns is
        # its own scores table. Asking for the same path twice helps nobody.
        found = score_columns(
            (base / _include_path) if not Path(_include_path).is_absolute() else Path(_include_path),
            metrics)
        if found and _want_prescored:
            _prescored_path = _include_path
            print(f"Scores read from {Path(_include_path).name} itself "
                  f"(columns: {', '.join(found)})")
        elif found:
            print(f"NOTE: {Path(_include_path).name} already has {', '.join(found)}. "
                  "Set seed_include_docked: true to reuse those scores instead of docking "
                  "those compounds again.")
    if _want_prescored and not _prescored_path:
        # Say what the file HAS, not just what it is missing: nine times out of
        # ten the columns are there under a different spelling, and a bare list
        # of the names we wanted does not help anyone see that. Print the path
        # we actually resolved, too — the other common cause is simply that it
        # is not there, and a basename hides that completely.
        resolved = (Path(_include_path).expanduser() if Path(_include_path).is_absolute()
                    else (base / _include_path)) if _include_path else None
        seen = file_header(resolved) if resolved else []
        if resolved is None:
            where = "<no seed_include set>"
        elif not resolved.is_file():
            where = f"<no such file: {resolved}>"
        else:
            where = ", ".join(seen) if seen else f"<unreadable or empty: {resolved}>"
        raise ValueError(
            "seed_include_docked is set but there are no scores to read in "
            f"{resolved if resolved else 'seed_include'}.\n"
            f"  looked for : {', '.join(metrics)} (or a generic 'score' column)\n"
            f"  file has   : {where}\n"
            "Rename the score columns to match, point seed_include_scores at the "
            "table that has them, or set seed_include_docked: false to dock these "
            "compounds instead. CNNscore/CNNaffinity and r_i_docking_score are "
            "recognised automatically.")
    if _prescored_path and not dry_run:
        prescored, prescored_smiles = _read_prescored(
            (base / _prescored_path) if not Path(_prescored_path).is_absolute() else _prescored_path,
            metrics)
        print(f"Already docked: {len(prescored)} compounds from {Path(_prescored_path).name} "
              f"— not re-docked; their scores join the labels after round 0")

    gate_on = str(conf.get("gate") or "").strip().lower() == "diffdock"
    if gate_on:
        if not dry_run and not Path(str(conf.get("gate_receptor") or "")).expanduser().is_file():
            raise FileNotFoundError(
                f"gate: diffdock needs gate_receptor (a receptor PDB); got {conf.get('gate_receptor')!r}")
        print(f"DiffDock gate ON: pass top {conf['gate_pass_fraction']:.0%} per batch"
              if conf.get("gate_threshold") is None else
              f"DiffDock gate ON: pass confidence >= {conf['gate_threshold']}",
              f"+ {conf['gate_audit_fraction']:.0%} audit of the rejected")
    elif str(conf.get("gate") or "").strip():
        raise ValueError(f"gate must be '' or 'diffdock'; got {conf.get('gate')!r}")
    # The DiffDock confidence is one more labels column (an auxiliary multitask target).
    label_metrics = metrics + ([GATE_METRIC] if gate_on else [])
    gate_seen: set[str] = _load_gate_seen(outdir) if gate_on else set()

    labels_csv = outdir / "labels.csv"
    labels_rows, smiles_by_id = (_read_labels_multi(labels_csv, label_metrics)
                                 if labels_csv.exists() else ({}, {}))
    scored: dict[str, float] = {cid: r[primary_metric] for cid, r in labels_rows.items()
                                if primary_metric in r}
    if not dry_run:
        _resume_summary(outdir, labels_rows, scored, label_metrics)
    smiles_col = int(conf.get("smiles_column", 0))
    id_col = int(conf.get("id_column", 1))

    # --- Surrogate training policy, resolved once -----------------------------
    # How many models per round, on which targets, and whether each round starts
    # from random weights or from the previous round's model.
    train_render = str(conf.get("train_render", True)).strip().lower() not in (
        "0", "false", "no")
    train_models = max(1, int(conf.get("train_models", 1)))
    train_targets = [str(t) for t in (conf.get("train_targets") or [])] or list(label_metrics)
    unknown = [t for t in train_targets if t not in label_metrics]
    if unknown:
        raise ValueError(f"train_targets {unknown} are not produced by this configuration; "
                         f"available: {label_metrics}")
    warm_start = str(conf.get("train_restart", "scratch")).strip().lower() in (
        "warm", "warm_start", "finetune", "continue")
    if train_render:
        print(f"Surrogate: {train_models} model(s)/round on {len(train_targets)} target(s) "
              f"({', '.join(train_targets)}), "
              + ("warm start from the previous round" if warm_start
                 else "retrained from scratch each round"))
    elif train_models > 1 or conf.get("train_targets") or warm_start:
        print("NOTE: train_render is off, so train_models / train_targets / train_restart "
              "are NOT applied — your train_config is passed through unchanged.")

    # Prediction funnel: narrow the scored library by one predicted metric at a time
    # before acquisition sees it (e.g. best 10% by predicted docking score, then the
    # best 20% of those by predicted CNNscore). Free, because it runs on predictions.
    filter_stages = _parse_filter(conf.get("predict_filter"), label_metrics)
    auto_batch = str(conf.get("batch_size", 0)).strip().lower() in ("", "0", "auto", "all")
    if auto_batch and not filter_stages:
        raise ValueError(
            "batch_size is 'auto' but there is no predict_filter, so the batch would "
            "be the WHOLE library. Give a funnel (e.g. predict_filter: "
            "[{metric: docking_score, keep: \"1%\"}]) or set batch_size to a number.")
    if filter_stages:
        print("Prediction funnel: "
              + " -> ".join(f"top {keep} by {m}" for m, keep in filter_stages)
              + (", and its survivors ARE the batch" if auto_batch
                 else ", then acquisition picks the batch"))

    # ucb and thompson are only different from greedy if the predictions carry an
    # uncertainty; warn once rather than quietly degrading to greedy every round.
    sigma_needed = str(conf.get("strategy", "ucb")).strip().lower() in ("ucb", "thompson")

    cleanup_mode = str(conf.get("cleanup", "none")).strip().lower()
    cleanup_keep = max(1, int(conf.get("cleanup_keep_rounds", 1)))
    if cleanup_mode not in ("none", "", "preds", "work", "all"):
        raise ValueError(f"cleanup must be none | preds | work | all (got {cleanup_mode!r})")
    if cleanup_mode not in ("none", ""):
        what = {"preds": "library-wide preds.csv older than the last "
                         f"{cleanup_keep} round(s)",
                "work": "this round's oracle/gate work dirs (POSES)",
                "all": "old preds.csv AND the oracle/gate work dirs (POSES)"}[cleanup_mode]
        print(f"Cleanup after each round: {what}. Scores, batches, labels.csv and model "
              "checkpoints are always kept.")

    n_rounds = int(conf["rounds"])
    _al_start = time.time()
    for rnd in range(n_rounds):
        rdir = outdir / f"round_{rnd:02d}"
        rdir.mkdir(exist_ok=True)
        _done = rnd
        _el = time.time() - _al_start
        _eta = (_el / _done * (n_rounds - _done)) if _done else 0.0
        print(f"\n=== Round {rnd + 1}/{n_rounds} "
              f"({100.0 * _done / n_rounds:.0f}% complete"
              + (f", ETA {_eta / 60:.0f} min" if _done else "")
              + ") ===")

        # 1. Select this round's batch as (id, smiles) records. RESUME: if this round's batch.smi
        #    already exists, reuse it — re-selecting would pick a different batch (the already-docked
        #    compounds are excluded now) and no longer match the saved oracle/gate scores.
        batch_smi = rdir / "batch.smi"   # 'SMILES<TAB>id' — oracle does ligand prep + dock
        resumed = (not dry_run) and batch_smi.exists() and batch_smi.stat().st_size > 0
        if resumed:
            records = _read_batch(batch_smi)
            print(f"Round {rnd} batch exists — reusing batch.smi ({len(records)} compounds)")
        elif rnd == 0 and not scored:
            include_file = str(conf.get("seed_include")
                               or conf.get("seed_actives") or "").strip()
            from_include = str(conf.get("seed_from_include", "")).strip().lower() in (
                "1", "true", "yes")
            if from_include and not include_file:
                raise ValueError("seed_from_include is set but seed_include is empty — "
                                 "give the file the round-0 compounds come from")
            include_path = (base / include_file) if (
                include_file and not Path(include_file).is_absolute()) else Path(include_file or ".")
            if dry_run:
                n_seed = int(conf["seed_size"])
                records = [(f"seed_{i}", "CCO") for i in range(n_seed)]
            elif from_include:
                # Round 0 IS your set: no sampling, no library scan. Everything in the
                # file is the batch, and whatever already has scores drops out below.
                records = _read_include(include_path, smiles_col, id_col)
                if not records:
                    raise ValueError(f"seed_from_include: no compounds read from {include_path}")
                print(f"Seed batch: {len(records)} compounds from {include_path.name} "
                      "(library sampling skipped)")
            else:
                records = select_seed(
                    shards, int(conf["seed_size"]),
                    method=str(conf.get("seed_method", "diverse")),
                    pool=int(conf.get("seed_pool", 0)),
                    smiles_col=smiles_col, id_col=id_col,
                    include_file=(str(include_path) if include_file else None),
                    seed=int(conf["seed"]),
                    # already scored: keep them out of the draw AND out of its budget
                    exclude=set(prescored),
                )
            if prescored:
                before = len(records)
                records = [(cid, smi) for cid, smi in records if cid not in prescored]
                if before != len(records):
                    print(f"  {before - len(records)} already-docked compound(s) removed from the "
                          "seed batch (their scores are reused instead)")
            if not from_include:
                print(f"Seed batch: {len(records)} compounds to dock "
                      f"(method={conf.get('seed_method', 'diverse')})")
        else:
            preds_csv = outdir / f"round_{rnd-1:02d}" / "preds.csv"
            cands, pred_smiles, pred_extra = (_read_preds(preds_csv) if preds_csv.exists()
                                              else ([], {}, {}))
            # Drop what is already docked BEFORE the funnel: keeping "the best 10%"
            # of a pool that is mostly spent would quietly shrink the batch.
            already = set(scored) | gate_seen
            if already and cands:
                cands = [c for c in cands if c.cid not in already]
            if filter_stages and cands:
                cands = _apply_predict_filter(cands, pred_extra, filter_stages,
                                              directions, primary_metric)
                if not auto_batch and len(cands) < int(conf["batch_size"]):
                    print(f"  NOTE: the funnel left {len(cands):,} candidates for a batch "
                          f"of {int(conf['batch_size']):,} — widen a stage's keep.")
            # Diversity cap: at most N picks per cluster, so one over-represented
            # chemotype cannot eat the batch. Needs a 'cluster' column in preds.csv.
            cap = int(conf.get("max_per_cluster", 0) or 0) or None
            clustered = sum(1 for c in cands if c.cluster is not None)
            if cap and not clustered and cands:
                print(f"  NOTE: max_per_cluster={cap} but preds.csv has no 'cluster' column — "
                      "the cap does nothing. Have the predict step emit one.")
                cap = None
            elif cap:
                print(f"  diversity cap: <= {cap} per cluster "
                      f"({clustered:,}/{len(cands):,} candidates carry a cluster)")
            # auto: every compound the funnel left is docked, so the ratios set the
            # size and the rule below only decides the ORDER (and the cluster cap).
            k = len(cands) if auto_batch else int(conf["batch_size"])
            batch_ids = select_batch(
                cands, k=k, strategy=conf["strategy"],
                kappa=float(conf["kappa"]), lower_is_better=primary_lower,
                exclude=set(scored) | gate_seen, max_per_cluster=cap,
                seed=int(conf["seed"]) + rnd,
            )
            if sigma_needed and cands and not any(c.sigma for c in cands):
                print(f"  WARNING: strategy '{conf['strategy']}' needs an uncertainty, but no "
                      "sigma/std/uncertainty column was found in preds.csv — every candidate "
                      "got sigma=0, which makes this a greedy pick.")
            if cap and len(batch_ids) < k:
                print(f"  the cap filled the batch early: {len(batch_ids)} of "
                      f"{k} requested — there are not enough clusters "
                      f"to take {cap} from each. Raise max_per_cluster, or have the predict "
                      "step emit finer clusters.")
            # Build dock-ready records: prefer SMILES carried in preds.csv, else
            # scan the library once for the selected ids.
            missing = [cid for cid in batch_ids if cid not in pred_smiles]
            if missing and not dry_run:
                print(f"  fetching SMILES for {len(missing)} ids from the library …")
                pred_smiles.update(_fetch_smiles(shards, set(missing), smiles_col, id_col))
            records = [(cid, pred_smiles.get(cid, "CCO" if dry_run else "")) for cid in batch_ids]
            records = [(cid, smi) for cid, smi in records if smi]
            print(f"Acquired batch: {len(records)} compounds ({conf['strategy']})")

        # Every labelled compound needs its SMILES in labels.csv for training.
        smiles_by_id.update({cid: smi for cid, smi in records if smi})
        if not dry_run and not resumed and records:
            _write_batch(batch_smi, records)

        # Nothing left to dock: every compound in this batch already carries scores
        # (seed_include_docked), or acquisition had nothing new to offer. Skip the
        # oracle AND the gate — not an error, just a round that only trains.
        skip_oracles = not records
        if skip_oracles:
            print("  nothing to dock this round"
                  + (" — every seed compound already has scores" if rnd == 0 and prescored
                     else "") + "; going straight to training")
        round_oracles = [] if skip_oracles else oracle_specs

        # 1b. Optional DiffDock pose gate: dock the whole batch with DiffDock-L (cheap), keep the
        #     high-confidence compounds (+ a random audit sample of the rest) for the oracle(s).
        oracle_batch = batch_smi
        if gate_on and not skip_oracles and (rnd > 0 or bool(conf.get("gate_seed", True))):
            gate_csv = rdir / "gate_scores.csv"
            if not dry_run and gate_csv.exists() and gate_csv.stat().st_size > 0:
                print(f"  round {rnd} gate already scored — reusing {gate_csv.name}")
            else:
                _run(str(conf["gate_command"]).format(
                    batch=batch_smi, receptor=str(Path(str(conf["gate_receptor"])).expanduser()),
                    out=gate_csv, workdir=rdir / "gate", samples=int(conf["gate_samples"]),
                    steps=int(conf["gate_steps"])),
                    dry_run=dry_run, modules=conf.get("gate_modules") or [])
            if not dry_run:
                conf_by_id = _read_gate_scores(gate_csv)
                passed, audited, report = apply_gate(
                    records, conf_by_id,
                    threshold=conf.get("gate_threshold"),
                    pass_fraction=float(conf["gate_pass_fraction"]),
                    audit_fraction=float(conf["gate_audit_fraction"]),
                    rng=random.Random(int(conf["seed"]) + 1000 + rnd))
                with open(rdir / "gate_report.csv", "w", newline="", encoding="utf-8") as fh:
                    w = csv.writer(fh)
                    w.writerow(["id", "smiles", "confidence", "gate_pass", "audit"])
                    w.writerows(report)
                for cid, c in conf_by_id.items():
                    labels_rows.setdefault(cid, {})[GATE_METRIC] = c
                gate_seen.update(r[0] for r in report)
                oracle_records = passed + audited
                oracle_batch = rdir / "batch_oracle.smi"
                _write_batch(oracle_batch, oracle_records)
                print(f"Gate: {len(conf_by_id)}/{len(records)} compounds got a DiffDock pose; "
                      f"{len(passed)} passed + {len(audited)} audit -> oracle "
                      f"({len(oracle_records)}/{len(records)} = "
                      f"{len(oracle_records) / max(1, len(records)):.0%} of the batch)")
            else:
                print("  [dry-run] gate would split the batch -> batch_oracle.smi (passed + audit)")
                report = []
        else:
            report = []

        # 2. Oracle(s): dock the batch, then (optionally) rescore its poses. Shared
        #    with the final selection stage, which runs the same chain on the top-N.
        _run_oracle_chain(rdir, round_oracles, oracle_specs, oracle_batch, records,
                          labels_rows, dry_run=dry_run, label=f"round {rnd}")
        if rnd == 0 and prescored and not dry_run:
            added = 0
            for cid, row in prescored.items():
                target = labels_rows.setdefault(cid, {})
                for m, v in row.items():
                    if m not in target:                 # never overwrite a fresh oracle score
                        target[m] = v
                        added += 1
            smiles_by_id.update(prescored_smiles)
            missing_smi = [cid for cid in prescored if cid not in smiles_by_id]
            if missing_smi:
                print(f"  fetching SMILES for {len(missing_smi)} already-docked compound(s) …")
                smiles_by_id.update(_fetch_smiles(shards, set(missing_smi), smiles_col, id_col))
            print(f"  appended {len(prescored)} already-docked compound(s) "
                  f"({added} score values) to the training labels")
        if not dry_run:
            # Strained poses first: a score earned by an impossible conformer
            # should never reach the labels, derived metrics or the funnel.
            apply_strain_filter(rdir, oracle_specs, conf, rnd, labels_rows,
                                dry_run=dry_run)
            # cnn_vs = CNNscore x CNNaffinity, computed from whatever the round
            # produced (oracle rows and your own pre-scored table alike).
            made = derive_metrics(labels_rows)
            if made:
                print(f"  derived {made} cnn_vs value(s) (CNNscore x CNNaffinity)")
            if not conf.get("keep_positive_score", True):
                # Only the metrics where LOWER is better are energies that can be
                # positive-and-meaningless; a CNN score of 0.9 is not a failure.
                directions: dict[str, bool] = {}
                for spec in oracle_specs:
                    directions.update(spec.get("lower_by") or {})
                lower = [m for m in label_metrics if directions.get(m, False)]
                gone = drop_positive_scores(labels_rows, lower)
                if gone:
                    print(f"  dropped {gone} score(s) >= 0 (keep_positive_score: false)"
                          " — those compounds stay marked as docked")
            _write_labels_multi(labels_csv, labels_rows, label_metrics, smiles_by_id)
            no_smi = sum(1 for cid in labels_rows if cid not in smiles_by_id)
            if no_smi:
                print(f"  WARNING: {no_smi} labelled compound(s) have no SMILES in labels.csv "
                      "— the surrogate cannot train on those rows")
            scored = {cid: r[primary_metric] for cid, r in labels_rows.items()
                      if primary_metric in r}
            if report:
                _gate_quality(labels_rows, report, primary_metric, primary_lower)
            # Per-target coverage. A target at 0% means that oracle never ran or never
            # reported — Chemprop would happily train a task with nothing in it.
            total = max(1, len(labels_rows))
            for m in label_metrics:
                n_lab = sum(1 for r in labels_rows.values() if m in r)
                note = ""
                if n_lab == 0:
                    note = ("  <-- NOTHING to train this task on; drop it from the TOML's "
                            "target_column, or supply the column")
                elif n_lab < 0.5 * total:
                    note = "  <-- sparse"
                print(f"  labels {m:28s} {n_lab:>8,} / {len(labels_rows):,} "
                      f"({n_lab / total:.0%}){note}")
        print(f"Total scored (primary metric {primary_metric}): {len(scored)}")
        if not dry_run:
            # Nothing docked this round (every seed compound was pre-scored) means
            # there are no poses to pull out — only the score table is real.
            extract_round_outputs(rdir, oracle_specs, conf, rnd, labels_rows,
                                  smiles_by_id, dry_run=dry_run,
                                  poses=bool(round_oracles))

        # 3. Train surrogate on all labels; 4. predict over the whole library.
        #    Resumable: skip if this round's predictions already exist.
        model_dir = rdir / "model"
        preds_csv = rdir / "preds.csv"
        preds_done = (preds_csv.exists() and preds_csv.stat().st_size > 0) or (
            rdir / "preds.cleaned").exists()
        if not dry_run and preds_done:
            print(f"  round {rnd} predictions exist — skipping train+predict"
                  + (" (preds.csv was cleaned up)" if not preds_csv.exists() else ""))
        else:
            train_cfg = conf.get("train_config", "")
            if train_render:
                template = None
                if train_cfg:
                    tpath = Path(train_cfg)
                    template = tpath if tpath.is_absolute() else (base / tpath)
                    if not template.is_file():
                        raise FileNotFoundError(f"train_config not found: {template}")
                transfer = (_warm_start_checkpoint(outdir, rnd)
                            if warm_start and not dry_run else None)
                targets = [m for m in train_targets
                           if any(m in r for r in labels_rows.values())] or train_targets
                # The surrogate need not see every row: sample_size_per_round caps
                # how much of labels.csv this round trains on.
                train_table = labels_csv
                if not dry_run:
                    train_table = sample_labels_file(
                        labels_csv, model_dir / "train_set.csv",
                        size=int(conf.get("train_sample_size", 0) or 0),
                        method=str(conf.get("train_sample_method", "random")),
                        max_per_cluster=int(
                            conf.get("train_sample_max_per_cluster", 0) or 0),
                        seed=int(conf["seed"]) + rnd)
                train_cfg = str(_render_train_config(
                    template, model_dir / "conf_chemprop.toml",
                    labels=train_table, targets=targets, workdir=model_dir,
                    seed=int(conf["seed"]) + rnd, models=train_models,
                    transfer=transfer, keep_head=bool(conf.get("train_keep_head", True)),
                    overrides=conf.get("train_overrides") or {}))
                print(f"  training {train_models} model(s) on {len(targets)} target(s): "
                      f"{', '.join(targets)}"
                      + (f"; warm start from {transfer.parent.parent.parent.name}"
                         if transfer else "; from scratch"))
                # Training here, on a node with no GPU, is a CPU run — correct but
                # slow, and easy to start by accident on a CPU-only driver.
                if not stage_policy(conf).get("train") and os.environ.get("SLURM_JOB_ID") \
                        and str(os.environ.get("SLURM_GPUS_ON_NODE", "0")) in ("", "0"):
                    print("  NOTE: this allocation has no GPU, so Chemprop will train on "
                          "CPU. Add `stage_jobs: submit` to send training (and the "
                          "rescore) to their own GPU jobs instead.")
            _run(stage_wrap(conf["train_command"], "train", conf).format(
                labels=labels_csv, model=model_dir, config=train_cfg),
                dry_run=dry_run)
            # {metric} reduces a multitask prediction file to the one column
            # acquisition ranks by, {direction} says which end of it is good, and
            # {workdir} is this round's folder for scratch.
            _run(stage_wrap(conf["predict_command"], "predict", conf).format(
                model=model_dir, library=conf["library_shards"], out=preds_csv,
                metric=primary_metric, direction="asc" if primary_lower else "desc",
                round=rnd, workdir=rdir), dry_run=dry_run)
        if not dry_run:
            _write_manifest(outdir, rnd, labels_csv, rdir, len(scored), label_metrics)
            _cleanup_round(outdir, rnd, cleanup_mode, cleanup_keep)

    # --- FINAL SELECTION ------------------------------------------------------
    # The loop exists to train a surrogate worth trusting; this is where you spend
    # that trust. Score the whole library with the final model, take the best
    # `final_top_n` compounds it has never docked, and dock + rescore THOSE. The run
    # ends with real docking scores on a million-compound shortlist, not predictions.
    final_on = str(conf.get("final_select", "")).strip().lower() in ("1", "true", "yes")
    if final_on:
        fdir = outdir / "final"
        fdir.mkdir(exist_ok=True)
        want = int(conf.get("final_top_n", 1_000_000))
        last_preds = outdir / f"round_{n_rounds - 1:02d}" / "preds.csv"
        fpreds = fdir / "preds.csv"
        force = str(conf.get("final_predict", "")).strip().lower() in ("1", "true", "yes")
        print(f"\n=== Final selection: top {want:,} by {primary_metric} ===")
        if not dry_run and (force or not last_preds.is_file()):
            # Either asked for, or the last round's predictions are gone (capped by
            # the predict step, or removed by cleanup).
            if not fpreds.is_file() or fpreds.stat().st_size == 0:
                print("  scoring the library with the final model")
                _run(stage_wrap(conf["predict_command"], "predict", conf).format(
                    model=outdir / f"round_{n_rounds - 1:02d}" / "model",
                    library=conf["library_shards"], out=fpreds,
                    metric=primary_metric,
                    direction="asc" if primary_lower else "desc",
                    round=n_rounds, workdir=fdir), dry_run=dry_run)
            source = fpreds
        else:
            source = last_preds
            print(f"  using {source.parent.name}/{source.name}")

        final_batch = fdir / "batch.smi"
        if not dry_run:
            if final_batch.is_file() and final_batch.stat().st_size:
                records = _read_batch(final_batch)
                print(f"  reusing {final_batch.name} ({len(records):,} compounds)")
            else:
                cands, pred_smiles, pred_extra = (_read_preds(source) if source.is_file()
                                                  else ([], {}, {}))
                if not cands:
                    raise FileNotFoundError(
                        f"final selection needs predictions; {source} is missing or empty "
                        "(set final_predict: true to score the library here)")
                cands = [c for c in cands if c.cid not in scored]
                final_stages = (_parse_filter(conf.get("final_filter"), label_metrics)
                                or filter_stages)
                if final_stages:
                    cands = _apply_predict_filter(cands, pred_extra, final_stages,
                                                  directions, primary_metric)
                    if len(cands) < want:
                        print(f"  NOTE: the funnel left {len(cands):,} candidates for a "
                              f"shortlist of {want:,} — widen a stage's keep.")
                picked = select_batch(cands, k=want, strategy="greedy",
                                      lower_is_better=primary_lower,
                                      exclude=set(scored), seed=int(conf["seed"]))
                missing = [cid for cid in picked if cid not in pred_smiles]
                if missing:
                    print(f"  fetching SMILES for {len(missing):,} ids from the library …")
                    pred_smiles.update(_fetch_smiles(shards, set(missing), smiles_col, id_col))
                records = [(cid, pred_smiles[cid]) for cid in picked if pred_smiles.get(cid)]
                _write_batch(final_batch, records)
                print(f"  selected {len(records):,} of {len(cands):,} predicted "
                      f"({len(scored):,} already docked were excluded)")
            smiles_by_id.update({cid: smi for cid, smi in records if smi})

            if str(conf.get("final_dock", "true")).strip().lower() in ("1", "true", "yes"):
                _run_oracle_chain(fdir, oracle_specs, oracle_specs, final_batch, records,
                                  labels_rows, dry_run=dry_run, label="final")
                _write_labels_multi(labels_csv, labels_rows, label_metrics, smiles_by_id)
                scored = {cid: r[primary_metric] for cid, r in labels_rows.items()
                          if primary_metric in r}
                print(f"  final batch docked; {len(scored):,} compounds now have "
                      f"{primary_metric}")
            else:
                print("  final_dock is off — the shortlist is in "
                      f"{final_batch} (not docked)")
        else:
            print(f"  [dry-run] would select {want:,} compounds -> {final_batch} and dock them")

    # Top hits, by the oracle's own numbers (never by a prediction).
    #
    # Two different jobs, deliberately separate: `final_require` is a GATE on a
    # measured metric — a pose GNINA is unsure about is not a hit however good
    # its affinity looks — and `final_rank_by` is the ORDER of whatever survives
    # it. Ranking cannot substitute for the gate: a confident-looking product
    # can come from a pose score of 0.1 and a large affinity.
    # The shortlist is the set you might buy, so this is the last chance to
    # throw out poses that only score well because the ligand is twisted.
    if not dry_run and str(conf.get("strain_filter", "off")).lower() == "final":
        apply_strain_filter(outdir / "final", oracle_specs, dict(conf, strain_filter="round"),
                            rounds, labels_rows, dry_run=False)

    rank_metric = _canon(str(conf.get("final_rank_by") or "") or primary_metric)
    if rank_metric not in directions:
        # Ranking by a metric no oracle produces would silently use the default
        # direction and order the list backwards half the time.
        print(f"  WARNING: final_rank_by={rank_metric} is not a metric this run "
              f"produces ({', '.join(directions)}) — ranking by {primary_metric}")
        rank_metric = primary_metric
    gate = {_canon(m): v for m, v in (conf.get("final_require") or {}).items()}
    eligible = labels_rows
    for metric, rule in gate.items():
        before = len(eligible)
        eligible = {cid: row for cid, row in eligible.items()
                    if _passes(row.get(metric), rule)}
        print(f"  gate: {metric} {rule} — {len(eligible):,} of {before:,} kept"
              + ("" if eligible else "  <-- nothing passed; check the threshold"))
    ranked = {cid: row[rank_metric] for cid, row in eligible.items()
              if rank_metric in row}
    if rank_metric != primary_metric:
        print(f"  ranking {len(ranked):,} compound(s) by {rank_metric} "
              f"({'lower' if directions.get(rank_metric, True) else 'higher'} = better)")
    want_hits = int(conf.get("top_n", 0) or 0) or len(ranked)
    hits = top_hits(ranked, n=want_hits,
                    lower_is_better=directions.get(rank_metric, primary_lower))
    hits_csv = outdir / "top_hits.csv"
    if not dry_run:
        with open(hits_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "smiles", rank_metric] + [m for m in label_metrics
                                                        if m != rank_metric])
            for cid, value in hits:
                row = labels_rows.get(cid, {})
                w.writerow([cid, smiles_by_id.get(cid, ""), value]
                           + [row.get(m, "") for m in label_metrics
                              if m != rank_metric])
    print(f"\nDone. {len(scored)} compounds docked"
          + (f"; all of them ranked -> {hits_csv}" if len(hits) == len(scored)
             else f"; top {len(hits)} -> {hits_csv}"))
    return 0
