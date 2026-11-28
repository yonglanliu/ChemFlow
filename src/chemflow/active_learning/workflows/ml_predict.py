"""Scoring the whole library, and reading back what the predict step wrote.

The command itself is the user's — a sharded SLURM array, usually; see
``assets/predict_shards.sh``. What matters here is the contract for the CSV it
produces:

    id,pred            the minimum: a prediction per compound
    sigma              the uncertainty UCB and Thompson spend on exploration
                       (also accepted as std / uncertainty)
    smiles             saves the loop a library rescan when it builds the batch
    cluster            drives the per-batch diversity cap
    <target>           one column per EXTRA target a multitask model predicts;
                       these are what the fetch funnel ranks on

Anything else in the file is ignored, and a missing optional column costs only the
feature that needed it — the loop says so rather than failing.
"""

from __future__ import annotations

import csv
from pathlib import Path

from chemflow.active_learning.workflows.acquisition import Candidate

# Column names the reader interprets itself; every OTHER numeric column is taken
# to be a predicted target and carried through for the funnel.
_KNOWN_COLUMNS = {"id", "name", "pred", "prediction", "score", "sigma", "std",
                  "uncertainty", "smiles", "cluster", "cluster_id", "group"}


def _read_preds(path: Path):
    """``(candidates, {id: smiles}, {id: {metric: value}})`` from a preds.csv.

    ``pred`` is the column acquisition ranks by; any OTHER numeric column that is
    not one of the known housekeeping names is kept as an extra predicted metric,
    which is what lets a multitask surrogate drive a funnel (keep the best 10% by
    predicted docking score, then the best 20% of those by predicted CNN score).
    """
    cands: list[Candidate] = []
    smiles: dict[str, str] = {}
    extra: dict[str, dict[str, float]] = {}
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cid = row.get("id") or row.get("ID") or row.get("name")
            if cid is None:
                continue
            pred = float(row.get("pred") or row.get("prediction") or row.get("score"))
            sigma = float(row.get("sigma") or row.get("std")
                          or row.get("uncertainty") or 0.0)
            raw_cluster = (row.get("cluster") or row.get("cluster_id")
                           or row.get("group") or "")
            try:
                cluster = int(float(raw_cluster)) if str(raw_cluster).strip() else None
            except ValueError:
                cluster = None
            cid = str(cid)
            cands.append(Candidate(cid=cid, pred=pred, sigma=sigma, cluster=cluster))
            smi = row.get("smiles") or row.get("SMILES")
            if smi:
                smiles[cid] = smi
            others = {}
            for key, value in row.items():
                if key is None or key.lower() in _KNOWN_COLUMNS or value in (None, ""):
                    continue
                try:
                    others[key] = float(value)
                except ValueError:
                    continue
            if others:
                extra[cid] = others
    return cands, smiles, extra


def run_predict(command: str, *, model, library, out, metric: str, lower: bool,
                rnd: int, workdir, runner, dry_run: bool) -> None:
    """Fill in this round's predict command and run it.

    ``{direction}`` spares the command from knowing which end of the metric is
    good, and ``{round}`` is what lets a sharded runner read a different slice of
    the library each round — a fresh random seed, or the next disjoint part.
    """
    runner(command.format(model=model, library=library, out=out, metric=metric,
                          direction="asc" if lower else "desc", round=rnd,
                          workdir=workdir), dry_run=dry_run)
