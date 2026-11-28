"""Turning a round's predictions into the batch the oracle will dock.

Three things happen between "the surrogate scored the library" and "these are the
compounds to dock", and they are deliberately separate:

  1. EXCLUDE what is already docked. This comes first: keeping "the best 10%" of a
     pool that is mostly spent would quietly shrink the batch.
  2. FUNNEL the survivors by one predicted metric at a time — the best 20% by
     docking score, then the best 10% of those by CNNscore. It is the cheap
     rehearsal of HTVS -> SP: it runs on predictions, so it costs nothing, and it
     is what decides the batch SIZE when batch_size is auto.
  3. RANK what is left with the acquisition rule (UCB and friends) and take the
     batch, then recover the SMILES — from preds.csv when the predict step carried
     them, otherwise by one scan of the library for the selected ids.
"""

from __future__ import annotations

from pathlib import Path

from chemflow.active_learning.workflows.utils import _pass_count


def _parse_filter(spec, metrics: list[str]) -> list[tuple[str, str]]:
    """Normalise ``predict_filter`` into ``[(metric, keep), ...]``.

    Accepts ``[{metric: docking_score, keep: "10%"}, ...]`` or the shorthand
    ``["docking_score:10%", "cnn_score:20%"]``.
    """
    stages: list[tuple[str, str]] = []
    for item in spec or []:
        if isinstance(item, dict):
            metric = str(item.get("metric") or item.get("name") or "").strip()
            keep = str(item.get("keep", item.get("top", "100%"))).strip()
        else:
            metric, _, keep = str(item).partition(":")
            metric, keep = metric.strip(), (keep.strip() or "100%")
        if not metric:
            raise ValueError(f"predict_filter entry has no metric: {item!r}")
        if metric not in metrics:
            raise ValueError(
                f"predict_filter metric {metric!r} is not predicted by this "
                f"configuration; available: {metrics}")
        stages.append((metric, keep))
    return stages


def _apply_predict_filter(cands: list, extra: dict, stages: list[tuple[str, str]],
                          directions: dict[str, bool], primary: str) -> list:
    """Narrow the predicted library one metric at a time, best first.

    This is the cheap half of the funnel: the same shape as docking HTVS -> SP, but
    run on PREDICTIONS, so it costs nothing and shapes what the expensive oracle
    ever sees. Each stage ranks the survivors by one predicted metric and keeps a
    fraction or a count of them; the direction of each metric comes from the engine
    registry, so 'best' means the right end for docking energies and for CNN scores
    alike. A compound with no value for a stage's metric is dropped by that stage.
    """
    pool = list(cands)
    for metric, keep in stages:
        if not pool:
            break
        lower = directions.get(metric, True)

        def value(c, _m=metric):
            return c.pred if _m == primary else (extra.get(c.cid) or {}).get(_m)

        have = [c for c in pool if value(c) is not None]
        dropped_blank = len(pool) - len(have)
        have.sort(key=value, reverse=not lower)
        n_keep = _pass_count(keep, len(have))
        print(f"  filter: {metric} ({'lower' if lower else 'higher'} is better) "
              f"keep {keep} -> {n_keep:,} of {len(have):,}"
              + (f"; {dropped_blank:,} had no {metric} and were dropped"
                 if dropped_blank else ""))
        pool = have[:n_keep]
    return pool


def _read_batch(path: Path) -> list[tuple[str, str]]:
    """Read a batch.smi ('SMILES<TAB>id' per line) back as (id, smiles) records."""
    records: list[tuple[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t") if "\t" in line else line.split()
            if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
                records.append((parts[1].strip(), parts[0].strip()))
    return records
