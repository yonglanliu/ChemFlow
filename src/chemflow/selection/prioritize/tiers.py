"""The four tiers, the diversity rules, and how the budget is actually spent.

The same gated compounds are ranked FOUR times, and the budget is filled from
each ordering in turn:

``potency``     the primary metric (CNN_VS by default)
``consensus``   the rank sum of two independent scores — where a physics-based
                score and a learned one agree
``efficiency``  affinity per heavy atom, above a heavy-atom floor
``series``      the best member of each populated Murcko family, so a hit
                arrives with analogues you can order next week

Why four and not one: on a real 8,440-compound pool the top 70 by CNN_VS and
the top 70 by ligand efficiency shared *zero* compounds. Two defensible
orderings of the same data disagreed completely, so sorting once and cutting
is a bet that that one ordering is right.

Walking an ordering, a compound is skipped when it was already taken, when its
Murcko scaffold is full, or when it is too similar to something already
picked. If a tier runs dry — a small pool may hold no scaffold family at all —
the remaining slots are topped up from the other orderings rather than
returning a short list, and those picks are labelled as top-ups.
"""

from __future__ import annotations

from typing import Callable, Sequence

LOWER_IS_BETTER = {"docking_score", "strain"}


def _key(metric: str) -> Callable[[dict], float]:
    sign = 1.0 if metric in LOWER_IS_BETTER else -1.0
    worst = float("inf") if metric in LOWER_IS_BETTER else float("-inf")

    def inner(row: dict) -> float:
        value = row.get(metric)
        return sign * (worst if value is None else value)
    return inner


def rank_sum(rows: Sequence[dict], metrics: Sequence[str]) -> list[dict]:
    """Borda count over several orderings — scale-free, outlier-tolerant.

    Raw values cannot be added: a kcal/mol score and a pK live on different
    scales, so whichever has the wider range would dominate. Ranks do not.
    """
    totals: dict[str, int] = {}
    for metric in metrics:
        for position, row in enumerate(sorted(rows, key=_key(metric))):
            totals[row["id"]] = totals.get(row["id"], 0) + position
    return sorted(rows, key=lambda r: totals.get(r["id"], 1 << 30))


def orderings(rows: Sequence[dict], selection: dict) -> dict[str, list[dict]]:
    primary = selection.get("primary_metric", "cnn_vs")
    consensus_metrics = selection.get("consensus_metrics") or ["docking_score", "cnnaffinity"]
    floor = int(selection.get("efficiency_min_heavy") or 0)
    min_members = int(selection.get("series_min_members") or 5)

    efficiency = [r for r in rows if (r.get("heavy_atoms") or 0) >= floor]
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["scaffold"]] = counts.get(row["scaffold"], 0) + 1
    seen, series = set(), []
    for row in sorted(rows, key=_key(primary)):
        if counts.get(row["scaffold"], 0) >= min_members and row["scaffold"] not in seen:
            seen.add(row["scaffold"])
            series.append(row)
    return {
        "potency": sorted(rows, key=_key(primary)),
        "consensus": rank_sum(rows, consensus_metrics),
        "efficiency": sorted(efficiency, key=_key("ligand_efficiency")),
        "series": series,
    }


def similarity(a, b) -> float:
    from rdkit import DataStructs

    return DataStructs.TanimotoSimilarity(a, b)


def pick(rows: Sequence[dict], selection: dict, *, log=print):
    """Fill the budget. Returns ``(picked, {id: tier})``.

    Pure bookkeeping apart from the fingerprint comparison, so the quota and
    diversity logic can be tested without a chemistry toolkit.
    """
    want = int(selection["n"])
    shares = selection["shares"]
    similar = float(selection["max_similarity"])
    per_scaffold = int(selection["max_per_scaffold"])
    lists = orderings(rows, selection)

    picked: list[dict] = []
    taken: set[str] = set()
    per_fw: dict[str, int] = {}
    source: dict[str, str] = {}

    def acceptable(row: dict) -> bool:
        if row["id"] in taken:
            return False
        if per_fw.get(row["scaffold"], 0) >= per_scaffold:
            return False
        if row.get("fp") is None:
            return True
        return not any(similarity(row["fp"], other["fp"]) > similar
                       for other in picked if other.get("fp") is not None)

    def take(row: dict, tier: str) -> None:
        picked.append(row)
        taken.add(row["id"])
        per_fw[row["scaffold"]] = per_fw.get(row["scaffold"], 0) + 1
        source[row["id"]] = tier

    filled: dict[str, int] = {}
    for tier in ("potency", "consensus", "efficiency", "series"):
        quota = round(want * float(shares.get(tier, 0)))
        got = 0
        for row in lists[tier]:
            if got >= quota or len(picked) >= want:
                break
            if acceptable(row):
                take(row, tier)
                got += 1
        filled[tier] = got
        log(f"  {tier:<12} {got:>5} of {quota}")

    # A tier can run dry — a small pool may hold no scaffold family at all, so
    # `series` finds nothing. Hand its slots to the OTHER tiers in proportion
    # to their shares rather than giving them all to whichever comes first,
    # which would quietly turn 40/30/15/15 into 53/30/15/2. Each round of the
    # loop offers one slot to each tier that is still live, so the final mix
    # stays as close to the requested ratio as the pool allows.
    if selection.get("top_up", True) and len(picked) < want:
        before = len(picked)
        live = [t for t in ("potency", "consensus", "efficiency", "series")
                if float(shares.get(t, 0)) > 0]
        cursor = {t: 0 for t in live}
        extra: dict[str, int] = {t: 0 for t in live}
        while len(picked) < want and live:
            total = sum(float(shares[t]) for t in live)
            progressed = False
            for tier in list(live):
                # how many of the remaining slots this tier is owed
                owed = max(1, round((want - len(picked)) * float(shares[tier]) / total))
                taken_here = 0
                while taken_here < owed and len(picked) < want:
                    if cursor[tier] >= len(lists[tier]):
                        live.remove(tier)
                        break
                    row = lists[tier][cursor[tier]]
                    cursor[tier] += 1
                    if acceptable(row):
                        take(row, f"{tier}+")
                        taken_here += 1
                        extra[tier] += 1
                        progressed = True
            if not progressed:
                break
        share_text = ", ".join(f"{t} +{n}" for t, n in extra.items() if n)
        log(f"  {'top-up':<12} {len(picked) - before:>5}        "
            f"(a tier ran out; redistributed by share — {share_text or 'none'})")

    log(f"  {'total':<12} {len(picked):>5}        "
        f"({len({r['scaffold'] for r in picked})} scaffolds)")
    return picked, source
