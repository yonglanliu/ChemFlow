"""Writing the result: tables, poses, and a report you can paste into a slide.

Three outputs, because three different people read them. The CSV is for
sorting and filtering; the SDF is for opening the chosen poses in Maestro or
PyMOL with the tier tagged on each record; the report is the paragraph you
would otherwise have to reconstruct from the terminal scrollback.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

COLUMNS = ["rank", "ligand_id", "selected_for", "cnn_vs", "cnnscore", "cnnaffinity",
           "cnnvariance", "docking_score", "ligand_efficiency", "heavy_atoms",
           "mw", "clogp", "tpsa", "hbd", "qed", "lle", "strain", "pains",
           "brenk_class", "smiles", "scaffold"]


def write_csv(picked: Sequence[dict], source: dict, path: str | Path,
              *, columns: Sequence[str] = COLUMNS) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(picked, key=lambda r: -(r.get("cnn_vs") if r.get("cnn_vs") is not None
                                             else float("-inf")))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for index, row in enumerate(ordered, 1):
            writer.writerow([index, row["id"], source.get(row["id"], "")]
                            + [row.get(c) for c in columns[3:]])
    return path


def write_all_compounds(rows: Sequence[dict], path: str | Path,
                        *, picked_ids: set[str] | None = None) -> Path:
    """Every compound considered, with the gate verdict — nothing disappears."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["ligand_id", "picked", "gate_fails"] + [c for c in COLUMNS[3:]]
    picked_ids = picked_ids or set()
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row["id"], int(row["id"] in picked_ids),
                             row.get("gate_fails", "")]
                            + [row.get(c) for c in columns[3:]])
    return path


def write_sdf(src: str | Path, picked: Sequence[dict], source: dict,
              path: str | Path) -> int:
    """Copy the chosen POSES out of the input, tagging the tier.

    Matched on record number rather than title: a docking SDF can hold several
    poses of one compound and only the pose the decision was made on belongs
    in the output.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = {row["record"]: source.get(row["id"], "") for row in picked
            if row.get("record", -1) >= 0}
    written = 0
    with open(src, encoding="utf-8", errors="replace") as fh, \
            open(path, "w", encoding="utf-8") as out:
        block, index = [], 0
        for line in fh:
            block.append(line)
            if not line.startswith("$$$$"):
                continue
            if index in keep:
                out.writelines(block[:-1])
                out.write(f">  <selected_for>\n{keep[index]}\n\n$$$$\n")
                written += 1
            block, index = [], index + 1
    return written


def summarise(cfg: dict, *, read: int, compounds: int, gated: int,
              census: dict, picked: Sequence[dict], source: dict) -> str:
    import statistics

    def median(field):
        values = [r[field] for r in picked if r.get(field) is not None]
        return statistics.median(values) if values else None

    tiers: dict[str, int] = {}
    for tier in source.values():
        tiers[tier] = tiers.get(tier, 0) + 1

    lines = [f"ChemFlow compound prioritisation — {cfg['mode']} selection",
             "",
             f"input        {cfg['input']['poses']}",
             f"records      {read:,}",
             f"compounds    {compounds:,} after keeping the best pose of each",
             f"gated        {gated:,} pass"]
    if census:
        lines.append("  removed by:")
        for name, n in sorted(census.items(), key=lambda kv: -kv[1]):
            lines.append(f"    {n:>7,}  {name}")
    lines += ["",
              f"selected     {len(picked):,} compounds, "
              f"{len({r['scaffold'] for r in picked})} scaffolds",
              "  by tier:    " + ", ".join(f"{k} {v}" for k, v in sorted(tiers.items()))]
    medians = [(f, median(f)) for f in ("cnn_vs", "docking_score", "ligand_efficiency",
                                        "mw", "clogp", "tpsa", "qed", "strain")]
    shown = [f"{name} {value:.2f}" for name, value in medians if value is not None]
    if shown:
        lines.append("  medians:    " + ", ".join(shown))
    lines += ["",
              "Diversity:   at most "
              f"{cfg['selection']['max_per_scaffold']} per Murcko scaffold, "
              f"Tanimoto <= {cfg['selection']['max_similarity']} to any earlier pick.",
              "Note:        scores built on a PREDICTED affinity (CNN_VS, "
              "ligand efficiency, LLE) order compounds within this run; they are "
              "not values to quote."]
    return "\n".join(lines)
