"""Run a prioritisation from end to end: read, gate, rank, write, plot.

    from chemflow.selection.prioritize import run, config
    result = run(config.load("hit_sel.yaml"))

Every step is a separate module so the desktop and the CLI can drive the same
code and stop wherever they like; this is just the glue, and the order it
imposes is the method:

    read -> one row per compound -> gates -> four tiers with diversity
         -> tables + poses -> figures -> report
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chemflow.selection.prioritize import config as config_mod
from chemflow.selection.prioritize import figures as figures_mod
from chemflow.selection.prioritize import pool as pool_mod
from chemflow.selection.prioritize import report as report_mod
from chemflow.selection.prioritize import tiers as tiers_mod


@dataclass
class Result:
    cfg: dict
    rows: list = field(default_factory=list)      # every compound, gated or not
    gated: list = field(default_factory=list)     # what reached the tiers
    picked: list = field(default_factory=list)
    source: dict = field(default_factory=dict)    # ligand_id -> tier
    census: dict = field(default_factory=dict)    # gate -> how many it removed
    outputs: dict = field(default_factory=dict)   # name -> path
    figure_stats: dict = field(default_factory=dict)
    text: str = ""


def run(cfg: dict, *, log=print) -> Result:
    config_mod.validate(cfg)
    source_file = cfg["input"]["poses"]
    if not source_file:
        raise config_mod.ConfigError("input.poses is not set — give the SDF of "
                                     "poses or a table with SMILES")
    path = Path(source_file).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)

    rows = pool_mod.read(path, smiles_column=cfg["input"].get("smiles_column"))
    n_read = len(rows)
    log(f"{n_read:,} records read from {path.name}")
    if cfg["input"].get("best_pose_per_compound", True):
        rows = pool_mod.best_pose_per_compound(
            rows, cfg["input"].get("rank_poses_by", "cnn_vs"))
        log(f"  {len(rows):,} compounds after keeping the best pose of each")

    gated, census = pool_mod.apply_gates(rows, cfg["gates"])
    if census:
        log("  gates removed:")
        for name, n in sorted(census.items(), key=lambda kv: -kv[1]):
            log(f"    {n:>7,}  {name}")
    log(f"{len(gated):,} eligible compounds -> picking {cfg['selection']['n']}")
    if len(gated) < int(cfg["selection"]["n"]):
        log("  (fewer candidates than the budget — the list will be short)")

    picked, chosen_by = tiers_mod.pick(gated, cfg["selection"], log=log)

    out_dir = Path(cfg["output"]["dir"]).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    result = Result(cfg=cfg, rows=rows, gated=gated, picked=picked,
                    source=chosen_by, census=census)

    result.outputs["csv"] = report_mod.write_csv(picked, chosen_by,
                                                 out_dir / cfg["output"]["csv"])
    if cfg["output"].get("all_compounds_csv"):
        result.outputs["all_compounds"] = report_mod.write_all_compounds(
            rows, out_dir / cfg["output"]["all_compounds_csv"],
            picked_ids={r["id"] for r in picked})
    if cfg["output"].get("sdf") and path.suffix.lower() in {".sdf", ".sd"}:
        target = out_dir / cfg["output"]["sdf"]
        written = report_mod.write_sdf(path, picked, chosen_by, target)
        result.outputs["sdf"] = target
        log(f"  {written:,} poses -> {target}")

    figures_cfg = cfg.get("figures", {})
    if figures_cfg.get("enabled"):
        formats = figures_cfg.get("formats") or ["png"]
        dpi = int(figures_cfg.get("dpi", 200))
        try:
            if figures_cfg.get("distributions", True):
                paths = figures_mod.distributions(
                    rows, cfg["gates"], out_dir / "distributions",
                    dpi=dpi, formats=formats,
                    title=f"Before the gates: {len(rows):,} compounds, "
                          f"{len(gated):,} pass")
                if paths:
                    result.outputs["distributions"] = paths[0]
                    log(f"  figure -> {paths[0]}")
            if figures_cfg.get("panels", True):
                paths = figures_mod.panels(
                    gated, picked, chosen_by, out_dir / "panels",
                    dpi=dpi, formats=formats,
                    title=f"{cfg['mode']} selection: {len(picked):,} of {len(gated):,} gated")
                result.outputs["panels"] = paths[0]
                log(f"  figure -> {paths[0]}")
            if figures_cfg.get("chemical_space", True):
                paths, stats = figures_mod.chemical_space(
                    gated, picked, chosen_by, out_dir / "chemical_space",
                    cutoff=float(figures_cfg.get("cluster_cutoff", 0.6)),
                    dpi=dpi, formats=formats)
                result.outputs["chemical_space"] = paths[0]
                result.figure_stats = stats
                log(f"  figure -> {paths[0]}  "
                    f"({stats['covered']} of {stats['populated']} populated "
                    f"clusters covered)")
        except Exception as exc:        # a plot must never lose you the table
            log(f"  figures failed: {type(exc).__name__}: {exc}")

    result.text = report_mod.summarise(cfg, read=n_read, compounds=len(rows),
                                       gated=len(gated), census=census,
                                       picked=picked, source=chosen_by)
    if cfg["output"].get("report"):
        target = out_dir / cfg["output"]["report"]
        target.write_text(result.text + "\n", encoding="utf-8")
        result.outputs["report"] = target
    return result
