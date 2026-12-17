"""Shared plumbing for ``chemflow com_sel`` — one place for the flags.

``hit_sel`` and ``lead_sel`` are the same command with a different preset, so
they share every option. Anything passed on the command line overrides the
YAML, which overrides the preset, which overrides the defaults.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chemflow.selection.prioritize import config as config_mod


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", help="workflow YAML (chemflow com_sel generate "
                                         "writes a commented one)")
    parser.add_argument("--poses", help="SDF of docked poses, or a table with SMILES "
                                        "(overrides input.poses)")
    parser.add_argument("--smiles-column", dest="smiles_column",
                        help="tables only; guessed when omitted")
    parser.add_argument("-n", "--n", type=int, default=None, dest="n",
                        help="how many compounds to select")
    parser.add_argument("--out-dir", dest="out_dir", help="where the results go")

    gates = parser.add_argument_group("gates (override the preset; null = not checked)")
    gates.add_argument("--min-cnnscore", type=float, dest="min_cnnscore",
                       help="pose confidence, 0-1. Judge it against THIS run's "
                            "distribution — a threshold that keeps most poses on "
                            "one target can delete 95%% on another")
    gates.add_argument("--max-cnnvariance", type=float, dest="max_cnnvariance")
    gates.add_argument("--max-docking-score", type=float, dest="max_docking_score")
    gates.add_argument("--max-strain", type=float, dest="max_strain")
    gates.add_argument("--max-mw", type=float, dest="max_mw")
    gates.add_argument("--max-clogp", type=float, dest="max_clogp")
    gates.add_argument("--max-tpsa", type=float, dest="max_tpsa")
    gates.add_argument("--drop-pains", action="store_true", default=None,
                       dest="drop_pains")
    gates.add_argument("--keep-pains", action="store_false", dest="drop_pains")
    gates.add_argument("--drop-reactive", action="store_true", default=None,
                       dest="drop_reactive",
                       help="remove the reactive Brenk class, keep developability flags")
    gates.add_argument("--keep-reactive", action="store_false", dest="drop_reactive")

    tiers = parser.add_argument_group("budget and diversity")
    tiers.add_argument("--shares", help="potency,consensus,efficiency,series — "
                                        "four fractions summing to 1")
    tiers.add_argument("--max-similarity", type=float, dest="max_similarity",
                       help="ECFP4 Tanimoto ceiling against compounds already picked")
    tiers.add_argument("--max-per-scaffold", type=int, dest="max_per_scaffold")
    tiers.add_argument("--efficiency-min-heavy", type=int, dest="efficiency_min_heavy",
                       help="smallest compound the efficiency tier may take "
                            "(0 allows fragments)")


def add_figure_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("figures")
    group.add_argument("--figures", action="store_true", default=None,
                       help="write the property panels and the chemical-space map. "
                            "This is figures.enabled in the YAML — set it there to "
                            "make it part of the workflow; the flag is a one-off "
                            "override")
    group.add_argument("--no-figures", action="store_false", dest="figures")
    group.add_argument("--figure-format", dest="figure_formats", action="append",
                       help="png, pdf or svg; repeat for several")
    group.add_argument("--cluster-cutoff", type=float, dest="cluster_cutoff",
                       help="Butina DISTANCE cutoff for the space map (default 0.6)")


_GATE_KEYS = ("min_cnnscore", "max_cnnvariance", "max_docking_score", "max_strain",
              "max_mw", "max_clogp", "max_tpsa", "drop_pains", "drop_reactive")
_SELECTION_KEYS = ("max_similarity", "max_per_scaffold", "efficiency_min_heavy")


def overrides_from(args: argparse.Namespace) -> dict:
    """Only what the user actually typed — never the argparse defaults."""
    out: dict = {"input": {}, "gates": {}, "selection": {}, "figures": {}, "output": {}}
    if getattr(args, "poses", None):
        out["input"]["poses"] = args.poses
    if getattr(args, "smiles_column", None):
        out["input"]["smiles_column"] = args.smiles_column
    if getattr(args, "n", None):
        out["selection"]["n"] = args.n
    if getattr(args, "out_dir", None):
        out["output"]["dir"] = args.out_dir
    for key in _GATE_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            out["gates"][key] = value
    for key in _SELECTION_KEYS:
        value = getattr(args, key, None)
        if value is not None:
            out["selection"][key] = value
    if getattr(args, "shares", None):
        parts = [float(x) for x in args.shares.split(",")]
        if len(parts) != 4:
            raise SystemExit("--shares needs four fractions: "
                             "potency,consensus,efficiency,series")
        out["selection"]["shares"] = dict(zip(
            ("potency", "consensus", "efficiency", "series"), parts))
    if getattr(args, "figures", None) is not None:
        out["figures"]["enabled"] = args.figures
    if getattr(args, "figure_formats", None):
        out["figures"]["formats"] = args.figure_formats
    if getattr(args, "cluster_cutoff", None) is not None:
        out["figures"]["cluster_cutoff"] = args.cluster_cutoff
    return {k: v for k, v in out.items() if v}


def execute(args: argparse.Namespace, mode: str) -> int:
    """Shared body of `com_sel hit` and `com_sel lead`."""
    from chemflow.selection.prioritize import run

    try:
        cfg = config_mod.load(args.config, mode=mode, overrides=overrides_from(args))
    except config_mod.ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1
    if not cfg["input"]["poses"]:
        print("nothing to read: pass --poses, or set input.poses in the YAML",
              file=sys.stderr)
        return 1
    try:
        result = run(cfg)
    except FileNotFoundError as exc:
        print(f"not found: {exc}", file=sys.stderr)
        return 1
    except config_mod.ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1

    print()
    print(result.text)
    print()
    for name, path in result.outputs.items():
        print(f"  {name:<14} {path}")
    used = Path(cfg["output"]["dir"]).expanduser() / "config.used.yaml"
    used.write_text(config_mod.to_yaml(cfg), encoding="utf-8")
    print(f"  {'config':<14} {used}")
    return 0
