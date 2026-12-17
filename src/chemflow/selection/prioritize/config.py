"""The workflow configuration for compound prioritisation.

One YAML file describes a whole run — where the poses come from, what is
gated out, how the budget is split between the tiers, how diverse the list has
to be, and what to write. Two presets ship with it:

``hit``   discovery settings: a wide property window, a fragment-tolerant
          efficiency tier, four tiers spanning potency, consensus, efficiency
          and series coverage. Use after docking, to choose what to buy.
``lead``  the same engine with lead-like settings: a tighter window, no
          fragments, the budget shifted toward compounds that are good on more
          than one axis, and a stricter diversity rule because a lead series
          should not be bought twice.

The two differ in NUMBERS, not in machinery. That is deliberate: a preset you
can read and edit beats a second code path you have to maintain.

    from chemflow.selection.prioritize import config
    cfg = config.load("hit_sel.yaml")          # file + defaults, validated
    cfg = config.preset("lead")                # defaults only
    print(config.to_yaml(cfg, commented=True)) # a template to edit
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------- schema
#: Everything the engine understands, with the values used when the YAML is
#: silent. Keep this the single source of truth — the CLI, the desktop and the
#: template generator all read it.
DEFAULTS: dict[str, Any] = {
    "mode": "hit",
    "input": {
        "poses": None,              # SDF of docked poses, or a CSV with SMILES
        "smiles_column": None,      # tables only; guessed when omitted
        "best_pose_per_compound": True,
        "rank_poses_by": "cnn_vs",  # which pose of a compound to keep
    },
    "gates": {                      # null = not checked; the irreparable only
        "min_cnnscore": None,
        "max_cnnvariance": None,
        "max_docking_score": None,
        "max_strain": None,
        "max_mw": None,
        "max_clogp": None,
        "max_tpsa": None,
        "max_hbd": None,
        "min_qed": None,
        "drop_pains": False,
        "drop_reactive": False,     # reactive Brenk class only
        "drop_brenk": False,        # every Brenk match (strict)
    },
    "selection": {
        "n": 200,
        "shares": {"potency": 0.40, "consensus": 0.30,
                   "efficiency": 0.15, "series": 0.15},
        "primary_metric": "cnn_vs",         # what the potency tier ranks on
        "consensus_metrics": ["docking_score", "cnnaffinity"],
        "efficiency_min_heavy": 18,         # 0 lets the tier buy fragments
        "series_min_members": 5,
        "max_similarity": 0.65,             # ECFP4 Tanimoto, within the list
        "max_per_scaffold": 3,
        "top_up": True,                     # fill from other tiers if one runs dry
    },
    "figures": {
        "enabled": False,
        "distributions": True,      # every gated score, BEFORE the gates, with
                                    # the median and your threshold drawn on it
        "panels": True,             # pool vs picks: scores, size, logP, strain
        "chemical_space": True,     # Butina clusters + 2D map + coverage
        "cluster_cutoff": 0.6,      # Butina DISTANCE cutoff (1 - Tanimoto)
        "dpi": 200,
        "formats": ["png", "pdf"],
    },
    "output": {
        "dir": "prioritization",
        "csv": "selected.csv",
        "sdf": "selected.sdf",
        "all_compounds_csv": "all_compounds.csv",
        "report": "report.txt",
    },
}

#: What each preset changes relative to :data:`DEFAULTS`.
PRESETS: dict[str, dict[str, Any]] = {
    "hit": {
        "mode": "hit",
        "gates": {"min_cnnscore": 0.8, "max_cnnvariance": 1.0,
                  "max_strain": 5.0, "max_mw": 500.0, "max_clogp": 5.0,
                  "max_tpsa": 120.0, "drop_pains": True, "drop_reactive": True},
        "selection": {"n": 200,
                      "shares": {"potency": 0.40, "consensus": 0.30,
                                 "efficiency": 0.15, "series": 0.15},
                      "efficiency_min_heavy": 18, "max_similarity": 0.65,
                      "max_per_scaffold": 3},
        "figures": {"enabled": True},
    },
    "lead": {
        "mode": "lead",
        # Lead-like: a tighter window, nothing fragment-sized, and more of the
        # budget on compounds two methods agree about. The point of a lead list
        # is depth in a few good series, not breadth.
        "gates": {"min_cnnscore": 0.85, "max_cnnvariance": 0.5,
                  "max_strain": 4.0, "max_mw": 450.0, "max_clogp": 4.0,
                  "max_tpsa": 100.0, "max_hbd": 3, "min_qed": 0.5,
                  "drop_pains": True, "drop_reactive": True},
        "selection": {"n": 50,
                      "shares": {"potency": 0.30, "consensus": 0.40,
                                 "efficiency": 0.15, "series": 0.15},
                      "efficiency_min_heavy": 22, "series_min_members": 3,
                      "max_similarity": 0.55, "max_per_scaffold": 2},
        "figures": {"enabled": True},
    },
}

TIERS = ("potency", "consensus", "efficiency", "series")


class ConfigError(ValueError):
    """A configuration that would not do what it says."""


# ------------------------------------------------------------------ building
def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (extra or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def preset(name: str = "hit") -> dict:
    """The defaults with a preset applied. Unknown name is an error, not a guess."""
    if name not in PRESETS:
        raise ConfigError(f"unknown preset {name!r}; have {', '.join(PRESETS)}")
    return _merge(DEFAULTS, PRESETS[name])


def load(path: str | Path | None, *, mode: str | None = None,
         overrides: dict | None = None) -> dict:
    """Read a YAML file over a preset, then validate.

    ``mode`` wins over the file's own ``mode`` so ``chemflow com_sel lead``
    can run a config written for hit selection without editing it.
    """
    data: dict = {}
    if path is not None:
        import yaml

        text = Path(path).expanduser().read_text(encoding="utf-8")
        data = yaml.safe_load(text) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"{path}: the top level must be a mapping")
    chosen = mode or data.get("mode") or "hit"
    cfg = _merge(preset(chosen), data)
    cfg["mode"] = chosen
    if overrides:
        cfg = _merge(cfg, overrides)
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    unknown_top = set(cfg) - set(DEFAULTS)
    if unknown_top:
        raise ConfigError("unknown top-level key(s): " + ", ".join(sorted(unknown_top)))
    for section in ("input", "gates", "selection", "figures", "output"):
        unknown = set(cfg.get(section, {})) - set(DEFAULTS[section])
        if unknown:
            raise ConfigError(f"unknown key(s) in {section}: " + ", ".join(sorted(unknown)))

    sel = cfg["selection"]
    if int(sel["n"]) < 1:
        raise ConfigError("selection.n must be at least 1")
    shares = sel["shares"]
    missing = [t for t in TIERS if t not in shares]
    if missing:
        raise ConfigError("selection.shares is missing: " + ", ".join(missing))
    total = sum(float(shares[t]) for t in TIERS)
    if abs(total - 1.0) > 0.01:
        raise ConfigError(f"selection.shares must sum to 1, got {total:.2f}")
    if not 0 < float(sel["max_similarity"]) <= 1:
        raise ConfigError("selection.max_similarity must be in (0, 1]")
    if int(sel["max_per_scaffold"]) < 1:
        raise ConfigError("selection.max_per_scaffold must be at least 1")
    if not 0 < float(cfg["figures"]["cluster_cutoff"]) < 1:
        raise ConfigError("figures.cluster_cutoff is a DISTANCE in (0, 1)")

    gates = cfg["gates"]
    if gates.get("min_cnnscore") is not None and not 0 <= gates["min_cnnscore"] <= 1:
        raise ConfigError("gates.min_cnnscore is a probability in [0, 1]")
    if gates.get("max_docking_score") is not None and gates["max_docking_score"] > 0:
        raise ConfigError("gates.max_docking_score is a kcal/mol ceiling and should "
                          "be negative, e.g. -9")


# ----------------------------------------------------------------- templates
_COMMENTS = {
    "input": "where the compounds come from",
    "gates": "hard filters — only for what cannot be fixed later.\n"
             "# A null limit is not checked. Judge min_cnnscore against THIS\n"
             "# run's distribution: 0.8 keeps most poses on one target and 5%\n"
             "# on another.",
    "selection": "the budget and how it is spent.\n"
                 "# The four tiers are four complete orderings of the SAME gated\n"
                 "# compounds, filled in turn; a compound already taken, over the\n"
                 "# scaffold cap, or too similar to a pick is skipped.",
    "figures": "the --figures switch and what it draws.\n"
               "# enabled: true writes both plots next to the tables; set it\n"
               "# here rather than remembering a flag. distributions = every\n"
               "# gated score BEFORE the gates, with the median and your\n"
               "# threshold marked and the survivor count — read this one\n"
               "# first. panels = pool against\n"
               "# picks (scores, size, cLogP, strain, scaffold occupancy);\n"
               "# chemical_space = Butina clusters, a 2D map coloured by tier,\n"
               "# and how much of each large cluster was bought.",
    "output": "what gets written, and where",
}


def to_yaml(cfg: dict, *, commented: bool = False) -> str:
    """Serialise, optionally with a short comment above each section."""
    import yaml

    if not commented:
        return yaml.safe_dump(cfg, sort_keys=False, default_flow_style=False)
    out = [f"# ChemFlow compound prioritisation — {cfg.get('mode', 'hit')} selection",
           "#",
           "# chemflow com_sel hit  --config this_file.yaml",
           "# chemflow com_sel lead --config this_file.yaml",
           "",
           f"mode: {cfg.get('mode', 'hit')}",
           ""]
    for section in ("input", "gates", "selection", "figures", "output"):
        out.append(f"# {_COMMENTS[section]}")
        out.append(yaml.safe_dump({section: cfg[section]}, sort_keys=False,
                                  default_flow_style=False).rstrip())
        out.append("")
    return "\n".join(out)


def write_template(path: str | Path, mode: str = "hit") -> Path:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_yaml(preset(mode), commented=True), encoding="utf-8")
    return path
