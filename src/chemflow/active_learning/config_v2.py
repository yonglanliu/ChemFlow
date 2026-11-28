"""Schema 2: the config as the STAGES the loop runs, not one flat namespace.

A flat al.yaml works, but it hides the pipeline — ``seed_size``, ``batch_size``,
``predict_filter`` and ``final_top_n`` sit at the same level and nothing says
which belongs to round 0, which to every round, and which runs once at the end.
Schema 2 writes them where they happen::

    stages:
      seed_generation: {...}            # round 0
      stage_loop:
        docking: {...}                  # every round: oracle + what it leaves
        ml: {...}                       # every round: surrogate, batch, prediction
      final_screening: {...}            # once, after the last round

This module is the translator, both ways. :func:`from_v2` turns the stage form
into the flat keys every stage module already consumes, so the loop itself did
not have to change; :func:`to_v2` is the inverse and is what the desktop writes.
Keeping both here (and round-tripping them in the tests) is what stops the two
shapes from drifting apart.

Three conveniences, because they are what people actually type:
  * ``100,000`` and ``1_000_000`` are numbers;
  * ``10%`` is a ratio wherever a ratio is meant;
  * ``stages.stage_loop.docking:`` as a literal dotted key is expanded into the
    nested mapping, so a config written that way parses.
"""

from __future__ import annotations

from typing import Any

SCHEMA_KEY = "stages"

# flat key -> where it lives in the stage tree. Everything else is top level.
# (Kept as data so to_v2/from_v2 cannot disagree about a name.)
_SEED = "stages.seed_generation"
_DOCK = "stages.stage_loop.docking"
_RESCORE = "stages.stage_loop.docking.rescore"
_ML = "stages.stage_loop.ml"
_FINAL_PRED = "stages.final_screening.prediction"
_FINAL_DOCK = "stages.final_screening.sp_docking"
_FINAL_RESCORE = "stages.final_screening.rescore"
_FINAL_SELECT = "stages.final_screening.selection"

#: ``flat key: (section, stage key)``. A ``None`` stage key means "same name".
_MAP: dict[str, tuple[str, str | None]] = {
    # --- round 0 ---------------------------------------------------------
    "seed": (_SEED, "random_seed"),
    "seed_size": (_SEED, "fetch_seed_size"),
    "seed_method": (_SEED, "strategy"),
    "seed_pool": (_SEED, "pool"),
    "seed_scan_cap": (_SEED, "scan_cap"),
    "seed_include": (_SEED, None),
    "seed_from_include": (_SEED, "seed_from_include_only"),
    # --- the oracle ------------------------------------------------------
    "docking_engine": (_DOCK, "engine"),
    "modules": (_DOCK, None),
    "receptor": (_DOCK, None),
    "oracle_command": (_DOCK, "command"),
    "oracle_options": (_DOCK, "options"),
    "batch_size": (_DOCK, "dock_top_n"),
    "keep_positive_score": (_DOCK, None),
    "strain_filter": (_DOCK, "strain"),
    "strain_backend": (_DOCK, "strain_backend"),
    "strain_max_local": (_DOCK, "strain_max_local"),
    "strain_max_global": (_DOCK, "strain_max_global"),
    "strain_confs": (_DOCK, "strain_confs"),
    "strain_rule": (_DOCK, "strain_rule"),
    "strain_jobs": (_DOCK, "strain_jobs"),
    "strain_dielectric": (_DOCK, "strain_dielectric"),
    "strain_epsilon": (_DOCK, "strain_epsilon"),
    "strain_total": (_DOCK, "strain_total"),
    "strain_max_torsion": (_DOCK, "strain_max_torsion"),
    "strain_mode": (_DOCK, "strain_mode"),
    "extract_receptor_pdb": (_DOCK, None),
    "receptor_pdb": (_DOCK, None),
    "extract_ligand_pose": (_DOCK, None),
    "ligand_pose": (_DOCK, None),
    "docking_csv": (_DOCK, None),
    # --- the rescore pass ------------------------------------------------
    "rescore_receptor": (_RESCORE, "receptor"),
    "rescore_options": (_RESCORE, "options"),
    "rescore_modules": (_RESCORE, "modules"),
    "oracle_pass_to_next": (_RESCORE, "ratio"),
    "rescore_poses": (_RESCORE, "poses"),
    "rescore_csv": (_RESCORE, "csv"),
    # --- surrogate + acquisition ----------------------------------------
    "train_models": (_ML, "number_models"),
    "train_config": (_ML, "config"),
    "train_command": (_ML, "command"),
    "train_render": (_ML, "render_config"),
    "train_restart": (_ML, "restart"),
    "train_overrides": (_ML, "overrides"),
    "train_targets": (_ML, "training_metrics"),
    "primary_metric": (_ML, None),
    "train_sample_size": (_ML, "sample_size_per_round"),
    "train_sample_method": (_ML, "sample_method"),
    "train_sample_max_per_cluster": (_ML, "maximum_samples_from_each_cluster"),
    "strategy": (_ML, "acquisition"),
    "kappa": (_ML, None),
    "max_per_cluster": (_ML, "acquisition_max_per_cluster"),
    "predict_command": (_ML, "predict_command"),
    # --- the final screen -------------------------------------------------
    "final_select": (_FINAL_PRED, "enabled"),
    "final_predict": (_FINAL_PRED, "predict_again"),
    "final_n_tasks": (_FINAL_PRED, "n_tasks"),
    "final_n_subset": (_FINAL_PRED, "n_subset"),
    "final_top_n": (_FINAL_PRED, "keep_top_n"),
    "final_dock": (_FINAL_DOCK, "enabled"),
    "final_output": (_FINAL_DOCK, "output"),
    "final_require": (_FINAL_SELECT, "require"),
    "final_rank_by": (_FINAL_SELECT, "rank_by"),
}

# Keys that stay at the top of the file: they describe the run, not a stage.
_TOP = ("workdir", "job_name", "library", "library_shards", "smiles_column",
        "id_column", "rounds", "cleanup", "cleanup_keep_rounds", "top_n",
        "nodes_enabled")


def _num(value: Any) -> Any:
    """``"100,000"`` -> 100000, ``"1_000_000"`` -> 1000000; anything else as-is."""
    if isinstance(value, str):
        text = value.strip().replace(",", "").replace("_", "")
        if text.lstrip("+-").isdigit():
            return int(text)
    return value


def _ratio(value: Any) -> str:
    """A keep-rule as the loop spells it: ``"10%"``, ``"0.1"`` or a count."""
    if isinstance(value, (int, float)):
        return f"{value:g}" if value > 1 else f"{value:g}"
    text = str(value or "").strip()
    return text or "100%"


def expand_dotted(data: dict) -> dict:
    """``{"stages.stage_loop.ml": {...}}`` -> nested mappings, merged.

    Your draft wrote the sections as dotted keys; a YAML reader sees those as
    flat strings, so expand them before anything else looks at the file.
    """
    out: dict = {}
    for key, value in (data or {}).items():
        if not isinstance(key, str) or "." not in key:
            out[key] = _merge(out.get(key), value)
            continue
        parts = key.split(".")
        node = out
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = _merge(node.get(parts[-1]), value)
    return out


def _merge(old: Any, new: Any) -> Any:
    if isinstance(old, dict) and isinstance(new, dict):
        merged = dict(old)
        for k, v in new.items():
            merged[k] = _merge(merged.get(k), v)
        return merged
    return new


def is_v2(data: dict) -> bool:
    """True when the file is stage-structured (nested or dotted)."""
    if not isinstance(data, dict):
        return False
    return SCHEMA_KEY in data or any(
        isinstance(k, str) and k.startswith(SCHEMA_KEY + ".") for k in data)


def _dig(tree: dict, path: str) -> dict:
    node: Any = tree
    for part in path.split("."):
        if not isinstance(node, dict):
            return {}
        node = node.get(part, {})
    return node if isinstance(node, dict) else {}


def _plant(tree: dict, path: str, key: str, value: Any) -> None:
    node = tree
    for part in path.split("."):
        node = node.setdefault(part, {})
    node[key] = value


def from_v2(data: dict) -> dict:
    """Stage-structured config -> the flat keys the loop reads."""
    data = expand_dotted(data)
    flat: dict[str, Any] = {k: _num(v) for k, v in data.items() if k != SCHEMA_KEY}

    for flat_key, (path, stage_key) in _MAP.items():
        section = _dig(data, path)
        name = stage_key or flat_key
        if name in section:
            flat[flat_key] = _num(section[name])

    seed = _dig(data, _SEED)
    dock = _dig(data, _DOCK)
    rescore = _dig(data, _RESCORE)
    ml = _dig(data, _ML)
    fpred = _dig(data, _FINAL_PRED)
    fdock = _dig(data, _FINAL_DOCK)
    frescore = _dig(data, _FINAL_RESCORE)

    # seed_include_need_dock reads the way a person thinks; the loop asks the
    # opposite question ("are these already docked?").
    if "seed_include_need_dock" in seed:
        flat["seed_include_docked"] = not bool(seed["seed_include_need_dock"])

    # The engine block: only the chosen engine's knobs are read, and they become
    # the wrapper's positional arguments rather than a command the user types.
    engine = str(dock.get("engine") or flat.get("docking_engine") or "").strip()
    engine = engine.split("(")[0].strip() or engine          # "vsw (schrodinger)"
    if engine:
        flat["docking_engine"] = engine
    block = dock.get(engine) if isinstance(dock.get(engine), dict) else {}
    if block and not str(flat.get("oracle_command") or "").strip():
        flat["oracle_command"] = _wrapper_command(engine, block)
    if block.get("keep_percent") is not None:
        keep = float(_num(block["keep_percent"]) or 100)
        if keep < 100:
            # The loop needs a label for EVERY compound it sent, including the bad
            # ones — a surrogate trained only on survivors learns a censored view.
            raise ValueError(
                f"{engine}.keep_percent is {keep:g}%, but active learning needs a "
                "score for every compound in the batch. Leave it at 100.")
        flat["oracle_keep_percent"] = keep

    # rescore: a block with enabled/engine, not a bare string
    if rescore:
        on = rescore.get("enabled", True)
        flat["rescore"] = (str(rescore.get("engine") or "gnina") if on else "none")
        if "ratio" in rescore:
            flat["oracle_pass_to_next"] = _ratio(rescore["ratio"])

    # dock_top_n IS the batch, and rank_by is how it is cut out of the
    # predictions. Each entry is either a metric name (the keeps are then the
    # canonical 2x-headroom ladder) or an explicit {metric, keep} mapping.
    want = _num(dock.get("dock_top_n", 0)) or 0
    raw_rank = dock.get("rank_by") or []
    explicit = [r for r in raw_rank if isinstance(r, dict)]
    rank_by = [str(r).strip() for r in raw_rank
               if not isinstance(r, dict) and str(r).strip()]
    if explicit:
        flat["predict_filter"] = [{"metric": _canon_metric(r.get("metric", "")),
                                   "keep": _num(r.get("keep", "10%"))}
                                  for r in explicit]
    elif want and rank_by:
        flat["predict_filter"] = _rank_by_filter(rank_by, int(want))
    if want:
        flat["batch_size"] = int(want)

    # how much of the library each round scores, and how it is drawn
    if "predict_size_per_round" in ml:
        flat["predict_size_per_round"] = _num(ml["predict_size_per_round"])
    if "fetch_method_from_db" in ml:
        flat["fetch_method_from_db"] = str(ml["fetch_method_from_db"])

    # the final screen's two cuts, as one funnel over the predicted metrics
    final_filter = []
    if fdock.get("keep_top_ratio") is not None:
        final_filter.append({"metric": flat.get("primary_metric") or "docking_score",
                             "keep": _ratio(fdock["keep_top_ratio"])})
    if frescore.get("keep_top_ratio") is not None and frescore.get("enabled", True):
        metrics = [_canon_metric(m) for m in (frescore.get("metrics") or ["cnn_score"])]
        # Default to the same signal the loop ranks on (cnn_score) rather than
        # whichever metric happens to be listed last; `metric:` overrides it.
        chosen = _canon_metric(frescore.get("metric") or "")
        if chosen not in metrics:
            chosen = "cnn_score" if "cnn_score" in metrics else metrics[-1]
        final_filter.append({"metric": chosen,
                             "keep": _ratio(frescore["keep_top_ratio"])})
    if final_filter:
        flat["final_filter"] = final_filter
    if fpred:
        flat.setdefault("final_select", bool(fpred.get("enabled", True)))

    # metric names are written the way Schrodinger/GNINA print them; the loop
    # knows them by the registry's column names.
    if flat.get("train_targets"):
        flat["train_targets"] = [_canon_metric(m) for m in flat["train_targets"]]
    if flat.get("primary_metric"):
        flat["primary_metric"] = _canon_metric(flat["primary_metric"])
    if flat.get("final_rank_by"):
        flat["final_rank_by"] = _canon_metric(flat["final_rank_by"])
    if flat.get("final_require"):
        flat["final_require"] = {_canon_metric(k): v
                                 for k, v in flat["final_require"].items()}
    return flat


#: how people write a metric -> what the engine registry calls it
_METRIC_ALIASES = {
    "cnnscore": "cnn_score",
    "cnn_score": "cnn_score",
    "cnnaffinity": "cnn_affinity",
    "cnn_affinity": "cnn_affinity",
    "cnn_vs": "cnn_vs",
    "cnnvs": "cnn_vs",
    "cnn vs": "cnn_vs",
    "glidescore": "glide_score",
    "dockingscore": "docking_score",
    "docking_score": "docking_score",
}


def _canon_metric(name: str) -> str:
    return _METRIC_ALIASES.get(str(name).strip().lower(), str(name).strip())


def _rank_by_filter(rank_by: list[str], want: int) -> list[dict]:
    """``[a, b]`` + N -> the cuts that leave acquisition something to choose from.

    Each stage is a HARD cut on a predicted metric, and acquisition then picks
    the batch out of what survives — ranked by ``primary_metric``, with the
    exploration bonus if ucb/thompson are on. So every stage leaves 2x headroom
    rather than exactly N: cut to N and the ranking is decoration, because the
    survivors are already the batch.

        [docking_score]              -> keep 2N        -> acquisition takes N
        [docking_score, cnn_score]   -> keep 4N, 2N    -> acquisition takes N
    """
    metrics = [_canon_metric(m) for m in rank_by]
    stages = []
    for i, metric in enumerate(metrics):
        factor = 2 ** (len(metrics) - i)
        stages.append({"metric": metric, "keep": want * factor})
    return stages


def _wrapper_command(engine: str, block: dict) -> str:
    """The oracle command for an engine block, so nobody types a wrapper call."""
    if engine not in ("vsw", "glide"):
        return ""
    dock_jobs = _num(block.get("docking_jobs", 0)) or 0
    prep_jobs = _num(block.get("ligprep_jobs", 0)) or dock_jobs
    cmd = f"bash {engine}_dock.sh {{batch}} {{receptor}} {{out}}"
    if dock_jobs:
        cmd += f" {dock_jobs} {prep_jobs}"
    if block.get("constraint"):
        names = block.get("constraints")
        listed = ",".join(str(n) for n in names) if isinstance(names, list) else ""
        require = str(block.get("require", "ALL") or "ALL")
        # "auto" is resolved by the wrapper from the grid's own .cons file.
        cmd += f' "{listed or "auto"}" {require}'
    return cmd


def to_v2(flat: dict) -> dict:
    """The flat config the desktop builds -> the stage-structured file."""
    out: dict[str, Any] = {}
    for key in _TOP:
        if key in flat:
            out[key] = flat[key]

    for flat_key, (path, stage_key) in _MAP.items():
        if flat_key not in flat:
            continue
        _plant(out, path, stage_key or flat_key, flat[flat_key])

    # the inverted one
    if "seed_include_docked" in flat:
        _plant(out, _SEED, "seed_include_need_dock",
               not bool(flat["seed_include_docked"]))
    # rescore as a block
    rescore = str(flat.get("rescore", "none") or "none")
    _plant(out, _RESCORE, "enabled", rescore != "none")
    if rescore != "none":
        _plant(out, _RESCORE, "engine", rescore)
    # the funnel, back as rank_by. Bare metric names when the keeps are exactly
    # the canonical ladder (the readable form, and what `generate` writes);
    # otherwise the explicit mappings, so nothing a user tuned is lost.
    funnel = flat.get("predict_filter") or []
    if funnel:
        want = int(flat.get("batch_size") or 0)
        names = [s["metric"] for s in funnel]
        canonical = _rank_by_filter(names, want) if want else []
        _plant(out, _DOCK, "rank_by",
               names if canonical == funnel
               else [{"metric": s["metric"], "keep": s["keep"]} for s in funnel])
    for key, name in (("predict_size_per_round", "predict_size_per_round"),
                      ("fetch_method_from_db", "fetch_method_from_db")):
        if key in flat:
            _plant(out, _ML, name, flat[key])
    final_filter = flat.get("final_filter") or []
    if final_filter:
        _plant(out, _FINAL_DOCK, "keep_top_ratio", final_filter[0]["keep"])
        if len(final_filter) > 1:
            _plant(out, _FINAL_RESCORE, "enabled", True)
            _plant(out, _FINAL_RESCORE, "keep_top_ratio", final_filter[1]["keep"])
            _plant(out, _FINAL_RESCORE, "metrics", [final_filter[1]["metric"]])

    # Anything this module does not place stays at the top level rather than
    # being dropped. from_v2 reads top-level keys verbatim, so a key nobody has
    # taught the translator about still survives a round trip — silently losing
    # one would mean a config that ran differently after being re-saved.
    handled = set(_TOP) | set(_MAP) | {
        "seed_include_docked", "rescore", "predict_filter", "final_filter",
        "predict_size_per_round", "fetch_method_from_db", SCHEMA_KEY,
    }
    for key, value in flat.items():
        if key not in handled:
            out[key] = value
    return out
