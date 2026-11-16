"""Configuration for AlchemFold virtual screening (sharded, HPC, ranked).

Screening runs the same docking engines (Boltz-2 / Chai-1 / DiffDock / GNINA) over a
large ligand library: combine one or more library files, split them into shards,
dock each shard as an independent SLURM array task (across GPUs/CPUs/nodes), then
rank all results and keep the top hits.

This config is a superset of the single-run docking config plus:
  * ``ligand_files``   — one or more library files (CSV / .smi / .cxsmiles,
                          plain or .bz2/.gz). ``ligand_file`` (singular) also works.
  * sharding           — ``n_shards`` or ``shard_size``.
  * ``[slurm]``        — resources for the docking array + ranking job.
  * ``[ranking]``      — metric, top_k, order, output.

Import-light (no engine/model needed): used for generate/stage/rank wiring.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from alchemfold.utils._config import _deep_merge, _load_yaml, _resolve, _to_namespace
from alchemfold.dock_config import DEFAULTS as _DOCK_DEFAULTS

# Source ligand catalogs the screen can target (DB build is handled elsewhere).
# "custom" = use exactly the ligand_files you give (browse in the desktop).
SUPPORTED_LIBRARIES = ("zinc20", "enamine_real", "custom")

# Established on-disk catalogs under <ChemFlow root>/screen_db/ (same layout the
# active-learning workflow uses).
LIBRARY_GLOBS = {
    "enamine_real": "screen_db/enamine_real/*.cxsmiles.bz2",
    "zinc20": "screen_db/zinc20/*.smi",
}
# Compressed catalogs bigger than this are billions of ligands: refuse to load
# them whole and require max_ligands (a sampled subset).
CATALOG_SIZE_LIMIT = 500 * 1024 * 1024


def _screen_db_roots() -> list[Path]:
    import os

    roots: list[Path] = []
    env = os.environ.get("CHEMFLOW_SCREEN_DB", "").strip()
    if env:
        roots.append(Path(env).expanduser().parent)
    here = Path(__file__).resolve()
    roots += list(here.parents)
    roots.append(Path.cwd())
    roots += list(Path.cwd().parents)
    return roots


def find_library_files(library: str) -> list[str]:
    """Resolve an established catalog name to its files under ``screen_db/``."""
    pattern = LIBRARY_GLOBS.get(str(library))
    if not pattern:
        return []
    for root in _screen_db_roots():
        hits = sorted(root.glob(pattern))
        if hits:
            return [str(p) for p in hits]
    return []


# Screening defaults = docking defaults + screening-specific sections.
DEFAULTS: dict[str, Any] = copy.deepcopy(_DOCK_DEFAULTS)
DEFAULTS.update(
    {
        "screen_out": "screen_output",
        # Job name: ALL outputs (split library shards, SLURM scripts, poses, results,
        # ranking) go to <workdir>/<jobname>/. Empty => directly into <workdir>.
        "jobname": "",
        # After ranking, delete intermediates (split library, shard work folders) when
        # every ligand finished OK. Keeps poses/, results/, ranking.csv, screen.yaml.
        "cleanup": True,
        # Source library catalog for the screen: "zinc20" | "enamine_real" | "custom".
        # With an empty ligand_files, the catalog's files are taken from screen_db/.
        "library": "zinc20",
        "ligand_files": [],        # list of library files; ligand_file also accepted
        # Subset of a (huge) catalog to actually dock. 0 = all ligands.
        "max_ligands": 0,
        "sample": "random",        # random (reservoir; decompresses everything) | head (first N, instant)
        "sample_seed": 1,
        # Sharding: set exactly one. n_shards splits into that many subsets;
        # shard_size caps ligands per shard. If neither is set, one shard.
        "n_shards": 0,
        "shard_size": 0,
        "slurm": {
            "partition": "gpu",
            "rank_partition": "",   # CPU partition for the ranking job ("" = cluster default)
            "account": "",
            "nodes": 1,
            "gpus_per_task": 1,     # 0 => CPU-only tasks
            "gpu_type": "",         # e.g. a100 -> --gres=gpu:a100:N
            "cpus_per_task": 8,
            "mem": "32G",
            "time": "24:00:00",
            "conda_env": "chemflow",
        },
        "ranking": {
            "metric": "auto",       # auto | confidence | affinity | ptm | iptm | plddt
            "top_k": 100,
            "order": "auto",        # auto | asc | desc (auto picks per metric)
            "output": "ranking.csv",
        },
    }
)


def load_config(path: str | Path) -> SimpleNamespace:
    """Load a screening YAML, merged over the defaults; resolve library paths.

    ``workdir: "."`` (default) means the current working directory, so shards,
    the SLURM array/ranking jobs and results are written where the command is
    run rather than in the config/code directory. Library/input files still
    resolve relative to the config file.
    """
    import os

    config_path = Path(path).expanduser().resolve()
    conf = _to_namespace(_deep_merge(DEFAULTS, _load_yaml(config_path)))

    base_dir = config_path.parent
    workdir = getattr(conf, "workdir", ".")
    conf.workdir = os.getcwd() if (not workdir or str(workdir) == ".") else _resolve(base_dir, workdir)
    jobname = str(getattr(conf, "jobname", "") or "").strip()
    if jobname:
        parent = config_path.parent
        in_job_folder = parent.name == jobname and (
            not workdir or str(workdir) == "." or Path(conf.workdir).resolve() == parent.parent)
        # A config that already lives in <workdir>/<jobname>/ means that folder IS the
        # job folder (don't nest <jobname>/<jobname>).
        conf.workdir = str(parent if in_job_folder else Path(conf.workdir) / jobname)

    for key in ("receptor_pdb", "diffdock_model_dir", "diffdock_config", "diffdock_dir",
                "gnina_binary", "gnina_input_poses", "gnina_autobox_ligand",
                "gnina_flexdist_ligand", "gnina_cnn_model", "gnina_cnn_weights"):
        value = getattr(conf, key, None)
        if value:
            setattr(conf, key, _resolve(base_dir, value))

    # Normalize library inputs to an absolute list (globs expanded).
    import glob as _glob

    files: list[str] = []
    single = getattr(conf, "ligand_file", None)
    raw_items = ([single] if single else []) + list(getattr(conf, "ligand_files", []) or [])
    for item in raw_items:
        resolved = _resolve(base_dir, item)
        if any(ch in str(resolved) for ch in "*?["):
            files.extend(sorted(_glob.glob(str(resolved))))
        else:
            files.append(resolved)
    if not files:
        # Nothing browsed/listed: use the chosen established catalog (screen_db/).
        files = find_library_files(str(getattr(conf, "library", "")))
    conf.ligand_files = files
    conf.ligand_file = None

    for protein in getattr(conf, "proteins", []) or []:
        msa = getattr(protein, "msa", None)
        if msa and str(msa) not in {"empty", "server"}:
            protein.msa = _resolve(base_dir, msa)
    # Receptor templates resolve relative to the config, like every other input file.
    for template in getattr(conf, "templates", []) or []:
        cif = getattr(template, "cif", None)
        if cif:
            template.cif = _resolve(base_dir, cif)
    return conf


def validate_config(conf: SimpleNamespace) -> None:
    """Validate a screening configuration (no engine/model needed)."""
    from alchemfold.dock_config import SUPPORTED_ENGINES

    engine = str(getattr(conf, "engine", "boltz"))
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"engine must be one of {sorted(SUPPORTED_ENGINES)}")

    library = str(getattr(conf, "library", "zinc20"))
    if library not in SUPPORTED_LIBRARIES:
        raise ValueError(f"library must be one of {sorted(SUPPORTED_LIBRARIES)}")

    if engine in ("diffdock", "gnina"):
        rp = getattr(conf, "receptor_pdb", None)
        if not rp or not Path(rp).is_file():
            raise ValueError(f"engine: {engine} needs 'receptor_pdb' (an existing receptor "
                             f"structure file; got {rp!r})")
        slurm_ = getattr(conf, "slurm", None)
        if slurm_ is not None and int(getattr(slurm_, "gpus_per_task", 1)) > 1:
            raise ValueError(f"{engine} uses 1 GPU per shard — set slurm.gpus_per_task: 1 and "
                             "use more shards (n_shards) for parallelism")
    elif not (getattr(conf, "proteins", []) or []):
        raise ValueError("screening requires at least one receptor (protein) chain")

    files = getattr(conf, "ligand_files", []) or []
    if not files:
        lib = str(getattr(conf, "library", ""))
        hint = (f" (no files found for library '{lib}' under screen_db/; set "
                "CHEMFLOW_SCREEN_DB or list ligand_files)") if lib in LIBRARY_GLOBS else ""
        raise ValueError("screening requires 'ligand_files' (or 'ligand_file')" + hint)
    for path in files:
        if not Path(path).is_file():
            raise ValueError(f"ligand library file not found: {path}")

    if bool(getattr(conf, "predict_affinity", False)) and engine != "boltz":
        raise ValueError("predict_affinity is only available with engine: boltz (Boltz-2)")
    if engine not in ("diffdock", "gnina"):
        from alchemfold.dock_config import _validate_constraints, _validate_templates
        from alchemfold.dock_run import _screen_chain_id

        # Each library ligand is added as chain `_screen_chain_id`, so constraints may
        # refer to it (e.g. "L:1"); validate against a copy that has that chain.
        with_lig = SimpleNamespace(**vars(conf))
        with_lig.ligands = [SimpleNamespace(id=_screen_chain_id(conf))]
        _validate_templates(with_lig)      # receptor templates (Boltz-2 only)
        _validate_constraints(with_lig)    # contact / bond restraints (Boltz-2 only)
    jobname = str(getattr(conf, "jobname", "") or "").strip()
    if jobname and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", jobname):
        raise ValueError("jobname may contain only letters, digits, '.', '_' and '-' "
                         f"(got {jobname!r})")
    if int(getattr(conf, "max_ligands", 0) or 0) < 0:
        raise ValueError("max_ligands must be >= 0")
    if str(getattr(conf, "sample", "random")) not in {"random", "head"}:
        raise ValueError("sample must be random | head")
    total = sum(Path(p).stat().st_size for p in files)
    if total > CATALOG_SIZE_LIMIT and int(getattr(conf, "max_ligands", 0) or 0) < 1:
        raise ValueError(
            f"the selected library files total {total / 1e9:.1f} GB (billions of ligands) — "
            "set max_ligands (e.g. 10000) to dock a sampled subset, or use "
            "`chemflow active-learn` to screen the full catalog")

    if int(getattr(conf, "n_shards", 0)) < 0 or int(getattr(conf, "shard_size", 0)) < 0:
        raise ValueError("n_shards and shard_size must be >= 0")

    ranking = getattr(conf, "ranking", None)
    if ranking is None or int(getattr(ranking, "top_k", 0)) < 1:
        raise ValueError("ranking.top_k must be >= 1")
    if str(getattr(ranking, "order", "auto")) not in {"auto", "asc", "desc"}:
        raise ValueError("ranking.order must be auto | asc | desc")

    slurm = getattr(conf, "slurm", None)
    if slurm is None:
        raise ValueError("screening requires a [slurm] section")
    if int(getattr(slurm, "gpus_per_task", 1)) < 0 or int(getattr(slurm, "cpus_per_task", 1)) < 1:
        raise ValueError("slurm.gpus_per_task >= 0 and slurm.cpus_per_task >= 1")


def write_stage_runner(config_path: str | Path, task_directory: str | Path) -> tuple[Path, Path]:
    """Write a runner that stages the screen (shards + SLURM array + ranking)."""
    import shlex
    import sys

    config_path = Path(config_path).expanduser().resolve()
    task = Path(task_directory).expanduser().resolve()
    task.mkdir(parents=True, exist_ok=True)
    runner = task / "run_screen_stage.sh"
    runner.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'CONFIG="${1:?Usage: $0 screen.yaml}"\n'
        f"exec {shlex.quote(sys.executable)} -m alchemfold.screen --config \"$CONFIG\"\n",
        encoding="utf-8",
    )
    runner.chmod(runner.stat().st_mode | 0o100)
    return runner, config_path


def _gnina_screen_block(*, mode, exhaustiveness, num_modes, cnn_scoring, cnn, scoring,
                        autobox_ligand, autobox_add, pose_sort_order,
                        whole_receptor: bool, no_gpu: bool, binary) -> str:
    """GNINA settings for a generated SCREENING config (engine: gnina).

    Screening defaults differ from single-ligand docking: fewer reported poses (only the
    best one is kept per compound anyway) and ``CNNaffinity`` ordering, which is what
    ranks compounds against each other rather than ranking poses of one compound.
    """
    lines = ["# --- GNINA: CNN-scored docking in a box -------------------------\n"]
    if binary:
        lines.append(f'gnina_binary: "{binary}"\n')
    else:
        lines.append("# gnina_binary: \"/path/to/gnina\"      # auto-detected from "
                     "`chemflow gnina-env install`\n")
    lines.append(f'gnina_mode: "{mode or "dock"}"                    # dock | minimize | score\n')
    lines.append("# The box: a pocket block above, or one of these —\n")
    if autobox_ligand:
        lines.append(f'gnina_autobox_ligand: "{autobox_ligand}"   # reference ligand marking the site\n')
    else:
        lines.append('# gnina_autobox_ligand: "crystal_ligand.sdf"  # box from a reference ligand\n')
    lines.append(f"gnina_autobox_add: {float(autobox_add) if autobox_add else 4.0:g}"
                 "                  # padding in Angstrom (GNINA default 4)\n")
    lines.append("# gnina_center: [12.5, -3.0, 20.1]\n# gnina_size: [20.0, 20.0, 20.0]\n")
    if whole_receptor:
        lines.append("gnina_whole_receptor: true            # blind docking over the whole receptor\n")
    lines.append(f"gnina_exhaustiveness: {int(exhaustiveness) if exhaustiveness else 8}"
                 "                # Monte-Carlo chains; 8 is a good screening default\n")
    lines.append(f"gnina_num_modes: {int(num_modes) if num_modes else 3}"
                 "                     # poses kept per ligand (only the best is scored)\n")
    if scoring and scoring != "default":
        lines.append(f'gnina_scoring: "{scoring}"\n')
    lines.append(f'gnina_cnn_scoring: "{cnn_scoring or "rescore"}"'
                 "            # none | rescore (default) | refinement (~10x slower) | all\n")
    if cnn:
        lines.append(f'gnina_cnn: "{cnn}"\n')
    else:
        lines.append('# gnina_cnn: "fast"                   # a faster CNN for very large libraries\n')
    lines.append(f'gnina_pose_sort_order: "{pose_sort_order or "CNNaffinity"}"'
                 "    # ranks COMPOUNDS (not just poses) in a screen\n")
    if no_gpu:
        lines.append("gnina_no_gpu: true                    # CPU only\n")
    return "".join(lines)


def default_yaml_text(
    *,
    engine: str = "boltz",
    library: str = "zinc20",
    protein_id: str = "A",
    sequence: str = "PUT_YOUR_PROTEIN_SEQUENCE_HERE",
    proteins: list | None = None,
    ligand_files: list | None = None,
    max_ligands: int = 0,
    sample: str = "random",
    n_shards: int = 0,
    shard_size: int = 1000,
    slurm: dict | None = None,
    jobname: str = "",
    cleanup: bool = True,
    predict_affinity: bool = False,
    no_kernels: bool = False,
    boltz_command: str | None = None,
    chai_command: str | None = None,
    rank_metric: str = "auto",
    receptor_pdb: str | None = None,
    diffdock_samples: int = 10,
    diffdock_steps: int = 20,
    diffdock_trajectory: bool = False,
    diffdock_batch_size: int | None = None,
    gnina_mode: str = "dock",
    # Accepted for signature parity with the single-run docking generator; a SCREEN
    # always docks a library, so there are no pre-existing poses to rescore and no
    # complex to split.
    gnina_input_poses: str | None = None,
    gnina_complex_pdb: str | None = None,
    gnina_ligand_resname: str | None = None,
    gnina_ligand_chain: str | None = None,
    gnina_ligand_template_smiles: str | None = None,
    gnina_keep_waters: bool = False,
    gnina_exhaustiveness: int | None = None,
    gnina_num_modes: int | None = None,
    gnina_cnn_scoring: str | None = None,
    gnina_cnn: str | None = None,
    gnina_scoring: str | None = None,
    gnina_autobox_ligand: str | None = None,
    gnina_autobox_add: float | None = None,
    gnina_pose_sort_order: str | None = None,
    gnina_whole_receptor: bool = False,
    gnina_no_gpu: bool = False,
    gnina_binary: str | None = None,
    templates: list | None = None,
    constraints: list | None = None,
    pocket_contacts: list | None = None,
    pocket_max_distance: float = 6.0,
    pocket_force: bool = False,
    diffusion_samples: int = 1,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
) -> str:
    """Return a commented example screening config."""
    sl = {"partition": "gpu", "account": "", "nodes": 1, "gpus_per_task": 1,
          "gpu_type": "", "cpus_per_task": 8, "mem": "32G", "time": "24:00:00",
          "conda_env": "chemflow"}
    sl.update({k: v for k, v in (slurm or {}).items() if v is not None})
    if ligand_files:
        files_block = "ligand_files:                   # browsed / listed library files\n" + "".join(
            f'  - "{f}"\n' for f in ligand_files)
    elif library in LIBRARY_GLOBS:
        files_block = (
            "# ligand_files left empty => the '" + library + "' catalog under screen_db/ is used\n"
            "# (" + LIBRARY_GLOBS[library] + "). List files (globs ok) to override.\n"
            "ligand_files: []\n")
    else:
        files_block = (
            "ligand_files:                   # one or more libraries (CSV/.smi/.cxsmiles, .bz2/.gz)\n"
            '  - "library_part1.cxsmiles.bz2"\n')
    from alchemfold.dock_config import _format_proteins_block
    proteins_block = _format_proteins_block(proteins or [(protein_id, sequence)])
    # Receptor steering (Boltz/Chai): template, contact/bond constraints, pocket. Applied to
    # EVERY shard, so the whole library is docked into the same conformation.
    from alchemfold.dock_config import (
        _format_constraints_block, _format_templates_block, _parse_pocket_contacts)

    steering_block = ""
    if engine != "diffdock":
        # Templates and bond/contact constraints are Boltz-2 features; the pocket block
        # also applies to GNINA, where its contacts become the docking BOX.
        if engine != "gnina":
            if templates:
                steering_block += _format_templates_block(templates)
            if constraints:
                steering_block += _format_constraints_block(constraints)
        parsed = _parse_pocket_contacts(pocket_contacts, protein_id)
        if parsed:
            header = ("pocket:                         # binding-site residues -> the GNINA "
                      "search box\n" if engine == "gnina" else
                      "pocket:                         # binding-site constraint "
                      "(binder = each library ligand)\n")
            steering_block += (
                header
                + f"  max_distance: {float(pocket_max_distance):g}\n"
                + f"  force: {'true' if pocket_force else 'false'}\n"
                + "  contacts:\n"
                + "".join(f"    - {{chain: {c}, residue: {r}}}\n" for c, r in parsed))
        if steering_block:
            steering_block += "\n"
    if engine == "diffdock":
        # DiffDock docks into a receptor STRUCTURE — no sequence needed.
        proteins_block = (
            f'receptor_pdb: "{receptor_pdb or "receptor.pdb"}"   # receptor structure all ligands are docked into\n'
            f"diffdock_samples: {int(diffdock_samples)}                # poses per ligand; the best by confidence is kept\n"
            f"diffdock_inference_steps: {int(diffdock_steps)}         # denoising (reverse-diffusion) steps\n"
            + (f"diffdock_batch_size: {int(diffdock_batch_size)}              # GPU batch over one ligand's poses (default 10); raise only if poses > 10\n"
               if diffdock_batch_size else
               "# diffdock_batch_size: 10             # GPU batch over one ligand's poses (default 10); only helps when poses > batch\n")
            + ("diffdock_trajectory: true             # also save each ligand's best-pose diffusion trajectory -> <job>/trajectories/<id>.pdb\n"
               if diffdock_trajectory else
               "# diffdock_trajectory: true           # save each ligand's best-pose diffusion trajectory (multi-frame PDB)\n") +
            "# DiffDock-L runs from its OWN env (chemflow diffdock-env install); auto-detected, or set:\n"
            '# diffdock_python: "/path/to/envs/diffdock/bin/python"\n'
            '# diffdock_dir: "/path/to/DiffDock"\n'
            "proteins:                       # unused by DiffDock (kept for config validation)\n"
            f'  - id: "{protein_id}"\n'
            '    sequence: ""\n'
        )
    elif engine == "gnina":
        # GNINA docks into a receptor STRUCTURE inside a BOX — no sequence needed.
        # The box comes from the pocket block above, or from one of the keys here.
        proteins_block = (
            f'receptor_pdb: "{receptor_pdb or "receptor.pdb"}"   # receptor structure all ligands are docked into\n'
            + _gnina_screen_block(
                mode=gnina_mode, exhaustiveness=gnina_exhaustiveness,
                num_modes=gnina_num_modes, cnn_scoring=gnina_cnn_scoring, cnn=gnina_cnn,
                scoring=gnina_scoring, autobox_ligand=gnina_autobox_ligand,
                autobox_add=gnina_autobox_add, pose_sort_order=gnina_pose_sort_order,
                whole_receptor=gnina_whole_receptor, no_gpu=gnina_no_gpu,
                binary=gnina_binary)
            + "proteins:                       # unused by GNINA (kept for config validation)\n"
            f'  - id: "{protein_id}"\n'
            '    sequence: ""\n'
        )
    # Only the chosen engine's settings are written (same rule as the single-run
    # docking generator): a screen config that lists every engine's knobs invites
    # editing a field this run will ignore.
    _eng = str(engine).lower()
    _cofolding = _eng in ("boltz", "chai")
    _engine_block = ""
    if _cofolding:
        _engine_block = (
            (
                "predict_affinity: true          # Boltz-2 binding affinity (adds a model pass per ligand; "
                "affinity_binder is set per ligand automatically)\n"
                if predict_affinity else
                "predict_affinity: false         # Boltz-2 only; set true for affinity + binder probability\n"
            )
            + "use_msa_server: true\n"
            + f"diffusion_samples: {int(diffusion_samples)}\n"
            + f"recycling_steps: {int(recycling_steps)}\n"
        )
        if _eng == "boltz":
            _engine_block += (
                f"sampling_steps: {int(sampling_steps)}               # Boltz-2 only\n"
                + ("no_kernels: false               # Boltz-2 GPU kernels ON: needs the boltz env "
                   "(chemflow boltz-env install)\n"
                   if not no_kernels else
                   "no_kernels: true                # Boltz-2 pure-PyTorch path (works without "
                   "cuequivariance/trifast); false = use the kernels\n")
                + (f'boltz_command: "{boltz_command}"   # Boltz-2 from its own env\n'
                   if boltz_command else "")
            )
        elif _eng == "chai" and chai_command:
            _engine_block += f'chai_command: "{chai_command}"   # Chai-1 from its own env\n'

    return (
        "# ===================================================================\n"
        "# AlchemFold virtual screening: dock a ligand library in parallel on HPC,\n"
        "# then rank and keep the top hits.\n"
        "#   combine ligand_files -> split into shards -> SLURM array (1 task/shard)\n"
        "#   -> each task docks its shard with the chosen engine -> rank -> top_k.\n"
        "# Only this engine's settings are listed; regenerate to switch engines.\n"
        "# ===================================================================\n"
        "\n"
        f'engine: "{engine}"              # boltz | chai | diffdock | gnina\n'
        f'library: "{library}"           # source catalog: zinc20 | enamine_real | custom\n'
        f'jobname: "{jobname}"            # all outputs go to <workdir>/<jobname>/ (shards, scripts, poses, results)\n'
        f'cleanup: {"true" if cleanup else "false"}                  # after ranking, delete shards/ (split library, work folders) if all ligands finished\n'
        'screen_out: "screen_output"\n'
        "keep_raw: false                 # true = keep each shard's raw engine output (default: delete what finished OK)\n"
        + _engine_block
        + 'accelerator: "gpu"\n'
        + "seed: 1\n"
        + "\n"
        + proteins_block
        + steering_block
        + "\n"
        + files_block
        + "\n"
        "# Dock only a subset of a huge catalog (Enamine REAL is billions). 0 = all.\n"
        f"max_ligands: {int(max_ligands)}\n"
        f'sample: "{sample}"                # random (reservoir; slow on huge files) | head (first N)\n'
        "sample_seed: 1\n"
        "\n"
        "# Split the combined library. Set n_shards OR shard_size (not both).\n"
        "# n_shards = number of SLURM array tasks = GPUs running in parallel.\n"
        f"n_shards: {int(n_shards)}                     # e.g. 20 GPUs\n"
        f"shard_size: {int(shard_size)}                # ligands per shard (used when n_shards: 0)\n"
        "\n"
        "slurm:\n"
        f'  partition: "{sl["partition"]}"\n'
        f'  rank_partition: "{sl.get("rank_partition", "")}"      # CPU partition for the ranking job ("" = cluster default, e.g. norm)\n'
        f'  account: "{sl["account"]}"\n'
        f'  nodes: {int(sl["nodes"])}\n'
        f'  gpus_per_task: {int(sl["gpus_per_task"])}              # per shard; >1 => Boltz DDP; 0 => CPU-only\n'
        f'  gpu_type: "{sl["gpu_type"]}"                  # e.g. a100 -> --gres=gpu:a100:N\n'
        f'  cpus_per_task: {int(sl["cpus_per_task"])}\n'
        f'  mem: "{sl["mem"]}"\n'
        f'  time: "{sl["time"]}"\n'
        f'  conda_env: "{sl["conda_env"]}"           # env that can import alchemfold; '
        "the engine (boltz/chai/diffdock) comes from its OWN env\n"
        "\n"
        "ranking:\n"
        f'  metric: "{rank_metric}"                # auto | affinity_probability_binary | affinity_pred_value | confidence_score | confidence (DiffDock) | iptm | complex_plddt\n'
        "  top_k: 100\n"
        '  order: "auto"                 # auto | asc | desc\n'
        '  output: "ranking.csv"\n'
    )
