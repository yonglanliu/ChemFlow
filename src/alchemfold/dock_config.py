"""Shared configuration for AlchemFold docking (multi-engine).

One config drives any supported engine: the co-folding models Boltz-2 and Chai-1
(from sequence), DiffDock-L (blind diffusion docking into a structure) and GNINA
(CNN-scored search inside a box). The engine is selected with the ``engine``
field; engine-specific input files and commands are produced by
:mod:`alchemfold.engines`. Optionally a binding-site **pocket** constraint steers
the ligand into a known site — for GNINA that same block defines the search box.

Import-light (PyYAML only): the CLI / desktop / tests work without any model
installed; only ``run`` needs the chosen engine's package.
"""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from alchemfold.utils._config import _deep_merge, _load_yaml, _resolve, _to_namespace

SUPPORTED_ENGINES = {"boltz", "chai", "diffdock", "gnina"}
SUPPORTED_OUTPUT_FORMATS = {"pdb", "mmcif"}
SUPPORTED_ACCELERATORS = {"gpu", "cpu", "tpu"}

DEFAULTS: dict[str, Any] = {
    "engine": "boltz",            # boltz | chai | diffdock | gnina
    "workdir": ".",
    # Job name: ALL files of the run — config, engine inputs, SLURM/runner scripts, logs and
    # predictions (out_dir) — live in <workdir>/<jobname>/. Empty => directly in <workdir>.
    "jobname": "",
    "out_dir": "docking_output",
    "seed": 1,
    "use_msa_server": True,
    "accelerator": "gpu",         # gpu | cpu | tpu
    "devices": 1,
    "diffusion_samples": 1,       # boltz --diffusion_samples / chai --num-diffn-samples
    "recycling_steps": 3,         # boltz --recycling_steps / chai --num-trunk-recycles
    "sampling_steps": 200,        # boltz only
    "no_kernels": False,          # boltz only: kernels ON by default (needs the
                                  # boltz env from `chemflow boltz-env install`)
                                  # without the cuequivariance/trifast kernels (which
                                  # conflict with chai's torch<2.7). Set false in a
                                  # boltz-only env that has the kernels installed.
    "output_format": "pdb",       # boltz pdb|mmcif (chai writes mmCIF)
    "override": False,
    # Where the engines download model weights / CCD data. Default (None) uses
    # each engine's own default under $HOME (boltz: ~/.boltz, chai: ~/.cache),
    # which on HPC often hits the HOME disk quota. Point this at /data or scratch.
    # Env fallback: CHEMFLOW_MODEL_CACHE (or CHEMFLOW_BOLTZ_CACHE / BOLTZ_CACHE).
    "cache_dir": None,
    # --- Boltz-2 specific ---
    "boltz_command": "boltz",
    "predict_affinity": False,
    "affinity_binder": None,
    # --- Chai-1 specific ---
    "chai_command": "chai-lab",
    # --- DiffDock specific (diffusion docking into a receptor STRUCTURE) ---
    # DiffDock-L lives in its OWN env (chemflow diffdock-env install), not in alchemfold.
    # diffdock_command: null => "<diffdock env python> -m inference" run from diffdock_dir.
    "diffdock_command": None,
    "diffdock_python": None,       # interpreter of the diffdock env (auto-detected)
    "diffdock_dir": None,          # the cloned gcorso/DiffDock folder (auto-detected)
    "diffdock_trajectory": False,  # save the reverse-diffusion trajectory (multi-frame PDB per pose)
    "trajectories_dir": None,      # screens: one folder for all trajectories (default <workdir>/trajectories)
    "diffdock_batch_size": None,   # GPU batch over the poses of ONE ligand (DiffDock --batch_size, default 10); only helps when poses > batch
    "diffdock_dedupe_esm": True,   # embed the receptor once per run, not once per ligand (see diffdock/_shim.py)
    "diffdock_samples": None,      # poses per ligand (DiffDock --samples_per_complex); null => diffusion_samples if >1 else 10
    "diffdock_inference_steps": 20,
    "diffdock_model_dir": None,
    "diffdock_config": None,
    # --- GNINA specific (CNN-scored docking in a BOX; smina/Vina fork) ---
    # GNINA lives in its OWN env + a ~2 GB static binary (chemflow gnina-env install).
    # gnina_binary: null => auto-detected (recorded file, $CHEMFLOW_GNINA_BINARY, the
    # 'gnina' conda env, <ChemFlow root>/gnina, then PATH). Always point this at the
    # WRAPPER the installer writes, not at gnina.bin — the wrapper supplies cuDNN 9.
    "gnina_binary": None,
    "gnina_command": None,         # full override, e.g. "apptainer exec gnina.sif gnina"
    # dock = search in the box | minimize = relax existing poses | score = score as-is.
    # minimize/score are the cheap RESCORING modes: feed them poses from Boltz / Chai /
    # DiffDock (gnina_input_poses) to add a CNN opinion for seconds per pose.
    "gnina_mode": "dock",
    # Rescoring input — TWO shapes are accepted (see alchemfold.gnina.prep.split_complex):
    #   1. "complex": ONE PDB holding receptor + ligand together. Name the ligand residue
    #      in gnina_ligand_resname and ChemFlow splits it into receptor.pdb + ligand.sdf.
    #      A PDB has no bond orders, so give gnina_ligand_template_smiles when you can —
    #      aromaticity and charges feed GNINA's atom typing and its CNN.
    #   2. "pv": receptor_pdb + a separate ligand/pose file (gnina_input_poses), which may
    #      hold many poses. This is the pose-viewer shape most docking tools emit.
    # Left as "auto", the mode is inferred: complex when gnina_ligand_resname is set.
    "gnina_input_mode": "auto",     # auto | complex | pv
    "gnina_complex_pdb": None,      # the receptor+ligand PDB (mode complex)
    "gnina_ligand_resname": None,   # e.g. "LIG", "8HW" (mode complex)
    "gnina_ligand_chain": None,     # optional, when the resname occurs in several chains
    "gnina_ligand_template_smiles": None,  # restores bond orders lost by the PDB format
    "gnina_keep_waters": False,     # keep HOH in the receptor half of a split complex
    "gnina_input_poses": None,      # 3D pose file to rescore (mode pv)
    "gnina_output_name": "gnina_poses.sdf",   # output file inside out_dir
    # --- the binding box (dock mode). Priority: center+size > autobox_ligand >
    #     the shared `pocket` block's contacts > whole receptor. ---
    "gnina_autobox_ligand": None,  # reference/crystal ligand file defining the site
    "gnina_autobox_add": 4.0,      # padding in A around that reference (GNINA default 4)
    "gnina_autobox_extend": True,  # grow the box so the ligand can rotate (GNINA default on)
    "gnina_center": None,          # [x, y, z] explicit box centre
    "gnina_size": None,            # [x, y, z] (or one number for a cube) in Angstrom
    "gnina_whole_receptor": False, # blind docking over the entire receptor (slow, less accurate)
    # --- search ---
    "gnina_exhaustiveness": 8,     # Monte-Carlo chains (GNINA default 8; 16-32 is more thorough)
    "gnina_num_modes": 9,          # poses reported per ligand
    "gnina_min_rmsd_filter": None, # drop poses within this RMSD of a better one (default 1)
    "gnina_energy_range": None,    # keep poses within this kcal/mol of the best
    "gnina_num_mc_steps": None,    # override the Monte-Carlo steps per chain
    "gnina_local_only": False,     # local optimisation only, no global search
    "gnina_minimize_iters": None,  # iterations for gnina_mode: minimize
    "gnina_scoring": "default",    # default(vina) | vinardo | ad4_scoring | dkoes_scoring | ...
    "gnina_seed": None,            # null => reuse the top-level `seed`
    "gnina_cpu": None,             # CPU threads (null = GNINA decides)
    # --- CNN scoring (what makes GNINA more than smina) ---
    # none      : empirical scoring only — fastest, plain Vina/Vinardo
    # rescore   : the CNN re-ranks the final poses (GNINA default; best speed/accuracy)
    # refinement: the CNN also minimises poses after the search (~10x slower)
    # metrorescore / metrorefine : the above plus Metropolis sampling
    # all       : the CNN scores the whole search (~1000x slower; not recommended)
    "gnina_cnn_scoring": "rescore",
    "gnina_cnn": None,             # built-in model/ensemble name; null = GNINA 1.3 default
                                   # ensemble. "fast" for big screens, "default1.0" for the
                                   # GNINA 1.0 ensemble.
    "gnina_cnn_model": None,       # custom trained model file
    "gnina_cnn_weights": None,     # custom weights file
    "gnina_cnn_rotation": None,    # average the CNN over N rotations (slower, steadier)
    "gnina_cnn_verbose": False,
    # CNNscore | CNNaffinity | Energy. This sorts the pose pool BEFORE the redundancy
    # filter and num_modes cutoff, so it changes which poses survive. For ranking
    # COMPOUNDS in a screen, CNNaffinity is usually what you want.
    "gnina_pose_sort_order": None,
    # --- flexible side chains ---
    "gnina_flexres": None,         # "A:123,A:145" — residues to treat as flexible
    "gnina_flexdist": None,        # flexible within this distance of the reference ligand
    "gnina_flexdist_ligand": None, # that reference (defaults to gnina_autobox_ligand)
    "gnina_out_flex": None,        # write the flexible-residue poses here
    # --- covalent docking (GNINA 1.3+) ---
    "gnina_covalent_rec_atom": None,          # "chain:resid:atomname", e.g. "A:337:OG"
    "gnina_covalent_lig_atom_pattern": None,  # SMARTS for the ligand's attachment atom
    "gnina_covalent_lig_atom_position": None,
    "gnina_covalent_optimize_lig": False,
    # --- hardware / misc ---
    "gnina_no_gpu": False,         # force CPU (also implied by accelerator: cpu)
    "gnina_device": None,          # CUDA device index
    "gnina_addh": True,            # let Open Babel add hydrogens (GNINA default on)
    "gnina_log": None,             # GNINA's own log file
    "gnina_atom_terms": False,     # write per-atom interaction terms
    "gnina_extra_args": "",        # appended verbatim — escape hatch for unmodelled flags
    # Receptor structure for DiffDock and GNINA (boltz/chai are sequence-based and
    # ignore this; DiffDock docks into this PDB, or folds the sequence with ESMFold if
    # no PDB is given; GNINA REQUIRES it).
    "receptor_pdb": None,
    # --- inputs ---
    "proteins": [],               # [{id, sequence, [msa]}]
    "ligands": [],                # [{id, smiles|ccd}] — components of ONE complex
    # Screen a ligand library from a file instead of inline ligands: one docking
    # run per entry, output under <workdir>/ligands/<id>/. CSV (needs a 'smiles'
    # column, optional 'name'/'id'), a .smi file ("SMILES [name]" per line), or a
    # .cxsmiles file (CXSMILES + id, e.g. Enamine REAL). Plain or .bz2/.gz.
    "ligand_file": None,
    "ligand_file_format": "auto",  # auto | csv | smiles | cxsmiles
    # Boltz library screening runs batched (one boltz call, one MSA) and writes
    # ALL poses into poses_dir and ALL scores into results_csv (no per-ligand
    # folders). Defaults: <workdir>/poses and <workdir>/results.csv.
    "poses_dir": None,
    "results_csv": None,
    "keep_raw": False,             # keep Boltz raw output + input YAMLs
    # --- optional binding-site pocket constraint ---
    # pocket:
    #   binder: L
    #   max_distance: 6.0
    #   force: false        # true = steering potential, not just a soft feature
    #   contacts: [{chain: A, residue: 123}, {chain: A, residue: 145}]
    "pocket": None,
    # --- other Boltz constraints, passed through in Boltz's own shape ---
    # constraints:
    #   - bond:                       # explicit covalent bond (e.g. a covalent ligand)
    #       atom1: [A, 123, SG]       # [chain, residue index, atom name]
    #       atom2: [L, 1, C12]
    #   - contact:                    # pairwise distance restraint
    #       token1: [A, 123]          # [chain, residue index] or [chain, atom name]
    #       token2: [L, 1]
    #       max_distance: 5.0
    #       force: false
    "constraints": [],
    # --- optional structural templates (Boltz-2 only; PROTEIN chains only) ---
    # Bias the receptor towards a known conformation (e.g. an activated/open
    # state the model would not otherwise sample). The ligand is never
    # templated, so its pose is still predicted.
    # templates:
    #   - cif: 7lpe.cif        # .cif or .pdb (a PDB is auto-converted to a Boltz-safe CIF)
    #     keep_chains: [A]     # optional: protein chains of the file to keep (default: all)
    #     sequence_from_template: true  # optional: take the protein sequence from the file
    #     chain_id: [A, B]     # chains of THIS config to template (default: best match)
    #     template_id: [A, B]  # matching chains inside the file (default: best match)
    #     force: true          # steering potential during diffusion, not just an input feature
    #     threshold: 2.0       # max backbone deviation in Angstrom; REQUIRED with force
    "templates": [],
}


def load_config(path: str | Path) -> SimpleNamespace:
    """Load a docking YAML, merged over the defaults; resolve paths.

    ``workdir: "."`` (the default) means the **current working directory** — all
    outputs (``out_dir``, SLURM script, per-ligand folders) are written there, so
    running from a project directory keeps results out of the code/config dir.
    Input files (ligands, receptor, MSAs) still resolve relative to the config.
    """
    import os

    config_path = Path(path).expanduser().resolve()
    conf = _to_namespace(_deep_merge(DEFAULTS, _load_yaml(config_path)))

    base_dir = config_path.parent
    workdir = getattr(conf, "workdir", ".")
    if not workdir or str(workdir) == ".":
        conf.workdir = os.getcwd()
    else:
        conf.workdir = _resolve(base_dir, workdir)
    jobname = str(getattr(conf, "jobname", "") or "").strip()
    if jobname:
        # A config that already lives in <workdir>/<jobname>/ means that folder IS the job folder
        # (no <jobname>/<jobname> nesting); otherwise the job folder is <workdir>/<jobname>.
        in_job_folder = base_dir.name == jobname and (
            not workdir or str(workdir) == "." or Path(conf.workdir).resolve() == base_dir.parent)
        conf.workdir = str(base_dir if in_job_folder else Path(conf.workdir) / jobname)

    for key in ("receptor_pdb", "diffdock_model_dir", "diffdock_config", "ligand_file",
                "diffdock_dir", "diffdock_python",
                "gnina_binary", "gnina_input_poses", "gnina_autobox_ligand",
                "gnina_complex_pdb",
                "gnina_flexdist_ligand", "gnina_cnn_model", "gnina_cnn_weights",
                "gnina_out_flex", "gnina_log"):
        value = getattr(conf, key, None)
        if value:
            setattr(conf, key, _resolve(base_dir, value))

    # Model/CCD cache: expand ~ and make absolute (relative to cwd), so the engine
    # downloads weights where there is room rather than under $HOME. If unset,
    # fall back to a /data (or scratch) location — never the HOME quota.
    cache = getattr(conf, "cache_dir", None) or default_cache_dir()
    if cache:
        conf.cache_dir = str(Path(cache).expanduser().absolute())
    for protein in getattr(conf, "proteins", []) or []:
        msa = getattr(protein, "msa", None)
        if msa and str(msa) not in {"empty", "server"}:
            protein.msa = _resolve(base_dir, msa)
    # Template structures resolve relative to the config, like every other input
    # file — the staged job runs from a different cwd.
    for template in getattr(conf, "templates", []) or []:
        cif = getattr(template, "cif", None)
        if cif:
            template.cif = _resolve(base_dir, cif)
    if getattr(conf, "templates", None):
        # Optionally take the input sequence from the template, then warn if the input
        # and template are still different constructs (the usual reason a template
        # is ignored). Best effort: never block loading the config.
        try:
            from alchemfold.boltz.template_prep import (
                apply_template_sequences, check_sequence_match)

            apply_template_sequences(conf)
            check_sequence_match(conf)
        except Exception as exc:
            print(f"WARNING: template sequence check skipped: {exc}")
    return conf


def default_cache_dir() -> str | None:
    """A non-HOME default for model/CCD weight downloads.

    HPC HOME directories have small disk quotas, so weights must not land under
    ``~``. Resolution order: ``CHEMFLOW_MODEL_CACHE`` / ``CHEMFLOW_BOLTZ_CACHE``
    / ``BOLTZ_CACHE`` env vars, then ``<base>/<user>/.alchemfold_cache`` for the
    first existing ``base`` in ``/data``, ``/scratch``, ``/gpfs/data``,
    ``/vf/users``. Returns None only if none of those exist (e.g. a laptop),
    letting the engine use its own default.
    """
    import getpass
    import os

    for var in ("CHEMFLOW_MODEL_CACHE", "CHEMFLOW_BOLTZ_CACHE", "BOLTZ_CACHE"):
        value = os.environ.get(var)
        if value:
            return str(Path(value).expanduser())
    try:
        user = os.environ.get("USER") or getpass.getuser()
    except Exception:
        user = None
    if user:
        for base in ("/data", "/scratch", "/gpfs/data", "/vf/users"):
            candidate = Path(base) / user
            if candidate.is_dir():
                return str(candidate / ".alchemfold_cache")
    return None


def _chain_ids(conf) -> set[str]:
    ids = {str(p.id).strip() for p in (getattr(conf, "proteins", []) or [])}
    ids |= {str(l.id).strip() for l in (getattr(conf, "ligands", []) or [])}
    return ids


def _sanitize_id(name: str, fallback: str) -> str:
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(name).strip())
    cleaned = cleaned.strip("_")
    return cleaned or fallback


def _read_library_text(path: Path) -> str:
    """Read a (optionally bz2/gz-compressed) ligand file as text."""
    name = path.name.lower()
    if name.endswith(".bz2"):
        import bz2

        return bz2.open(path, "rt", encoding="utf-8").read()
    if name.endswith(".gz"):
        import gzip

        return gzip.open(path, "rt", encoding="utf-8").read()
    return path.read_text(encoding="utf-8")


def _inner_suffix(path: Path) -> str:
    """Suffix ignoring a trailing .bz2/.gz, lowercased (e.g. '.cxsmiles')."""
    name = path.name.lower()
    for comp in (".bz2", ".gz"):
        if name.endswith(comp):
            name = name[: -len(comp)]
            break
    return Path(name).suffix


def _split_smiles_line(line: str, cxsmiles: bool) -> tuple[str, str]:
    """Return (smiles, id) for one SMILES/CXSMILES line.

    Tab-separated files use the first field as SMILES and the second as the id.
    Otherwise the last whitespace token is the id, EXCEPT a trailing CXSMILES
    extension block ``|...|``, which stays part of the SMILES.
    """
    if "\t" in line:
        fields = line.split("\t")
        return fields[0].strip(), (fields[1].strip() if len(fields) > 1 else "")
    tokens = line.split()
    if len(tokens) == 1:
        return tokens[0], ""
    if cxsmiles:
        if tokens[-1].startswith("|"):  # trailing CX extension block, no id
            return line.strip(), ""
        return " ".join(tokens[:-1]), tokens[-1]
    return tokens[0], tokens[1]


def load_ligands_from_file(path: str | Path, fmt: str = "auto") -> list[dict]:
    """Parse a ligand library file into ``[{id, smiles}, ...]`` (deduped ids).

    Supports plain or ``.bz2`` / ``.gz`` compressed files:
      * CSV: a ``smiles``/``smi`` column (plus optional ``name``/``id``/``title``);
        with no header, column 0 = SMILES, column 1 = name.
      * SMILES (``.smi`` / ``.txt``): one ``SMILES [name]`` per line.
      * CXSMILES (``.cxsmiles``): ``SMILES[ |cx-extensions|] [id]``, tab- or
        space-separated (e.g. Enamine REAL). ``#`` comment lines are ignored.
      * SDF (``.sdf``): parsed with RDKit; each record's title (``_Name``) is the
        id and the molecule is canonicalized to SMILES. Needs ``rdkit`` installed
        (present in the ``alchemfold`` env).
    """
    path = Path(path)
    text = _read_library_text(path)
    fmt = str(fmt or "auto").lower()
    inner = _inner_suffix(path)
    if fmt == "auto":
        if inner == ".csv":
            fmt = "csv"
        elif inner == ".cxsmiles":
            fmt = "cxsmiles"
        elif inner == ".sdf":
            fmt = "sdf"
        else:
            fmt = "smiles"

    parsed: list[dict] = []
    if fmt == "sdf":
        import io as _io

        try:
            from rdkit import Chem  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ValueError(
                "reading an .sdf ligand file needs RDKit; install it in the "
                "'alchemfold' env (conda install -c conda-forge rdkit)"
            ) from exc
        supplier = Chem.ForwardSDMolSupplier(_io.BytesIO(text.encode("utf-8")))
        for n, mol in enumerate(supplier, start=1):
            if mol is None:
                continue
            raw_name = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            if "\t" in raw_name:          # '|&1:2,4,r|<TAB>Z361...' from a CXSMILES-built sdf
                raw_name = raw_name.rpartition("\t")[2].strip()
            smiles = Chem.MolToSmiles(mol)
            if not smiles:
                continue
            # Carry the SD data fields through: an engine that writes a results CSV
            # (GNINA) adds them as columns, so docking/Glide scores survive the run.
            try:
                props = mol.GetPropsAsDict(includePrivate=False, includeComputed=False)
            except Exception:
                props = {}
            parsed.append({"id": _sanitize_id(raw_name, f"lig{n}"), "smiles": smiles,
                           "props": {k: v for k, v in props.items() if k != "_Name"}})
    elif fmt == "csv":
        import csv as _csv
        import io

        rows = [r for r in _csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
        if not rows:
            return []
        header = [c.strip().lower() for c in rows[0]]
        has_header = any(h in {"smiles", "smi"} for h in header)
        smi_i, name_i = 0, (1 if len(rows[0]) > 1 else None)
        data = rows
        if has_header:
            for i, h in enumerate(header):
                if h in {"smiles", "smi"}:
                    smi_i = i
                if h in {"name", "id", "title", "ligand", "molecule"}:
                    name_i = i
            data = rows[1:]
        for n, row in enumerate(data, start=1):
            if smi_i >= len(row) or not row[smi_i].strip():
                continue
            raw_name = row[name_i].strip() if (name_i is not None and name_i < len(row)) else ""
            parsed.append({"id": _sanitize_id(raw_name, f"lig{n}"), "smiles": row[smi_i].strip()})
    else:  # smiles / .smi / cxsmiles
        cxsmiles = fmt == "cxsmiles"
        n = 0
        for raw in text.splitlines():
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            n += 1
            smiles, raw_name = _split_smiles_line(line.strip(), cxsmiles)
            if not smiles:
                continue
            parsed.append({"id": _sanitize_id(raw_name, f"lig{n}"), "smiles": smiles})

    # Deduplicate ids.
    seen: set[str] = set()
    out: list[dict] = []
    for entry in parsed:
        base = entry["id"]
        cid, k = base, 2
        while cid in seen:
            cid = f"{base}_{k}"
            k += 1
        seen.add(cid)
        out.append({"id": cid, "smiles": entry["smiles"]})
    return out


def validate_config(conf: SimpleNamespace) -> None:
    """Validate a loaded docking configuration (no model package needed)."""
    engine = str(getattr(conf, "engine", "boltz"))
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(
            f"engine must be one of {sorted(SUPPORTED_ENGINES)} (got {engine!r})"
        )

    import re

    jobname = str(getattr(conf, "jobname", "") or "").strip()
    if jobname and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", jobname):
        raise ValueError("jobname may contain only letters, digits, '.', '_' and '-' "
                         f"(got {jobname!r})")

    proteins = getattr(conf, "proteins", []) or []
    ligands = getattr(conf, "ligands", []) or []
    if not proteins:
        raise ValueError("docking requires at least one protein (receptor) chain")

    # DiffDock and GNINA dock into a receptor STRUCTURE and need no sequence
    # (DiffDock can also fold a sequence with ESMFold); the co-folding engines
    # always need one. For GNINA the structure may arrive as a whole complex.
    _engine = str(getattr(conf, "engine", "boltz"))
    _has_structure = bool(getattr(conf, "receptor_pdb", None)
                          or (_engine == "gnina" and getattr(conf, "gnina_complex_pdb", None)))
    sequence_required = not (_engine in ("diffdock", "gnina") and _has_structure)

    ids: set[str] = set()
    for protein in proteins:
        pid = str(getattr(protein, "id", "")).strip()
        if not pid:
            raise ValueError("each protein needs an 'id'")
        if sequence_required and not str(getattr(protein, "sequence", "")).strip():
            raise ValueError(f"protein '{pid}' needs a 'sequence'")
        if pid in ids:
            raise ValueError(f"duplicate chain id: {pid}")
        ids.add(pid)
    for ligand in ligands:
        lid = str(getattr(ligand, "id", "")).strip()
        if not lid:
            raise ValueError("each ligand needs an 'id'")
        if lid in ids:
            raise ValueError(f"duplicate chain id: {lid}")
        ids.add(lid)
        if not getattr(ligand, "smiles", None) and not getattr(ligand, "ccd", None):
            raise ValueError(f"ligand '{lid}' needs a 'smiles' or a 'ccd' code")

    # A ligand library file (screened one run per entry) counts as "has ligand".
    ligand_file = getattr(conf, "ligand_file", None)
    has_library = False
    if ligand_file:
        lib_path = Path(ligand_file)
        if not lib_path.is_file():
            raise ValueError(f"ligand_file not found: {ligand_file}")
        library = load_ligands_from_file(ligand_file, getattr(conf, "ligand_file_format", "auto"))
        if not library:
            raise ValueError(f"ligand_file produced no ligands: {ligand_file}")
        if any(not entry.get("smiles") for entry in library):
            raise ValueError("every ligand_file entry needs a SMILES")
        has_library = True

    if not ligands and not has_library and len(proteins) < 2:
        # GNINA's rescoring modes take their "ligands" from an existing pose file, or
        # from the ligand split out of a complex PDB. A complex counts as having a ligand
        # whatever the mode, so the engine's own (much clearer) message about mode/input
        # mismatches is the one the user sees.
        _gnina = str(getattr(conf, "engine", "")) == "gnina"
        rescoring = _gnina and (
            getattr(conf, "gnina_complex_pdb", None)
            or (str(getattr(conf, "gnina_mode", "dock")) in ("score", "minimize")
                and getattr(conf, "gnina_input_poses", None)))
        if not rescoring:
            raise ValueError(
                "docking/co-folding needs a ligand (inline or ligand_file) or >= 2 "
                "chains; a single apo chain is plain structure prediction"
            )

    if str(getattr(conf, "output_format", "pdb")) not in SUPPORTED_OUTPUT_FORMATS:
        raise ValueError(f"output_format must be one of {sorted(SUPPORTED_OUTPUT_FORMATS)}")
    if str(getattr(conf, "accelerator", "gpu")) not in SUPPORTED_ACCELERATORS:
        raise ValueError(f"accelerator must be one of {sorted(SUPPORTED_ACCELERATORS)}")
    for key in ("diffusion_samples", "recycling_steps", "sampling_steps", "devices"):
        if int(getattr(conf, key, 0)) < 1:
            raise ValueError(f"{key} must be >= 1")

    _validate_pocket(conf)
    _validate_constraints(conf)
    _validate_templates(conf)

    # Engine-specific checks (affinity support, etc.).
    from alchemfold.engines import get_engine

    get_engine(engine).validate(conf)


def _validate_pocket(conf) -> None:
    pocket = getattr(conf, "pocket", None)
    if not pocket:
        return
    binder = str(getattr(pocket, "binder", "")).strip()
    # When screening a ligand_file, the binder is assigned per run, so skip the
    # membership check (the runner sets pocket.binder to each library ligand).
    # GNINA has no binder concept at all — it only reads the contacts, to build
    # the search box — so the check does not apply there either.
    engine = str(getattr(conf, "engine", "boltz"))
    if not getattr(conf, "ligand_file", None) and engine != "gnina":
        ids = _chain_ids(conf)
        if not binder or binder not in ids:
            raise ValueError(
                f"pocket.binder must be one of the chain ids {sorted(ids)} (got {binder!r})"
            )
    contacts = getattr(pocket, "contacts", None) or []
    if not contacts:
        raise ValueError("pocket needs at least one contact {chain, residue}")
    chain_ids = _chain_ids(conf)
    for contact in contacts:
        chain = str(getattr(contact, "chain", "")).strip()
        # For GNINA the chain is a chain of the receptor PDB, which need not be
        # declared in the config at all (the config may carry no sequence).
        if engine != "gnina" and chain not in chain_ids:
            raise ValueError(
                f"pocket contact chain '{chain}' is not a declared chain id {sorted(chain_ids)}"
            )
        residue = getattr(contact, "residue", None)
        if residue is None or str(residue).strip() == "":
            raise ValueError(
                "each pocket contact needs a 'residue': a positive index for a protein "
                "chain, or an atom name for a ligand chain"
            )
        # A residue INDEX must be positive; anything non-numeric is taken as an
        # atom name, which Boltz accepts when the chain is a ligand.
        try:
            index = int(str(residue).strip())
        except (TypeError, ValueError):
            continue
        if index < 1:
            raise ValueError(f"pocket contact residue index must be >= 1 (got {index})")


def _token_text(token) -> str:
    return ", ".join(str(part) for part in token)


def _validate_token(token, label: str, chain_ids: set[str], *, want_atom: bool) -> None:
    """Check one Boltz token: ``[chain, residue]`` or ``[chain, residue, atom]``."""
    if not isinstance(token, (list, tuple)):
        raise ValueError(
            f"{label} must be a list — "
            + ("[chain, residue, atom_name]" if want_atom else "[chain, residue_or_atom]")
        )
    expected = 3 if want_atom else 2
    if len(token) != expected:
        raise ValueError(
            f"{label} needs {expected} entries "
            + ("[chain, residue, atom_name]" if want_atom else "[chain, residue_or_atom]")
            + f", got {len(token)}: [{_token_text(token)}]"
        )
    chain = str(token[0]).strip()
    if chain not in chain_ids:
        raise ValueError(
            f"{label} chain '{chain}' is not a declared chain id {sorted(chain_ids)}"
        )
    residue = str(token[1]).strip()
    if not residue:
        raise ValueError(f"{label} needs a residue index (or atom name)")
    if want_atom:
        try:
            if int(residue) < 1:
                raise ValueError(f"{label} residue index must be >= 1 (got {residue})")
        except ValueError as exc:
            if "must be >= 1" in str(exc):
                raise
            raise ValueError(
                f"{label} residue must be an integer index for a bond, got '{residue}' "
                "(atom names go in the third position)"
            ) from None
        if not str(token[2]).strip():
            raise ValueError(f"{label} needs an atom name as its third entry")


def _validate_constraints(conf) -> None:
    """Check the pass-through ``constraints`` list (Boltz bond / contact / pocket)."""
    constraints = getattr(conf, "constraints", None) or []
    if not constraints:
        return
    engine = str(getattr(conf, "engine", "boltz")).strip().lower()
    if engine != "boltz":
        raise ValueError(
            f"bond/contact constraints are a Boltz-2 feature; engine '{engine}' does not "
            "support them (drop the 'constraints' block or set engine: boltz)"
        )
    chain_ids = _chain_ids(conf)
    known = {"bond", "contact", "pocket"}
    for index, entry in enumerate(constraints):
        where = f"constraints[{index}]"
        kinds = [k for k in known if getattr(entry, k, None) is not None]
        if not kinds:
            present = sorted(vars(entry)) if hasattr(entry, "__dict__") else []
            raise ValueError(
                f"{where} must be one of {sorted(known)} "
                f"(got {present or 'an empty entry'})"
            )
        if len(kinds) > 1:
            raise ValueError(f"{where} sets several constraint types at once: {kinds}")
        kind = kinds[0]
        body = getattr(entry, kind)

        if kind == "bond":
            for field in ("atom1", "atom2"):
                token = getattr(body, field, None)
                if token is None:
                    raise ValueError(f"{where} bond needs '{field}' [chain, residue, atom_name]")
                _validate_token(token, f"{where} bond.{field}", chain_ids, want_atom=True)
        elif kind == "contact":
            for field in ("token1", "token2"):
                token = getattr(body, field, None)
                if token is None:
                    raise ValueError(
                        f"{where} contact needs '{field}' [chain, residue_or_atom]")
                _validate_token(token, f"{where} contact.{field}", chain_ids, want_atom=False)
            max_distance = getattr(body, "max_distance", None)
            if max_distance is None:
                raise ValueError(f"{where} contact needs a 'max_distance' in Angstrom")
            if float(max_distance) <= 0:
                raise ValueError(f"{where} contact max_distance must be > 0 Angstrom")
        else:  # pocket written inline in Boltz's own shape
            if not str(getattr(body, "binder", "") or "").strip():
                raise ValueError(f"{where} pocket needs a 'binder' chain id")
            if not (getattr(body, "contacts", None) or []):
                raise ValueError(f"{where} pocket needs at least one contact")


def _as_id_list(value) -> list[str]:
    """Normalise a chain-id field: ``"A"`` / ``"A,B"`` / ``["A", "B"]`` -> list."""
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [tok.strip() for tok in value.replace(";", ",").split(",") if tok.strip()]
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value).strip()]


def _validate_templates(conf) -> None:
    """Check the optional ``templates`` block (Boltz-2 only, protein chains only)."""
    templates = getattr(conf, "templates", None) or []
    if not templates:
        return
    engine = str(getattr(conf, "engine", "boltz")).strip().lower()
    if engine != "boltz":
        raise ValueError(
            f"structural templates are a Boltz-2 feature; engine '{engine}' does not "
            "support them (drop the 'templates' block or set engine: boltz)"
        )
    protein_ids = {str(p.id).strip() for p in (getattr(conf, "proteins", []) or [])}
    for index, template in enumerate(templates):
        where = f"templates[{index}]"
        cif = str(getattr(template, "cif", "") or "").strip()
        if not cif:
            raise ValueError(f"{where} needs a 'cif' path to the template structure")
        if not Path(cif).is_file():
            raise ValueError(f"{where} template file not found: {cif}")

        chain_ids = _as_id_list(getattr(template, "chain_id", None))
        for chain in chain_ids:
            if chain not in protein_ids:
                keep = _as_id_list(getattr(template, "keep_chains", None))
                raise ValueError(
                    f"{where} chain_id '{chain}' is not a protein chain id "
                    f"{sorted(protein_ids)} — only protein chains can be templated. "
                    "`chain_id` names chains of THIS config (the input), not chains of the "
                    "template file. To use chain "
                    f"'{chain}' of the template FILE, set `keep_chains: [{chain}]"
                    "` (desktop: the Chains box next to Protein PDB) and leave `chain_id` "
                    "empty (desktop: clear Chains in the Constraints window)"
                    + (f" — keep_chains is already {keep}" if keep else "")
                )
        template_ids = _as_id_list(getattr(template, "template_id", None))
        if template_ids and len(template_ids) != len(chain_ids):
            raise ValueError(
                f"{where} template_id has {len(template_ids)} entries but chain_id has "
                f"{len(chain_ids)} — they map one-to-one, so give both or neither"
            )

        force = bool(getattr(template, "force", False))
        threshold = getattr(template, "threshold", None)
        if force:
            if threshold is None:
                raise ValueError(
                    f"{where} sets force: true, which needs a 'threshold' (max backbone "
                    "deviation in Angstrom, e.g. 2.0)"
                )
            if float(threshold) <= 0:
                raise ValueError(f"{where} threshold must be > 0 Angstrom")
        elif threshold is not None and float(threshold) <= 0:
            raise ValueError(f"{where} threshold must be > 0 Angstrom")


def stage(config_path: str | Path, task_directory: str | Path) -> tuple[Path, Path]:
    """Write a runner script that runs docking for ``config_path``."""
    config_path = Path(config_path).expanduser().resolve()
    task = Path(task_directory).expanduser().resolve()
    task.mkdir(parents=True, exist_ok=True)
    runner = task / "run_docking.sh"
    runner.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        'trap \'echo "[FAILED] line $LINENO: $BASH_COMMAND (exit $?)" >&2\' ERR\n'
        'CONFIG="${1:?Usage: $0 docking.yaml}"\n'
        f"exec {shlex.quote(sys.executable)} -m alchemfold.dock_run "
        '--config "$CONFIG"\n',
        encoding="utf-8",
    )
    runner.chmod(runner.stat().st_mode | 0o100)
    return runner, config_path


# Named HPC presets, selectable GPU types and SLURM resources are user-
# customizable via a YAML file (see :mod:`alchemfold.hpc_config`). Presets may be
# single-node single-GPU (a plain walltime string) or multi-node / multi-GPU (a
# mapping). These imports resolve the current file contents.
from alchemfold.hpc_config import (  # noqa: E402
    DEFAULT_PARTITION,
    default_preset as _default_preset,
    gpu_types as _gpu_types,
    preset_resources as _preset_resources,
    presets as _presets,
    resource_defaults as _resource_defaults,
)


def stage_slurm(
    config_path: str | Path,
    task_directory: str | Path,
    *,
    preset: str | None = None,
    partition: str | None = None,
    account: str | None = None,
    gpu_type: str | None = None,
    cpus_per_task: int | None = None,
    mem: str | None = None,
    conda_env: str | None = None,
) -> tuple[Path, Path]:
    """Write a SLURM submit script for one docking run.

    Resources come from the chosen ``preset`` (resolved via the customizable HPC
    config, :mod:`alchemfold.hpc_config`), which may be single-node single-GPU (a
    plain walltime string) or multi-node / multi-GPU (a mapping of
    ``time/nodes/ntasks_per_node/gpus_per_node/gpu_type/cpus_per_task/mem``).
    Any non-None argument overrides the preset/defaults. Returns
    ``(slurm_script, config_path)``.

    Note: AI co-folding (Boltz-2/Chai-1) is single-GPU inference, so multi-node
    presets do not speed up one docking run — they exist for cluster policies and
    for users who deliberately want them.
    """
    preset = preset or _default_preset()
    try:
        res = _preset_resources(preset)
    except KeyError:
        raise ValueError(
            f"unknown HPC preset {preset!r}; choose one of {sorted(_presets())}"
        )
    # Explicit args override the preset/defaults.
    partition = partition if partition is not None else res["partition"]
    account = account if account is not None else res["account"]
    gpu_type = gpu_type if gpu_type is not None else res["gpu_type"]
    cpus_per_task = cpus_per_task if cpus_per_task is not None else res["cpus_per_task"]
    mem = mem if mem is not None else res["mem"]
    conda_env = conda_env if conda_env is not None else res["conda_env"]
    nodes = int(res["nodes"])
    ntasks_per_node = int(res["ntasks_per_node"])
    gpus_per_node = int(res["gpus_per_node"])
    walltime = res["time"]

    config_path = Path(config_path).expanduser().resolve()
    task = Path(task_directory).expanduser().resolve()
    task.mkdir(parents=True, exist_ok=True)
    script = task / "run_docking.slurm"
    # The SLURM job carries the job name assigned in the config/desktop (e.g. Boltz_dock).
    try:
        slurm_name = str(getattr(load_config(config_path), "jobname", "") or "").strip()
    except Exception:
        slurm_name = ""
    slurm_name = slurm_name or "alchemfold_dock"

    gtype = str(gpu_type or "").strip()
    gres = ""
    if gpus_per_node > 0:
        gres = f"#SBATCH --gres=gpu:{gtype + ':' if gtype else ''}{gpus_per_node}\n"
    account_line = f"#SBATCH --account={account}\n" if str(account).strip() else ""
    env = str(conda_env or "").strip()
    activate = (
        'source "$(conda info --base)/etc/profile.d/conda.sh"\n'
        f"conda activate {env}\n"
        if env
        else ""
    )
    script.write_text(
        "#!/bin/bash\n"
        f"#SBATCH --job-name={slurm_name}\n"
        f"#SBATCH --chdir={shlex.quote(str(task))}\n"
        f"#SBATCH --partition={partition}\n"
        f"{account_line}"
        f"#SBATCH --nodes={nodes}\n"
        f"#SBATCH --ntasks-per-node={ntasks_per_node}\n"
        f"#SBATCH --cpus-per-task={int(cpus_per_task)}\n"
        f"{gres}"
        f"#SBATCH --mem={mem}\n"
        f"#SBATCH --time={walltime}            # preset: {preset}\n"
        "#SBATCH --output=dock_%j.out\n"
        "set -euo pipefail\n"
        "trap 'echo \"[FAILED] line $LINENO: $BASH_COMMAND (exit $?)\" >&2' ERR\n"
        f"{activate}"
        f'exec {shlex.quote(sys.executable)} -m alchemfold.dock_run '
        f'--config {shlex.quote(str(config_path))}\n',
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | 0o100)
    return script, config_path


def _parse_pocket_contacts(contacts, default_chain: str = "A"):
    """Normalise pocket contacts into ``[(chain, residue), ...]``.

    Accepts a list/tuple of ``(chain, residue)`` pairs, or strings in the forms
    ``"A:123"``, ``"A 123"``, or just ``"123"`` (uses ``default_chain``). A single
    comma/space/semicolon-separated string (e.g. ``"A:123, A:145"``) is also accepted.
    A numeric residue becomes an ``int`` (a residue index); anything else is kept
    as a string, which Boltz reads as an **atom name** on a ligand chain.
    Returns ``[]`` when nothing usable is given.
    """
    if not contacts:
        return []
    if isinstance(contacts, str):
        contacts = [tok for tok in contacts.replace(";", ",").split(",") if tok.strip()]
    out = []
    for item in contacts:
        if isinstance(item, (tuple, list)):
            chain, residue = item[0], item[1]
        else:
            s = str(item).strip()
            if not s:
                continue
            if ":" in s:
                chain, residue = s.split(":", 1)
            elif " " in s:
                chain, residue = s.split(None, 1)
            else:
                chain, residue = default_chain, s
        chain = str(chain).strip() or default_chain
        residue = str(residue).strip()
        if not residue:
            continue
        try:
            out.append((chain, int(residue)))
        except (TypeError, ValueError):
            out.append((chain, residue))   # atom name (ligand chain)
    return out


def _parse_token(text, *, want_atom: bool, default_chain: str = "A") -> list:
    """Parse ``"A:123"`` / ``"A:C12"`` / ``"A:123:SG"`` into a Boltz token list.

    With ``want_atom`` the token is a bond atom and must be
    ``chain:residue:atom_name``; otherwise it is a contact token,
    ``chain:residue_or_atom``. A bare value uses ``default_chain``.
    """
    parts = [p.strip() for p in str(text).replace("/", ":").split(":") if p.strip()]
    if not parts:
        raise ValueError(f"empty token: {text!r}")
    if want_atom:
        if len(parts) != 3:
            raise ValueError(
                f"bond atom must be CHAIN:RESIDUE:ATOM_NAME (got {text!r})")
        chain, residue, atom = parts
        try:
            return [chain, int(residue), atom]
        except ValueError:
            raise ValueError(
                f"bond atom residue must be an integer index (got {residue!r} in {text!r})"
            ) from None
    if len(parts) == 1:
        parts = [default_chain, parts[0]]
    if len(parts) != 2:
        raise ValueError(f"contact token must be CHAIN:RESIDUE_OR_ATOM (got {text!r})")
    chain, residue = parts
    try:
        return [chain, int(residue)]
    except ValueError:
        return [chain, residue]    # atom name


def _split_pair(text: str) -> list[str]:
    """Split ``"A:123,L:1"`` (or whitespace/semicolon separated) into two tokens."""
    parts = [p.strip() for p in str(text).replace(";", ",").replace(" ", ",").split(",")
             if p.strip()]
    if len(parts) != 2:
        raise ValueError(
            f"expected two tokens separated by a comma (got {len(parts)} in {text!r})")
    return parts


def _parse_constraints(
    bonds=None,
    contacts=None,
    *,
    contact_max_distance: float = 5.0,
    contact_force: bool = False,
    default_chain: str = "A",
) -> list[dict]:
    """Build ``constraints`` entries from CLI-style ``"A:123:SG,L:1:C12"`` strings.

    A contact may carry its own distance as a third field
    (``"A:123,L:1,4.5"``); otherwise ``contact_max_distance`` applies.
    """
    out: list[dict] = []
    for spec in (bonds or []):
        atom1, atom2 = _split_pair(spec)
        out.append({"bond": {
            "atom1": _parse_token(atom1, want_atom=True, default_chain=default_chain),
            "atom2": _parse_token(atom2, want_atom=True, default_chain=default_chain),
        }})
    for spec in (contacts or []):
        fields = [p.strip() for p in str(spec).replace(";", ",").split(",") if p.strip()]
        distance = contact_max_distance
        if len(fields) == 3:
            *fields, tail = fields
            try:
                distance = float(tail)
            except ValueError:
                raise ValueError(
                    f"third field of --contact must be a distance in Angstrom "
                    f"(got {tail!r} in {spec!r})") from None
        if len(fields) != 2:
            raise ValueError(
                f"--contact takes TOKEN,TOKEN[,DISTANCE] (got {spec!r})")
        entry = {
            "token1": _parse_token(fields[0], want_atom=False, default_chain=default_chain),
            "token2": _parse_token(fields[1], want_atom=False, default_chain=default_chain),
            "max_distance": float(distance),
        }
        if contact_force:
            entry["force"] = True
        out.append({"contact": entry})
    return out


def _format_constraints_block(constraints: list[dict] | None) -> str:
    """Render the pass-through ``constraints:`` YAML block (or a commented example)."""
    if not constraints:
        return (
            "# --- other Boltz constraints (Boltz-2 only) -------------------------\n"
            "# constraints:\n"
            "#   - bond:                     # explicit covalent bond\n"
            "#       atom1: [A, 123, SG]     # [chain, residue index, atom name]\n"
            "#       atom2: [L, 1, C12]\n"
            "#   - contact:                  # pairwise distance restraint\n"
            "#       token1: [A, 123]        # [chain, residue index] or [chain, atom name]\n"
            "#       token2: [L, 1]\n"
            "#       max_distance: 5.0\n"
            "#       force: false            # true = steering potential\n"
        )
    lines = ["# Boltz constraints: covalent bonds and pairwise distance restraints.\n",
             "constraints:\n"]
    for entry in constraints:
        if "bond" in entry:
            bond = entry["bond"]
            lines.append("  - bond:\n")
            lines.append(f"      atom1: [{_token_text(bond['atom1'])}]"
                         "       # [chain, residue, atom name]\n")
            lines.append(f"      atom2: [{_token_text(bond['atom2'])}]\n")
        elif "contact" in entry:
            contact = entry["contact"]
            lines.append("  - contact:\n")
            lines.append(f"      token1: [{_token_text(contact['token1'])}]\n")
            lines.append(f"      token2: [{_token_text(contact['token2'])}]\n")
            lines.append(f"      max_distance: {float(contact['max_distance']):g}"
                         "          # Angstrom\n")
            lines.append(f"      force: {'true' if contact.get('force') else 'false'}"
                         "              # true = steering potential, not just a feature\n")
    return "".join(lines)


def parse_fasta(path, *, first_id: str = "A"):
    """Parse a FASTA/.fa file into ``[(chain_id, sequence), ...]``.

    Each ``>`` record becomes one protein chain; chain ids are assigned
    sequentially from ``first_id`` (A, B, C, …), ignoring the header text. A file
    with no ``>`` header is treated as a single raw sequence. Sequences are
    uppercased with whitespace and any trailing ``*`` stop codon removed.
    """
    records = _split_sequences(Path(path).read_text(encoding="utf-8"))
    if not records:
        raise ValueError(f"No sequence found in FASTA file: {path}")
    base = ord(first_id[:1].upper()) if first_id else ord("A")
    return [(chr(base + i), seq) for i, seq in enumerate(records)]


def parse_sequences_text(text, *, first_id: str = "A"):
    """Parse free-text sequence input into ``[(chain_id, sequence), ...]``.

    Accepts: FASTA text (``>`` headers → one chain each), several sequences
    separated by a blank line, or a single sequence (possibly line-wrapped).
    Chain ids are assigned A, B, C, … from ``first_id``. Returns ``[]`` for empty
    input.
    """
    records = _split_sequences(text)
    base = ord(first_id[:1].upper()) if first_id else ord("A")
    return [(chr(base + i), seq) for i, seq in enumerate(records)]


def _split_sequences(text: str) -> list[str]:
    """Split FASTA or blank-line-separated text into cleaned sequence strings.

    If any ``>`` header is present the text is parsed as FASTA (one record per
    header). Otherwise blocks separated by a blank line are treated as separate
    sequences, and lines within a block are joined (handles line-wrapped input).
    Each sequence is uppercased with whitespace and trailing ``*`` removed.
    """
    def _clean(parts: list[str]) -> str:
        return "".join(parts).replace(" ", "").replace("\t", "").replace("*", "").strip().upper()

    lines = (text or "").splitlines()
    has_header = any(ln.lstrip().startswith(">") for ln in lines)
    records: list[str] = []
    current: list[str] = []

    if has_header:
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                seq = _clean(current)
                if seq:
                    records.append(seq)
                current = []
                continue
            current.append(line)
        seq = _clean(current)
        if seq:
            records.append(seq)
    else:
        # Blank line separates sequences; join wrapped lines within a block.
        for line in lines:
            if line.strip() == "":
                seq = _clean(current)
                if seq:
                    records.append(seq)
                current = []
            else:
                current.append(line.strip())
        seq = _clean(current)
        if seq:
            records.append(seq)
    return records



def _format_proteins_block(proteins) -> str:
    lines = ["proteins:\n"]
    for chain_id, seq in proteins:
        lines.append(f'  - id: "{chain_id}"\n')
        lines.append(f'    sequence: "{seq}"\n')
    return "".join(lines)


def _parse_templates(
    paths,
    *,
    chains=None,
    template_chains=None,
    force: bool = False,
    threshold: float | None = None,
    keep_chains=None,
) -> list[dict]:
    """Build ``templates`` entries from CLI-style arguments.

    ``paths`` is one path or a list of them; ``chains`` / ``template_chains``
    accept ``"A,B"`` or a list and apply to every template. ``force`` without an
    explicit ``threshold`` defaults to 2.0 A, which is tight enough to hold a
    conformational state the model would otherwise not sample. ``keep_chains``
    limits which protein chains of the file are used.
    """
    if not paths:
        return []
    if isinstance(paths, (str, Path)):
        paths = [paths]
    chain_ids = _as_id_list(chains)
    template_ids = _as_id_list(template_chains)
    keep = _as_id_list(keep_chains)
    out: list[dict] = []
    for path in paths:
        if not str(path).strip():
            continue
        entry: dict[str, Any] = {"cif": str(Path(str(path)).expanduser().resolve())}
        if keep:
            entry["keep_chains"] = list(keep)
        if chain_ids:
            entry["chain_id"] = list(chain_ids)
        if template_ids:
            entry["template_id"] = list(template_ids)
        if force:
            entry["force"] = True
            entry["threshold"] = float(threshold if threshold is not None else 2.0)
        elif threshold is not None:
            entry["threshold"] = float(threshold)
        out.append(entry)
    return out


def _format_templates_block(templates: list[dict] | None) -> str:
    """Render the ``templates:`` YAML block (or a commented placeholder)."""
    if not templates:
        return (
            "# --- structural templates (Boltz-2 only; PROTEIN chains only) -------\n"
            "# Bias the receptor towards a known conformation — e.g. an open/active\n"
            "# state the model does not sample on its own. Without `force` the\n"
            "# template is only an input feature the model may overrule; with it, a\n"
            "# potential steers the backbone during diffusion and `threshold` sets\n"
            "# how far (in Angstrom) it may drift. The ligand is never templated.\n"
            "# templates:\n"
            '#   - cif: "reference.cif"      # .cif (or .pdb where your build accepts it)\n'
            "#     chain_id: [A]             # chains of THIS config to template\n"
            "#     template_id: [A]          # matching chains in the file (default: best match)\n"
            "#     force: true               # steering potential, not just a feature\n"
            "#     threshold: 2.0            # max backbone deviation (A); REQUIRED with force\n"
        )
    lines = [
        "# Structural templates (Boltz-2 only; protein chains only). `force` turns\n",
        "# the template from an input feature into a steering potential during\n",
        "# diffusion; `threshold` is how far (A) the backbone may drift from it.\n",
        "templates:\n",
    ]
    for entry in templates:
        lines.append(f'  - cif: "{entry["cif"]}"\n')
        if entry.get("keep_chains"):
            lines.append(f"    keep_chains: [{', '.join(entry['keep_chains'])}]"
                         "       # protein chains of the file to use\n")
        if entry.get("chain_id"):
            lines.append(f"    chain_id: [{', '.join(entry['chain_id'])}]"
                         "          # chains of THIS config to template\n")
        if entry.get("template_id"):
            lines.append(f"    template_id: [{', '.join(entry['template_id'])}]"
                         "       # matching chains inside the file\n")
        else:
            lines.append("    # template_id: [A]           # matching chains in the file "
                         "(default: best match)\n")
        if entry.get("force"):
            lines.append("    force: true                  # steering potential, not just a feature\n")
            lines.append(f"    threshold: {float(entry['threshold']):.1f}"
                         "               # max backbone deviation (A)\n")
        elif entry.get("threshold") is not None:
            lines.append(f"    threshold: {float(entry['threshold']):.1f}\n")
        else:
            lines.append("    # force: true                # add a steering potential "
                         "(then threshold is required)\n")
            lines.append("    # threshold: 2.0             # max backbone deviation (A)\n")
    return "".join(lines)


def _gnina_block(*, engine: str, mode: str, exhaustiveness, num_modes, cnn_scoring,
                 cnn, scoring, autobox_ligand, autobox_add, pose_sort_order,
                 whole_receptor: bool, no_gpu: bool, binary, input_poses=None,
                 complex_pdb=None, ligand_resname=None, ligand_chain=None,
                 ligand_template=None) -> str:
    """The GNINA section of a generated config.

    Written out in full (uncommented) when ``engine: gnina`` so the file is runnable as
    soon as the receptor and box are filled in; commented out otherwise, so the same
    template still documents the options without affecting another engine's run.
    """
    active = str(engine).lower() == "gnina"
    hash_ = "" if active else "# "

    def line(text: str) -> str:
        return f"{hash_}{text}\n"

    out = ["# --- GNINA (engine: gnina): CNN-scored docking inside a BOX ---------\n"]
    if active:
        out.append("# Needs: receptor_pdb above, plus a box (one of the four options below).\n"
                   "# Install with `chemflow gnina-env install`; the binary is auto-detected.\n")
    if binary:
        out.append(line(f'gnina_binary: "{binary}"'))
    else:
        out.append(f'# gnina_binary: "/path/to/gnina"   # auto-detected; point at the WRAPPER,\n'
                   f"#                                  # not gnina.bin (it supplies cuDNN 9)\n")
    out.append(line(f'gnina_mode: "{mode}"'
                    "            # dock | minimize | score (the last two RESCORE existing poses)"))
    if str(mode).lower() in ("score", "minimize"):
        out.append("# Rescoring input — TWO shapes, pick one:\n")
        if complex_pdb or ligand_resname:
            out.append("#   (1) ONE receptor+ligand complex PDB, split here by resname:\n")
            out.append(line(f'gnina_complex_pdb: "{complex_pdb or "complex.pdb"}"'))
            out.append(line(f'gnina_ligand_resname: "{ligand_resname or "LIG"}"'
                            "        # residue name of the ligand in that PDB"))
            if ligand_chain:
                out.append(line(f'gnina_ligand_chain: "{ligand_chain}"'))
            else:
                out.append('# gnina_ligand_chain: "A"        # if the resname occurs in several chains\n')
            if ligand_template:
                out.append(line(f'gnina_ligand_template_smiles: "{ligand_template}"'))
            else:
                out.append('# gnina_ligand_template_smiles: "CCO"   # STRONGLY RECOMMENDED: a PDB\n'
                           "#   stores no bond orders, and aromaticity/charges feed GNINA's atom\n"
                           "#   typing and its CNN. The template must match the ligand's heavy atoms.\n")
            out.append("# gnina_keep_waters: false       # keep HOH in the receptor half\n")
            out.append('#   (2) receptor_pdb + a separate pose file ("pv" shape):\n'
                       '# gnina_input_poses: "poses.sdf"\n')
        else:
            out.append('#   (1) ONE receptor+ligand complex PDB, split here by resname:\n'
                       '# gnina_complex_pdb: "complex.pdb"\n'
                       '# gnina_ligand_resname: "LIG"\n'
                       '# gnina_ligand_template_smiles: "CCO"   # recommended (PDBs lose bond orders)\n'
                       '#   (2) receptor_pdb above + a separate pose file ("pv" shape):\n')
            out.append(line(f'gnina_input_poses: "{input_poses or "poses.sdf"}"'
                            "  # 3D poses to rescore, e.g. from a Boltz/Chai/DiffDock run"))
    elif input_poses:
        out.append(f'# gnina_input_poses: "{input_poses}"  # used only by modes score/minimize\n')
    else:
        out.append('# gnina_input_poses: "poses.sdf" # (modes score/minimize) poses to rescore\n')

    out.append("# Box, in priority order — set exactly one:\n")
    if autobox_ligand:
        out.append(line(f'gnina_autobox_ligand: "{autobox_ligand}"'
                        "   # crystal/reference ligand marking the site"))
    else:
        out.append('# gnina_autobox_ligand: "crystal_ligand.sdf"  # box from a reference ligand\n')
    out.append(line(f"gnina_autobox_add: {float(autobox_add) if autobox_add else 4.0:g}"
                    "            # padding in Angstrom around that reference (GNINA default 4)"))
    out.append("# gnina_center: [12.5, -3.0, 20.1]   # or an explicit box ...\n"
               "# gnina_size: [20.0, 20.0, 20.0]     # ... centre + size\n")
    out.append("#   (a `pocket:` block with contacts also works — its residues become the box)\n")
    out.append(line(f"gnina_whole_receptor: {'true' if whole_receptor else 'false'}"
                    "   # blind docking over the WHOLE receptor (slow, less accurate)"))

    out.append("# Search:\n")
    out.append(line(f"gnina_exhaustiveness: {int(exhaustiveness) if exhaustiveness else 8}"
                    "        # Monte-Carlo chains (default 8; 16-32 = more thorough, linearly slower)"))
    out.append(line(f"gnina_num_modes: {int(num_modes) if num_modes else 9}"
                    "             # poses reported per ligand"))
    out.append(line(f'gnina_scoring: "{scoring or "default"}"'
                    "      # default(vina) | vinardo | ad4_scoring | dkoes_scoring"))

    out.append("# CNN scoring — this is what GNINA adds over smina/Vina:\n"
               "#   none       empirical only (fastest; plain Vina/Vinardo)\n"
               "#   rescore    CNN re-ranks the final poses (default; best speed/accuracy)\n"
               "#   refinement CNN also minimises poses after the search (~10x slower)\n"
               "#   metrorescore | metrorefine   the above + Metropolis sampling\n"
               "#   all        CNN throughout the search (~1000x slower; not recommended)\n")
    out.append(line(f'gnina_cnn_scoring: "{cnn_scoring or "rescore"}"'))
    if cnn:
        out.append(line(f'gnina_cnn: "{cnn}"'
                        "         # built-in model/ensemble ('fast' for big screens)"))
    else:
        out.append('# gnina_cnn: "fast"              # built-in model/ensemble; default = the\n'
                   "#                                # GNINA 1.3 ensemble. 'fast' for big screens,\n"
                   "#                                # 'default1.0' for the GNINA 1.0 ensemble\n")
    if pose_sort_order:
        out.append(line(f'gnina_pose_sort_order: "{pose_sort_order}"'))
    else:
        out.append('# gnina_pose_sort_order: "CNNaffinity"  # CNNscore | CNNaffinity | Energy;\n'
                   "#   sorts the pose pool BEFORE the redundancy filter and num_modes cutoff,\n"
                   "#   so it changes which poses survive. CNNaffinity ranks COMPOUNDS best.\n")

    out.append("# Flexible side chains / covalent docking (optional):\n"
               '# gnina_flexres: "A:123,A:145"   # residues to treat as flexible\n'
               "# gnina_flexdist: 3.5            # ... or everything this close to the reference ligand\n"
               '# gnina_covalent_rec_atom: "A:337:OG"       # covalent docking (GNINA 1.3+)\n'
               '# gnina_covalent_lig_atom_pattern: "CCCSCCCN"\n')
    out.append("# Hardware:\n")
    out.append(line(f"gnina_no_gpu: {'true' if no_gpu else 'false'}"
                    "            # true = CPU only (consider gnina_cnn_scoring: none then)"))
    out.append("# gnina_cpu: 8                   # CPU threads for the search\n"
               '# gnina_extra_args: ""           # appended verbatim (GNINA has ~150 flags)\n')
    return "".join(out)


def default_yaml_text(
    *,
    engine: str = "boltz",
    protein_id: str = "A",
    ligand_id: str = "L",
    out_dir: str = "docking_output",
    sequence: str = "PUT_YOUR_PROTEIN_SEQUENCE_HERE",
    proteins: list | None = None,
    smiles: str = "CCO",
    with_pocket: bool = False,
    pocket_binder: str | None = None,
    pocket_max_distance: float = 6.0,
    pocket_contacts: list | None = None,
    pocket_force: bool = False,
    ligand_file: str | None = None,
    ligand_file_format: str = "auto",
    cache_dir: str | None = None,
    diffusion_samples: int = 1,
    recycling_steps: int = 3,
    sampling_steps: int = 200,
    no_kernels: bool = False,
    boltz_command: str | None = None,
    chai_command: str | None = None,
    use_msa_server: bool = True,
    predict_affinity: bool = False,
    affinity_binder: str | None = None,
    receptor_pdb: str | None = None,
    diffdock_samples: int | None = None,
    diffdock_steps: int | None = None,
    jobname: str = "",
    diffdock_trajectory: bool = False,
    diffdock_batch_size: int | None = None,
    gnina_mode: str = "dock",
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
) -> str:
    """Return a commented example docking config for the chosen engine.

    If ``ligand_file`` is given, the config docks the ligand(s) from that file
    (SMILES / .smi / .cxsmiles / CSV / .sdf) and the inline ligand is commented
    out; otherwise a single inline ligand with ``smiles`` is used.
    """
    if predict_affinity:
        binder = str(affinity_binder or ligand_id)
        affinity_block = (
            "predict_affinity: true          # Boltz-2 only; binding-affinity prediction\n"
            f'affinity_binder: "{binder}"            # ligand id to score (pIC50 = 6 - affinity_pred_value)\n'
        )
    else:
        affinity_block = (
            "predict_affinity: false         # Boltz-2 only; binding-affinity prediction\n"
            '# affinity_binder: "L"          # ligand id to score when predict_affinity: true\n'
        )
    parsed_contacts = _parse_pocket_contacts(pocket_contacts, protein_id)
    force_line = (
        f"  force: {'true' if pocket_force else 'false'}"
        "                   # true = steering potential during diffusion, "
        "not just a soft feature\n"
    )
    if str(engine).lower() == "gnina":
        # For GNINA the pocket is purely a geometric box: no binder chain, no soft
        # max_distance, no steering potential. Emitting those would be three knobs
        # that quietly do nothing.
        if parsed_contacts:
            pocket_block = (
                "pocket:                         # these residues define the GNINA SEARCH BOX\n"
                "  contacts:                     # (box = their bounding box + gnina_autobox_add)\n"
                + "".join(f"    - {{chain: {ch}, residue: {res}}}\n"
                          for ch, res in parsed_contacts)
            )
        else:
            pocket_block = (
                "# pocket:                       # residues defining the GNINA search box\n"
                "#   contacts:                   # (an alternative to gnina_autobox_ligand)\n"
                f"#     - {{chain: {protein_id}, residue: 123}}\n"
                f"#     - {{chain: {protein_id}, residue: 145}}\n"
            )
    elif parsed_contacts:
        # Real pocket constraint built from caller-supplied residues.
        binder = str(pocket_binder or ligand_id).strip() or ligand_id
        lines = [
            "pocket:                         # binding-site constraint\n",
            f'  binder: "{binder}"                  # which ligand binds the pocket\n',
            f"  max_distance: {float(pocket_max_distance):g}             "
            "# Angstrom (Boltz pocket constraint)\n",
            force_line,
            "  contacts:                     # residues lining the pocket\n",
        ]
        lines += [f"    - {{chain: {ch}, residue: {res}}}\n" for ch, res in parsed_contacts]
        pocket_block = "".join(lines)
    elif with_pocket:
        pocket_block = (
            "pocket:                         # optional binding-site constraint\n"
            f'  binder: "{ligand_id}"                  # which ligand binds the pocket\n'
            "  max_distance: 6.0             # Angstrom (Boltz pocket constraint)\n"
            + force_line
            + "  contacts:                     # residues lining the pocket\n"
            f"    - {{chain: {protein_id}, residue: 123}}\n"
            f"    - {{chain: {protein_id}, residue: 145}}\n"
        )
    else:
        pocket_block = (
            "# pocket:                       # optional binding-site constraint\n"
            f'#   binder: "{ligand_id}"\n'
            "#   max_distance: 6.0\n"
            "#   force: false                # true = steering potential\n"
            "#   contacts:\n"
            f"#     - {{chain: {protein_id}, residue: 123}}\n"
        )
    if str(engine).lower() == "gnina" and str(gnina_mode).lower() in ("score", "minimize"):
        # Rescoring reads its molecules from gnina_input_poses, so an inline ligand here
        # would be written out and then ignored — worse than saying nothing.
        ligand_block = (
            "# No 'ligands' / 'ligand_file' for a GNINA rescoring run: the molecules come\n"
            "# from gnina_input_poses above (they already have 3D coordinates, which is\n"
            "# the whole point — a SMILES has nothing to score).\n"
        )
    elif ligand_file:
        ligand_block = (
            "# Dock the ligand(s) from an uploaded file (one run per entry, output\n"
            "# under <workdir>/ligands/<id>/). Supports SMILES/.smi, .cxsmiles, CSV,\n"
            "# and .sdf (plain or .bz2/.gz).\n"
            f'ligand_file: "{ligand_file}"\n'
            f'ligand_file_format: "{ligand_file_format}"   # auto | csv | smiles | cxsmiles | sdf\n'
            "\n"
            "# ligands:                      # (inline ligand disabled — using ligand_file)\n"
            f'#   - id: "{ligand_id}"\n'
            f'#     smiles: "{smiles}"\n'
        )
    else:
        ligand_block = (
            "ligands:\n"
            f'  - id: "{ligand_id}"\n'
            f'    smiles: "{smiles}"          # or use `ccd: "ATP"`\n'
            "\n"
            "# Dock a ligand FILE instead of the single ligand above — one run per\n"
            "# entry, output under <workdir>/ligands/<id>/. SMILES/.smi, .cxsmiles,\n"
            "# CSV ('smiles' column + optional 'name'), or .sdf; plain or .bz2/.gz:\n"
            '# ligand_file: "library.cxsmiles.bz2"\n'
            '# ligand_file_format: "auto"    # auto | csv | smiles | cxsmiles | sdf\n'
        )
    # ------------------------------------------------------------------
    # Only the chosen engine's settings are written. A config that lists every
    # engine's keys is mostly noise: it invites editing a field the run will
    # ignore, and hides which knobs actually apply. Shared keys always appear.
    # ------------------------------------------------------------------
    eng = str(engine).lower()
    is_boltz, is_chai = eng == "boltz", eng == "chai"
    is_diffdock, is_gnina = eng == "diffdock", eng == "gnina"
    cofolding = is_boltz or is_chai          # sequence-based: Boltz-2 / Chai-1
    structure_based = is_diffdock or is_gnina

    _ENGINE_HEADER = {
        "boltz": "#   engine: boltz -> Boltz-2: co-folds the complex from sequence;\n"
                 "#                   supports binding-affinity prediction.\n",
        "chai": "#   engine: chai  -> Chai-1: co-folds the complex from sequence.\n",
        "diffdock": "#   engine: diffdock -> DiffDock-L: blind diffusion docking into a\n"
                    "#                   receptor PDB. No pocket, no affinity.\n",
        "gnina": "#   engine: gnina -> GNINA: CNN-scored search in a BOX inside a\n"
                 "#                   receptor PDB. Fast; reports CNNaffinity.\n",
    }

    parts: list[str] = [
        "# ===================================================================\n"
        "# AlchemFold docking. Predict or search for a receptor+ligand complex,\n"
        "# then feed the result to OpenMM modeling -> FEP.\n"
        + _ENGINE_HEADER.get(eng, "")
        + "# Only this engine's settings are listed; switch engines by\n"
        "# regenerating the config (alchemfold dock generate --engine ...).\n"
        "# ===================================================================\n"
        "\n"
        f'engine: "{engine}"              # boltz | chai | diffdock | gnina\n'
        'workdir: "."                    # working directory ("." = the current directory you run from)\n',
    ]
    if jobname:
        parts.append(f'jobname: "{jobname}"            # job folder: EVERYTHING (config, inputs, '
                     f"scripts, logs, predictions) goes to <workdir>/{jobname}/\n")
    parts.append(f'out_dir: "{out_dir}"            # predictions folder '
                 "(inside the job folder when jobname is set)\n")
    if cofolding:
        parts.append('output_format: "pdb"            # pdb | mmcif (Chai writes mmCIF)\n')
        parts.append(f"use_msa_server: {'true' if use_msa_server else 'false'}            "
                     "# compute MSAs via the model's server (needs internet; false on "
                     "offline nodes)\n")
    parts.append("seed: 1\n")
    parts.append('accelerator: "gpu"              # gpu | cpu | tpu'
                 + ("  (cpu also implies gnina --no_gpu)\n" if is_gnina else "\n"))
    if cofolding:
        parts.append("devices: 1\n")
        parts.append(f"diffusion_samples: {int(diffusion_samples)}            "
                     "# predicted poses (chai: --num-diffn-samples)\n")
        parts.append(f"recycling_steps: {int(recycling_steps)}               "
                     "# chai: --num-trunk-recycles\n")
    if is_boltz:
        parts.append(f"sampling_steps: {int(sampling_steps)}             # Boltz only\n")
        parts.append(f"no_kernels: {'true' if no_kernels else 'false'}                "
                     "# true = pure-PyTorch (default; works without cuequivariance/trifast). "
                     "false needs the kernels: `chemflow boltz-env install`\n")
    parts.append("override: false\n")
    parts.append("keep_raw: false                 # true = keep the engine's raw output after a "
                 "run (default: delete what finished OK)\n")
    if cofolding:
        parts.append(
            f'cache_dir: "{cache_dir}"' + " " * max(1, 10 - len(str(cache_dir)))
            + "# model/CCD weights cache (boltz --cache / chai downloads); avoid HOME quota\n"
            if cache_dir else
            '# cache_dir: "/data/$USER/.alchemfold_cache"  # model/CCD weights cache; '
            "use /data or scratch, never HOME (disk quota)\n")
    if is_boltz:
        parts.append(affinity_block)
        parts.append(f'boltz_command: "{boltz_command}"'
                     + (" " * max(1, 10 - len(str(boltz_command))))
                     + "# Boltz-2 from its own env\n"
                     if boltz_command else
                     'boltz_command: "boltz"          # found in the sibling conda env '
                     "named 'boltz'\n")
    if is_chai:
        parts.append(f'chai_command: "{chai_command}"'
                     + (" " * max(1, 10 - len(str(chai_command))))
                     + "# Chai-1 from its own env\n"
                     if chai_command else
                     'chai_command: "chai-lab"        # found in the sibling conda env '
                     "named 'chai'\n")

    if structure_based:
        parts.append("# --- Receptor structure --------------------------------------------\n")
        parts.append(
            f'receptor_pdb: "{receptor_pdb}"   # receptor structure to dock into\n'
            if receptor_pdb else
            ('# receptor_pdb: "receptor.pdb"  # REQUIRED (or give a complex below)\n'
             if is_gnina else
             '# receptor_pdb: "receptor.pdb"  # receptor structure, or omit to fold the '
             "sequence with ESMFold\n"))

    if is_diffdock:
        parts.append(
            "# DiffDock-L runs from its OWN env (chemflow diffdock-env install); "
            "paths are auto-detected:\n"
            '# diffdock_python: "/path/to/envs/diffdock/bin/python"\n'
            '# diffdock_dir: "/path/to/DiffDock"\n')
        parts.append(
            f"diffdock_samples: {int(diffdock_samples)}            "
            "# poses per ligand (the best by confidence is kept)\n"
            if diffdock_samples else
            "# diffdock_samples: 10           # poses per ligand (confidence ranks them)\n")
        parts.append(
            f"diffdock_inference_steps: {int(diffdock_steps)}     "
            "# denoising (reverse-diffusion) steps; default 20\n"
            if diffdock_steps else
            "# diffdock_inference_steps: 20   # denoising (reverse-diffusion) steps\n")
        parts.append(
            f"diffdock_batch_size: {int(diffdock_batch_size)}       "
            "# GPU batch over one ligand's poses (default 10)\n"
            if diffdock_batch_size else
            "# diffdock_batch_size: 10      # GPU batch over one ligand's poses "
            "(default 10); only helps when poses > batch\n")
        parts.append(
            "diffdock_trajectory: true      # save the diffusion trajectory: "
            "rank<k>_reverseprocess.pdb (multi-frame, ligand only)\n"
            if diffdock_trajectory else
            "# diffdock_trajectory: true    # save the diffusion trajectory "
            "(multi-frame PDB per pose)\n")
        parts.append('# diffdock_model_dir: "/path/to/DiffDock/workdir"\n')

    if is_gnina:
        parts.append(_gnina_block(
            engine=engine, mode=gnina_mode, exhaustiveness=gnina_exhaustiveness,
            num_modes=gnina_num_modes, cnn_scoring=gnina_cnn_scoring, cnn=gnina_cnn,
            scoring=gnina_scoring, autobox_ligand=gnina_autobox_ligand,
            autobox_add=gnina_autobox_add, pose_sort_order=gnina_pose_sort_order,
            whole_receptor=gnina_whole_receptor, no_gpu=gnina_no_gpu, binary=gnina_binary,
            input_poses=gnina_input_poses, complex_pdb=gnina_complex_pdb,
            ligand_resname=gnina_ligand_resname, ligand_chain=gnina_ligand_chain,
            ligand_template=gnina_ligand_template_smiles))

    parts.append("\n")
    if is_gnina:
        parts.append("# GNINA never reads the sequence (it docks into receptor_pdb above);\n"
                     "# this block only satisfies config validation.\n")
    parts.append(_format_proteins_block(proteins or [(protein_id, sequence)]))
    parts.append("\n")
    parts.append(ligand_block)
    parts.append("\n")
    # DiffDock docks blind, so a pocket block would be silently ignored there.
    if not is_diffdock:
        parts.append(pocket_block)
        parts.append("\n")
    # Templates and bond/contact constraints are Boltz-2 features.
    if is_boltz:
        parts.append(_format_constraints_block(constraints))
        parts.append("\n")
        parts.append(_format_templates_block(templates))
    return "".join(parts)
