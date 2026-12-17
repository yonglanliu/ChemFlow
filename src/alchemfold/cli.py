"""`alchemfold` CLI — co-folding (protein + ligand) structure prediction.

Standalone from the AlchemForge free-energy package. Currently backed by Boltz-2:

    alchemfold generate [-o cofold.yaml]          # commented example config
    alchemfold boltz validate CONFIG              # check inputs (no Boltz needed)
    alchemfold boltz stage    CONFIG              # write a runner script
    alchemfold boltz run      CONFIG [--dry-run]  # run boltz predict

The predicted complex (PDB/mmCIF) can then feed the OpenMM modeling steps
(`alchemforge openmm modeling build-soluble | build-membrane`) and FEP.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _hpc_preset_names(section: str = "docking") -> list[str]:
    from alchemfold.hpc_config import presets

    return list(presets(section).keys())


def _hpc_default_preset() -> str:
    from alchemfold.hpc_config import default_preset

    return default_preset()


def _hpc_gpu_types() -> list[str]:
    from alchemfold.hpc_config import gpu_types

    return gpu_types()


def _run_cmd(command: list[str], *, dry_run: bool) -> int:
    if dry_run:
        print(" ".join(command))
        return 0
    return subprocess.run(command, check=False).returncode


def _boltz_validate(args: argparse.Namespace) -> int:
    from alchemfold.boltz.config import load_config, validate_config

    conf_path = Path(args.config).expanduser().resolve()
    validate_config(load_config(conf_path))
    print(f"Valid Boltz co-folding configuration: {args.config}")
    return 0


def _boltz_stage(args: argparse.Namespace) -> int:
    from alchemfold.boltz.config import (
        load_config, stage as stage_boltz, validate_config,
    )
    conf_path = Path(args.config).expanduser().resolve()
    conf = load_config(conf_path)
    validate_config(conf)
    runner, _ = stage_boltz(conf_path, Path(getattr(conf, "workdir", conf_path.parent)))
    print(f"Wrote co-folding runner: {runner}")
    print(f"Run it with: bash {runner} {conf_path}")
    return 0


def _boltz_run(args: argparse.Namespace) -> int:
    conf_path = Path(args.config).expanduser().resolve()
    # Validate with the light config layer before importing the Boltz backend.
    from alchemfold.boltz.config import load_config, validate_config

    validate_config(load_config(conf_path))
    command = [sys.executable, "-m", "alchemfold.boltz.run", "--config", str(conf_path)]
    if args.dry_run:
        command.append("--dry-run")
    return _run_cmd(command, dry_run=False)


def _generate(args: argparse.Namespace) -> int:
    from alchemfold.boltz.config import default_yaml_text

    text = default_yaml_text(
        protein_id=args.protein_id,
        ligand_id=args.ligand_id,
        sequence=args.sequence or "PUT_YOUR_PROTEIN_SEQUENCE_HERE",
        smiles=args.smiles or "CCO",
        predict_affinity=not args.no_affinity,
    )
    output = Path(args.output) if args.output else Path("cofold_boltz.yaml")
    output = output.expanduser()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {output} (use --force)",
              file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Wrote commented co-folding config: {output}")
    print(f"Edit it, then: alchemfold boltz run {output}")
    return 0


def _dock_validate(args: argparse.Namespace) -> int:
    from alchemfold.dock_config import load_config, validate_config

    conf_path = Path(args.config).expanduser().resolve()
    conf = load_config(conf_path)
    validate_config(conf)
    print(f"Valid {conf.engine} docking configuration: {args.config}")
    return 0


def _dock_stage(args: argparse.Namespace) -> int:
    from alchemfold.dock_config import (
        load_config, stage as stage_dock, stage_slurm, validate_config,
    )
    conf_path = Path(args.config).expanduser().resolve()
    conf = load_config(conf_path)
    validate_config(conf)
    workdir = Path(getattr(conf, "workdir", conf_path.parent))
    if args.target == "hpc":
        script, _ = stage_slurm(
            conf_path, workdir,
            preset=args.hpc_preset,
            partition=args.partition,
            account=args.account,
            gpu_type=args.gpu_type,
            cpus_per_task=args.cpus_per_task,
            mem=args.mem,
            conda_env=args.conda_env,
        )
        print(f"Wrote SLURM submit script ({args.hpc_preset}): {script}")
        print(f"Submit it with: sbatch {script}")
    else:
        runner, _ = stage_dock(conf_path, workdir)
        print(f"Wrote docking runner: {runner}")
        print(f"Run it with: bash {runner} {conf_path}")
    return 0


def _dock_run(args: argparse.Namespace) -> int:
    conf_path = Path(args.config).expanduser().resolve()
    from alchemfold.dock_config import load_config, validate_config

    validate_config(load_config(conf_path))
    command = [sys.executable, "-m", "alchemfold.dock_run", "--config", str(conf_path)]
    if args.dry_run:
        command.append("--dry-run")
    return _run_cmd(command, dry_run=False)


_ENGINE_EXECUTABLES = {"boltz": "boltz", "chai": "chai-lab"}


def _add_gnina_arguments(parser) -> None:
    """GNINA options shared by ``dock generate`` and ``screen generate``.

    Everything here maps 1:1 onto a ``gnina_*`` config key, so the generated YAML stays
    the single source of truth and the flags are just a convenience. Options GNINA has
    but ChemFlow does not model are reachable through ``--gnina-extra-args``.
    """
    group = parser.add_argument_group(
        "GNINA (engine: gnina)",
        "CNN-scored docking inside a box. Needs --receptor-pdb and a box: "
        "--gnina-autobox-ligand, --gnina-center/--gnina-size, a --pocket block, "
        "or --gnina-whole-receptor.")
    group.add_argument("--gnina-mode", choices=["dock", "minimize", "score"], default="dock",
                       help="dock = search in the box; minimize/score = RESCORE existing "
                            "poses (cheap CNN rescoring of Boltz/Chai/DiffDock output)")
    group.add_argument("--gnina-input-poses", default=None,
                       help="3D pose file to rescore (modes minimize/score) — the "
                            "'pv' shape: this plus --receptor-pdb")
    group.add_argument("--gnina-complex", default=None, metavar="PDB",
                       help="Rescore from ONE receptor+ligand complex PDB; needs "
                            "--gnina-ligand-resname. ChemFlow splits it into a receptor "
                            "and a ligand for you")
    group.add_argument("--gnina-ligand-resname", default=None, metavar="RES",
                       help="Residue name of the ligand inside --gnina-complex "
                            "(e.g. LIG, 8HW)")
    group.add_argument("--gnina-ligand-chain", default=None, metavar="CHAIN",
                       help="Chain of that ligand, when the resname occurs more than once")
    group.add_argument("--gnina-ligand-template", default=None, metavar="SMILES",
                       help="SMILES of the ligand, used to restore the bond orders a PDB "
                            "cannot store (recommended: they feed GNINA's atom typing)")
    group.add_argument("--gnina-keep-waters", action="store_true",
                       help="Keep HOH in the receptor when splitting a complex")
    group.add_argument("--gnina-autobox-ligand", default=None,
                       help="Reference/crystal ligand file defining the binding box")
    group.add_argument("--gnina-autobox-add", type=float, default=None,
                       help="Padding in Angstrom around the reference ligand (default 4)")
    group.add_argument("--gnina-center", default=None, metavar="X,Y,Z",
                       help="Explicit box centre, e.g. 12.5,-3.0,20.1")
    group.add_argument("--gnina-size", default=None, metavar="X,Y,Z",
                       help="Explicit box size in Angstrom (one number = a cube)")
    group.add_argument("--gnina-whole-receptor", action="store_true",
                       help="Blind docking over the entire receptor (slow, less accurate)")
    group.add_argument("--gnina-exhaustiveness", type=int, default=None,
                       help="Monte-Carlo chains (default 8; 16-32 is more thorough)")
    group.add_argument("--gnina-num-modes", type=int, default=None,
                       help="Poses reported per ligand (default 9)")
    group.add_argument("--gnina-scoring",
                       choices=["default", "vina", "vinardo", "ad4_scoring", "dkoes_scoring"],
                       default=None, help="Empirical scoring function driving the search")
    group.add_argument("--gnina-cnn-scoring",
                       choices=["none", "rescore", "refinement", "metrorescore",
                                "metrorefine", "all"],
                       default=None,
                       help="Where the CNN is used: none (fastest) | rescore (default) | "
                            "refinement (~10x slower) | all (~1000x, not recommended)")
    group.add_argument("--gnina-cnn", default=None,
                       help="Built-in CNN model/ensemble, e.g. fast (big screens) or "
                            "default1.0 (the GNINA 1.0 ensemble)")
    group.add_argument("--gnina-pose-sort-order",
                       choices=["CNNscore", "CNNaffinity", "Energy"], default=None,
                       help="Orders the pose pool before the redundancy filter and the "
                            "num_modes cutoff. CNNaffinity ranks compounds best")
    group.add_argument("--gnina-cpu", type=int, default=None, help="CPU threads for the search")
    group.add_argument("--gnina-no-gpu", action="store_true",
                       help="Force CPU (pair with --gnina-cnn-scoring none for big screens)")
    group.add_argument("--gnina-binary", default=None,
                       help="Path to the gnina wrapper (auto-detected from "
                            "`chemflow install gnina`)")
    group.add_argument("--gnina-extra-args", default=None,
                       help="Extra GNINA flags appended verbatim")


def _xyz(value, flag: str):
    """Parse ``"x,y,z"`` (or a single number) into a tuple, or return None."""
    if value in (None, ""):
        return None
    parts = [p for p in str(value).replace(" ", ",").split(",") if p]
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise SystemExit(f"{flag}: expected numbers, got {value!r}") from None
    if len(numbers) == 1:
        return (numbers[0], numbers[0], numbers[0])
    if len(numbers) != 3:
        raise SystemExit(f"{flag}: expected X,Y,Z (or one number), got {value!r}")
    return tuple(numbers)


def _gnina_yaml_kwargs(args) -> dict:
    """Map the ``--gnina-*`` flags onto :func:`default_yaml_text` keyword arguments."""
    if getattr(args, "engine", "") != "gnina":
        return {}
    return {
        "gnina_mode": getattr(args, "gnina_mode", "dock"),
        "gnina_input_poses": getattr(args, "gnina_input_poses", None),
        "gnina_complex_pdb": getattr(args, "gnina_complex", None),
        "gnina_ligand_resname": getattr(args, "gnina_ligand_resname", None),
        "gnina_ligand_chain": getattr(args, "gnina_ligand_chain", None),
        "gnina_ligand_template_smiles": getattr(args, "gnina_ligand_template", None),
        "gnina_keep_waters": bool(getattr(args, "gnina_keep_waters", False)),
        "gnina_exhaustiveness": getattr(args, "gnina_exhaustiveness", None),
        "gnina_num_modes": getattr(args, "gnina_num_modes", None),
        "gnina_cnn_scoring": getattr(args, "gnina_cnn_scoring", None),
        "gnina_cnn": getattr(args, "gnina_cnn", None),
        "gnina_scoring": getattr(args, "gnina_scoring", None),
        "gnina_autobox_ligand": getattr(args, "gnina_autobox_ligand", None),
        "gnina_autobox_add": getattr(args, "gnina_autobox_add", None),
        "gnina_pose_sort_order": getattr(args, "gnina_pose_sort_order", None),
        "gnina_whole_receptor": bool(getattr(args, "gnina_whole_receptor", False)),
        "gnina_no_gpu": bool(getattr(args, "gnina_no_gpu", False)),
        "gnina_binary": getattr(args, "gnina_binary", None),
    }


def _apply_copies(proteins, copies: int, first_id: str = "A"):
    """Repeat a single protein record N times as chains A, B, C ...

    Homo-oligomers (an ion channel tetramer, say) otherwise need the same
    sequence pasted N times into the FASTA. Only meaningful for a single
    record; with several, the file already defines the chains.
    """
    copies = int(copies or 1)
    if copies <= 1 or not proteins:
        return proteins
    if len(proteins) > 1:
        print(f"--copies {copies} ignored: the input already defines "
              f"{len(proteins)} chains", file=sys.stderr)
        return proteins
    sequence = proteins[0][1]
    start = ord(str(first_id or "A")[0].upper())
    repeated = [(chr(start + i), sequence) for i in range(copies)]
    print(f"Homo-{copies}mer: chains {', '.join(c for c, _ in repeated)} "
          f"({len(sequence)} residues each, {len(sequence) * copies} total)")
    return repeated


def _resolve_engine_command(args, engine: str) -> str | None:
    """Turn --<engine>-command / --<engine>-env into an absolute path (or None).

    One conda env per engine now (``boltz``, ``chai``, ``diffdock``), so the
    name the user types is resolved here to the executable inside that env.
    None means "leave the default": the runner then resolves the bare name
    itself, preferring the sibling env named after the engine.
    """
    executable = _ENGINE_EXECUTABLES.get(engine)
    if not executable:
        return None
    explicit = getattr(args, f"{engine}_command", None)
    if explicit:
        return str(Path(explicit).expanduser())
    env_name = getattr(args, f"{engine}_env", None)
    if not env_name:
        return None

    from alchemfold._exec import conda_env_executable

    path = conda_env_executable(env_name, executable)
    if path:
        return path
    # Writing a guessed path would fail confusingly at run time; say so and let
    # the sibling-env search handle it.
    print(f"Note: no {executable} found in a conda env named '{env_name}' from "
          f"here. Leaving {engine}_command at the default — if the env exists on "
          f"the compute node it will still be found, otherwise install it with "
          f"`chemflow {engine}-env install`.", file=sys.stderr)
    return None


def _sequence_from_pdb(args: argparse.Namespace, proteins):
    """Fill the protein sequence from --sequence-pdb / --sequence-from-template.

    Only when no sequence was given otherwise. Returns ``(proteins, rc)``: ``rc`` is a
    non-zero exit code on error (already printed), else 0/None.
    """
    seq_pdb = getattr(args, "sequence_pdb", None)
    if not ((seq_pdb or getattr(args, "sequence_from_template", False))
            and proteins is None and not args.sequence):
        return proteins, 0
    from alchemfold.boltz.template_prep import extract_sequence

    tpl = getattr(args, "template", None)
    tpl = [tpl] if isinstance(tpl, (str, Path)) else list(tpl or [])
    src_pdb = seq_pdb or (tpl[0] if tpl else None)
    if not src_pdb:
        print("--sequence-from-template needs --template <pdb/cif>", file=sys.stderr)
        return proteins, 1
    if seq_pdb:
        chains = getattr(args, "sequence_pdb_chains", None)
    else:
        chains = getattr(args, "template_keep_chains", None)
        if args.engine != "boltz":
            print("--sequence-from-template needs engine boltz (templates are Boltz-2 "
                  "only); use --sequence-pdb instead", file=sys.stderr)
            return proteins, 1
    try:
        seqs = extract_sequence(Path(src_pdb).expanduser(), chains)
    except Exception as exc:
        print(f"cannot read sequence from {src_pdb}: {exc}", file=sys.stderr)
        return proteins, 1
    ids = [getattr(args, "protein_id", "A")] if len(seqs) == 1 else [
        chr(ord("A") + i) for i in range(len(seqs))]
    proteins = list(zip(ids, seqs.values()))
    print("Sequence taken from " + Path(src_pdb).name + ": "
          + ", ".join(f"chain {i} = file chain {c} ({len(s)} res)"
                      for (i, s), c in zip(proteins, seqs)))
    if len(proteins) == 1:
        args.sequence = proteins[0][1]
    return proteins, 0


def _dock_generate(args: argparse.Namespace) -> int:
    from alchemfold.dock_config import (
        _parse_constraints,
        _parse_templates,
        default_cache_dir,
        default_yaml_text,
        parse_fasta,
        parse_sequences_text,
    )

    proteins = None
    if getattr(args, "sequence_file", None):
        proteins = parse_fasta(Path(args.sequence_file).expanduser(), first_id=args.protein_id)
        print(f"Read {len(proteins)} sequence(s) from {args.sequence_file}: "
              f"chains {', '.join(c for c, _ in proteins)}")
    elif args.sequence:
        # --sequence may hold one sequence, several (blank-line separated), or FASTA
        # text → one protein chain each.
        parsed = parse_sequences_text(args.sequence, first_id=args.protein_id)
        if len(parsed) > 1:
            proteins = parsed
            print(f"Parsed {len(parsed)} sequences → chains "
                  f"{', '.join(c for c, _ in parsed)}")
        elif len(parsed) == 1:
            args.sequence = parsed[0][1]  # cleaned single sequence (drop header/wrapping)

    proteins, rc = _sequence_from_pdb(args, proteins)
    if rc:
        return rc

    if getattr(args, "copies", 1) and int(getattr(args, "copies", 1)) > 1:
        if proteins is None and args.sequence:
            proteins = [(args.protein_id, args.sequence)]
        proteins = _apply_copies(proteins, args.copies, args.protein_id)

    templates = _parse_templates(
        getattr(args, "template", None),
        chains=getattr(args, "template_chains", None),
        template_chains=getattr(args, "template_ids", None),
        force=bool(getattr(args, "template_force", False)),
        threshold=getattr(args, "template_threshold", None),
        keep_chains=getattr(args, "template_keep_chains", None),
    )
    if templates:
        if args.engine != "boltz":
            print(f"--template is a Boltz-2 feature; engine '{args.engine}' does not "
                  "support structural templates", file=sys.stderr)
            return 1
        missing = [t["cif"] for t in templates if not Path(t["cif"]).is_file()]
        if missing:
            print("template file(s) not found: " + ", ".join(missing), file=sys.stderr)
            return 1
        forced = " (forced, threshold " + f"{templates[0]['threshold']:g} A)" if templates[0].get("force") else ""
        print(f"Templating on {len(templates)} structure(s){forced}: "
              + ", ".join(Path(t["cif"]).name for t in templates))

    try:
        constraints = _parse_constraints(
            bonds=getattr(args, "bond", None),
            contacts=getattr(args, "contact", None),
            contact_max_distance=getattr(args, "contact_max_distance", 5.0),
            contact_force=bool(getattr(args, "contact_force", False)),
            default_chain=args.protein_id,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if constraints:
        if args.engine != "boltz":
            print(f"--bond/--contact are Boltz-2 features; engine '{args.engine}' does "
                  "not support them", file=sys.stderr)
            return 1
        bonds = sum(1 for c in constraints if "bond" in c)
        contacts = len(constraints) - bonds
        parts = [f"{bonds} covalent bond(s)" if bonds else "",
                 f"{contacts} contact restraint(s)" if contacts else ""]
        print("Constraints: " + ", ".join(p for p in parts if p))

    library = getattr(args, "library", None)
    if library:
        # Ligands from an established catalog: sample N of them into a .smi next to the
        # config and dock that file (the catalogs are far too big to dock whole).
        from alchemfold.dock_config import _sanitize_id, _split_smiles_line
        from alchemfold.screen import _sample_stream
        from alchemfold.screen_config import find_library_files

        n_lig = int(getattr(args, "max_ligands", 0) or 0)
        if n_lig <= 0:
            print("--library needs --max-ligands N (> 0): the catalogs are huge, so a subset "
                  "is sampled", file=sys.stderr)
            return 1
        files = find_library_files(library)
        if not files:
            print(f"No files found for library '{library}' under screen_db/ "
                  "(set CHEMFLOW_SCREEN_DB or place the catalog there)", file=sys.stderr)
            return 1
        mode = getattr(args, "sample", "head") or "head"
        print(f"Sampling {n_lig} ligand(s) ({mode}) from {library} ({len(files)} file(s)) ...")
        picked = _sample_stream(files, n_lig, mode, int(getattr(args, "sample_seed", 1)))
        if args.output:
            lib_out = Path(args.output)
        elif args.jobname:
            lib_out = Path(args.jobname) / "docking.yaml"
        else:
            lib_out = Path("docking.yaml")
        lib_out = lib_out.expanduser()
        lib_out.parent.mkdir(parents=True, exist_ok=True)
        lig_path = lib_out.parent / f"ligands_{library}.smi"
        rows = []
        for k, (f, line) in enumerate(picked, start=1):
            cx = str(f).lower().replace(".bz2", "").replace(".gz", "").endswith(".cxsmiles")
            smi, name = _split_smiles_line(line, cx)
            if smi:
                rows.append(f"{smi}\t{_sanitize_id(name, f'lig{k}')}")
        if not rows:
            print(f"Could not read any ligands from {library}", file=sys.stderr)
            return 1
        lig_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} ligand(s): {lig_path}")
        args.ligand_file = str(lig_path)

    text = default_yaml_text(
        engine=args.engine,
        protein_id=args.protein_id,
        ligand_id=args.ligand_id,
        out_dir=("predictions" if args.jobname else "docking_output"),
        jobname=(args.jobname or ""),
        sequence=args.sequence or "PUT_YOUR_PROTEIN_SEQUENCE_HERE",
        proteins=proteins,
        smiles=args.smiles or "CCO",
        with_pocket=args.pocket,
        pocket_binder=args.pocket_binder,
        pocket_max_distance=args.pocket_max_distance,
        pocket_contacts=args.pocket_contacts,
        pocket_force=bool(getattr(args, "pocket_force", False)),
        # absolute: the config may live in a job subfolder, and paths resolve from the config's folder
        ligand_file=(str(Path(args.ligand_file).expanduser().resolve()) if args.ligand_file else None),
        ligand_file_format=args.ligand_file_format,
        cache_dir=args.cache_dir or default_cache_dir(),
        diffusion_samples=args.diffusion_samples,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        no_kernels=not args.kernels,
        boltz_command=_resolve_engine_command(args, "boltz"),
        chai_command=_resolve_engine_command(args, "chai"),
        use_msa_server=args.use_msa_server,
        predict_affinity=args.predict_affinity,
        affinity_binder=args.affinity_binder,
        receptor_pdb=(str(Path(args.receptor_pdb).expanduser().resolve()) if args.receptor_pdb else None),
        diffdock_samples=args.diffdock_samples if args.engine == "diffdock" else None,
        diffdock_steps=args.diffdock_steps if args.engine == "diffdock" else None,
        diffdock_trajectory=bool(args.diffdock_trajectory and args.engine == "diffdock"),
        diffdock_batch_size=args.diffdock_batch_size if args.engine == "diffdock" else None,
        templates=templates,
        constraints=constraints,
        **_gnina_yaml_kwargs(args),
    )
    if args.output:
        output = Path(args.output)
    elif args.jobname:
        output = Path(args.jobname) / "docking.yaml"   # the config lives IN the job folder
    else:
        output = Path("docking.yaml")
    output = output.expanduser()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {output} (use --force)", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Wrote commented docking config ({args.engine}): {output}")
    print(f"Edit it, then: alchemfold dock run {output}")
    return 0


def _screen_generate(args: argparse.Namespace) -> int:
    from alchemfold.dock_config import parse_fasta, parse_sequences_text
    from alchemfold.screen_config import default_yaml_text

    proteins = None
    if getattr(args, "sequence_file", None):
        proteins = parse_fasta(Path(args.sequence_file).expanduser())
        print(f"Read {len(proteins)} sequence(s) from {args.sequence_file}: "
              f"chains {', '.join(c for c, _ in proteins)}")
    elif args.sequence:
        parsed = parse_sequences_text(args.sequence)
        if len(parsed) > 1:
            proteins = parsed
            print(f"Parsed {len(parsed)} sequences → chains "
                  f"{', '.join(c for c, _ in parsed)}")
        elif len(parsed) == 1:
            args.sequence = parsed[0][1]

    # SLURM resources: screening preset (env/hpc.yaml `screening:`) then CLI overrides.
    proteins, rc = _sequence_from_pdb(args, proteins)
    if rc:
        return rc

    # Receptor steering applied to every shard (Boltz-2 template / constraints; pocket).
    from alchemfold.dock_config import _parse_constraints, _parse_templates

    templates = _parse_templates(
        getattr(args, "template", None),
        chains=getattr(args, "template_chains", None),
        template_chains=getattr(args, "template_ids", None),
        force=bool(getattr(args, "template_force", False)),
        threshold=getattr(args, "template_threshold", None),
        keep_chains=getattr(args, "template_keep_chains", None),
    )
    if templates:
        if args.engine != "boltz":
            print(f"--template is a Boltz-2 feature; engine '{args.engine}' does not "
                  "support structural templates", file=sys.stderr)
            return 1
        missing = [t["cif"] for t in templates if not Path(t["cif"]).is_file()]
        if missing:
            print("template file(s) not found: " + ", ".join(missing), file=sys.stderr)
            return 1
    try:
        constraints = _parse_constraints(
            bonds=getattr(args, "bond", None),
            contacts=getattr(args, "contact", None),
            contact_max_distance=getattr(args, "contact_max_distance", 5.0),
            contact_force=bool(getattr(args, "contact_force", False)),
            default_chain="A",
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if constraints and args.engine != "boltz":
        print(f"--bond/--contact are Boltz-2 features; engine '{args.engine}' does not "
              "support them", file=sys.stderr)
        return 1
    from alchemfold import hpc_config

    preset_name = args.hpc_preset or hpc_config.default_preset("screening")
    res = hpc_config.preset_resources(preset_name, "screening")
    slurm = {
        "partition": res["partition"], "account": res["account"], "nodes": res["nodes"],
        "gpus_per_task": res["gpus_per_node"], "gpu_type": res["gpu_type"],
        "cpus_per_task": res["cpus_per_task"], "mem": res["mem"], "time": res["time"],
        "conda_env": res["conda_env"],
    }
    if args.gpus_per_task is not None:
        slurm["gpus_per_task"] = args.gpus_per_task
    if args.gpu_type is not None:
        slurm["gpu_type"] = args.gpu_type
    # Shard jobs activate slurm.conda_env and run `python -m alchemfold...`, so
    # that env must be the one holding ChemFlow/AlchemFold — NOT the engine env.
    # Each engine's executable is resolved by absolute path from its own env
    # (boltz / chai / diffdock), so nothing here needs to change per engine.
    n_shards = args.n_shards if args.n_shards is not None else res["shards"]
    lig_files = [str(Path(f).expanduser().resolve()) for f in (args.ligand_files or [])] or None
    if args.library == "custom" and not lig_files:
        print("--library custom requires --ligand-files", file=sys.stderr)
        return 1
    if args.library == "enamine_real" and args.max_ligands <= 0:
        print("Note: Enamine REAL is billions of ligands — set --max-ligands "
              "(e.g. 10000) or Validate will refuse it.", file=sys.stderr)

    text = default_yaml_text(
        engine=args.engine,
        library=args.library,
        sequence=args.sequence or "PUT_YOUR_PROTEIN_SEQUENCE_HERE",
        proteins=proteins,
        ligand_files=lig_files,
        max_ligands=args.max_ligands,
        sample=args.sample,
        n_shards=n_shards,
        shard_size=0 if n_shards else 1000,
        slurm=slurm,
        jobname=args.jobname or "",
        cleanup=args.cleanup,
        predict_affinity=args.predict_affinity and args.engine == "boltz",
        no_kernels=not (args.kernels and args.engine == "boltz"),
        boltz_command=(_resolve_engine_command(args, "boltz") if args.engine == "boltz" else None),
        chai_command=(_resolve_engine_command(args, "chai") if args.engine == "chai" else None),
        rank_metric=args.rank_metric,
        receptor_pdb=(str(Path(args.receptor_pdb).expanduser().resolve()) if args.receptor_pdb else None),
        diffdock_samples=args.diffdock_samples,
        diffdock_steps=args.diffdock_steps,
        diffdock_trajectory=bool(args.diffdock_trajectory),
        diffdock_batch_size=args.diffdock_batch_size,
        **_gnina_yaml_kwargs(args),
        templates=templates,
        constraints=constraints,
        pocket_contacts=getattr(args, "pocket_contacts", None),
        pocket_max_distance=getattr(args, "pocket_max_distance", 6.0),
        pocket_force=bool(getattr(args, "pocket_force", False)),
        diffusion_samples=getattr(args, "diffusion_samples", None) or 1,
        recycling_steps=getattr(args, "recycling_steps", None) or 3,
        sampling_steps=getattr(args, "sampling_steps", None) or 200,
    )
    print(f"SLURM preset {preset_name}: {n_shards or 'size-based'} shard(s) x "
          f"{slurm['gpus_per_task']} GPU(s)"
          + (f" ({slurm['gpu_type']})" if slurm["gpu_type"] else ""))
    if args.output:
        output = Path(args.output)
    elif args.jobname:
        output = Path(args.jobname) / "screen.yaml"   # config lives in the job folder
    else:
        output = Path("screen.yaml")
    output = output.expanduser()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {output} (use --force)", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Wrote commented screening config ({args.engine}): {output}")
    print(f"Edit it (add ligand_files + sequence), then: alchemfold screen stage {output}")
    return 0


def _screen_validate(args: argparse.Namespace) -> int:
    from alchemfold.screen_config import load_config, validate_config

    conf_path = Path(args.config).expanduser().resolve()
    validate_config(load_config(conf_path))
    print(f"Valid screening configuration: {args.config}")
    return 0


def _screen_stage(args: argparse.Namespace) -> int:
    from alchemfold.screen import stage

    return stage(Path(args.config).expanduser().resolve())


def _trajectory_fix(args: argparse.Namespace) -> int:
    from alchemfold.diffdock.traj import clean_file

    dst, info = clean_file(args.trajectory.expanduser(), args.output.expanduser() if args.output else None)
    print(f"Wrote {dst}: {info['frames_out']} frame(s) (from {info['frames_in']}), "
          f"{info['dropped_hydrogens']} frozen hydrogen(s) removed, "
          f"{'frames reordered to random start -> final pose' if info['reordered'] else 'frame order unchanged'}")
    return 0


def _template_prep(args: argparse.Namespace) -> int:
    from alchemfold.boltz.template_prep import extract_sequence, pdb_to_template_cif

    src = args.structure.expanduser()
    if not args.output and not args.sequence:
        args.sequence = True
    if args.sequence:
        for chain, seq in extract_sequence(src, args.chains).items():
            print(f">{chain}|{len(seq)} residues\n{seq}")
    if args.output:
        sizes = pdb_to_template_cif(src, args.output.expanduser(), args.chains)
        print(f"Wrote {args.output}: " + ", ".join(f"chain {c} {n} res" for c, n in sizes.items()))
    return 0


def _gpu_test(args: argparse.Namespace) -> int:
    from alchemfold.gpu_test import run

    return run(args)


def _screen_clean(args: argparse.Namespace) -> int:
    from alchemfold.screen import cleanup

    return cleanup(args.config, force=args.force)


def _screen_status(args: argparse.Namespace) -> int:
    from alchemfold.screen import status

    return status(args.config)


def _screen_rank(args: argparse.Namespace) -> int:
    from alchemfold.screen import rank

    return rank(Path(args.config).expanduser().resolve())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alchemfold",
        description="Co-folding (protein + ligand) structure prediction and docking",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser(
        "generate", help="Write a fully-commented example co-folding config YAML",
    )
    generate.add_argument("-o", "--output", type=Path,
                          help="Output YAML path (default: cofold_boltz.yaml)")
    generate.add_argument("--protein-id", default="A", help="Protein chain id")
    generate.add_argument("--ligand-id", default="L", help="Ligand chain id")
    generate.add_argument("--sequence", default=None, help="Protein sequence to pre-fill")
    generate.add_argument("--smiles", default=None, help="Ligand SMILES to pre-fill")
    generate.add_argument("--no-affinity", action="store_true",
                          help="Do not enable Boltz-2 affinity prediction")
    generate.add_argument("--force", action="store_true",
                          help="Overwrite an existing file")
    generate.set_defaults(func=_generate)

    boltz = commands.add_parser("boltz", help="Boltz-2 co-folding engine")
    engine = boltz.add_subparsers(dest="boltz_command", required=True)

    validate = engine.add_parser("validate", help="Validate the co-folding config")
    validate.add_argument("config", type=Path, help="Co-folding YAML config")
    validate.set_defaults(func=_boltz_validate)

    stage_cmd = engine.add_parser("stage", help="Write a runner script")
    stage_cmd.add_argument("config", type=Path, help="Co-folding YAML config")
    stage_cmd.set_defaults(func=_boltz_stage)

    run = engine.add_parser("run", help="Run boltz predict now (requires Boltz-2)")
    run.add_argument("config", type=Path, help="Co-folding YAML config")
    run.add_argument("--dry-run", action="store_true",
                     help="Write Boltz input + print the command without running")
    run.set_defaults(func=_boltz_run)

    # --- Multi-engine docking (Boltz-2 / Chai-1) ---
    dock = commands.add_parser(
        "dock",
        help="Multi-engine docking / co-folding (choose Boltz-2 or Chai-1)",
    )
    dock_commands = dock.add_subparsers(dest="dock_command", required=True)

    dgen = dock_commands.add_parser(
        "generate", help="Write a commented docking config for a chosen engine"
    )
    dgen.add_argument("--engine", choices=["boltz", "chai", "diffdock", "gnina"],
                      default="boltz",
                      help="Docking / co-folding engine (default: boltz)")
    dgen.add_argument("-o", "--output", type=Path,
                      help="Output YAML path (default: docking.yaml)")
    dgen.add_argument("--copies", type=int, default=1,
                      help="repeat a single sequence N times as chains A, B, C … "
                           "(e.g. 4 for a homotetrameric ion channel)")
    dgen.add_argument("--protein-id", default="A", help="Protein chain id")
    dgen.add_argument("--jobname", default=None,
                      help="Job name: EVERYTHING (config, engine inputs, scripts, logs, predictions) is "
                           "written under <workdir>/<jobname>/, config included (-o defaults to "
                           "<jobname>/docking.yaml)")
    dgen.add_argument("--ligand-id", default="L", help="Ligand chain id")
    dgen.add_argument("--receptor-pdb", default=None,
                      help="Receptor structure (PDB) — required for engines diffdock and gnina")
    dgen.add_argument("--diffdock-samples", type=int, default=None,
                      help="engine diffdock: poses sampled per ligand (default 10)")
    dgen.add_argument("--diffdock-steps", type=int, default=None,
                      help="engine diffdock: denoising (reverse-diffusion) steps (default 20)")
    dgen.add_argument("--diffdock-batch-size", type=int, default=None,
                      help="engine diffdock: GPU batch over one ligand's poses (default 10; only helps "
                           "when --diffdock-samples is larger)")
    dgen.add_argument("--diffdock-trajectory", action="store_true",
                      help="engine diffdock: save the diffusion trajectory of every pose "
                           "(rank<k>_reverseprocess.pdb, multi-frame, ligand only)")
    _add_gnina_arguments(dgen)
    dgen.add_argument("--sequence", default=None, help="Protein sequence to pre-fill")
    dgen.add_argument("--sequence-file", default=None,
                      help="FASTA/.fa file to read the protein sequence(s) from "
                           "(each record becomes a chain A, B, C, …; overrides --sequence)")
    dgen.add_argument("--smiles", default=None, help="Ligand SMILES to pre-fill")
    dgen.add_argument("--library", choices=["enamine_real", "zinc20"], default=None,
                      help="Sample ligands from an established catalog under screen_db/ "
                           "(needs --max-ligands; written to ligands_<library>.smi and docked)")
    dgen.add_argument("--max-ligands", type=int, default=0, metavar="N",
                      help="With --library: how many ligands to sample")
    dgen.add_argument("--sample", choices=["head", "random"], default="head",
                      help="With --library: first N lines (instant) or a uniform random sample "
                           "(decompresses the whole catalog: hours on Enamine REAL)")
    dgen.add_argument("--sample-seed", type=int, default=1, help="Seed for --sample random")
    dgen.add_argument("--ligand-file", default=None,
                      help="Dock ligand(s) from a file instead of --smiles "
                           "(SMILES/.smi, .cxsmiles, CSV, or .sdf; plain or .bz2/.gz)")
    dgen.add_argument("--ligand-file-format", default="auto",
                      choices=["auto", "csv", "smiles", "cxsmiles", "sdf"],
                      help="Format of --ligand-file (default: auto-detect by extension)")
    dgen.add_argument("--pocket", action="store_true",
                      help="Include a binding-site pocket constraint block (placeholder "
                           "residues unless --pocket-contacts is given)")
    dgen.add_argument("--pocket-contacts", default=None,
                      help="Binding-site pocket residues as 'CHAIN:RES' list, e.g. "
                           "'A:123,A:145' (bare numbers use the first protein chain). "
                           "Writes a real pocket constraint.")
    dgen.add_argument("--pocket-binder", default=None,
                      help="Ligand id that binds the pocket (default: the ligand id)")
    dgen.add_argument("--pocket-max-distance", type=float, default=6.0,
                      help="Pocket contact max distance in Angstrom (default: 6.0)")
    dgen.add_argument("--pocket-force", action="store_true",
                      help="Enforce the pocket with a steering potential during diffusion "
                           "instead of using it as a soft feature (Boltz-2)")
    dgen.add_argument("--contact", action="append", default=None, metavar="TOK,TOK[,DIST]",
                      help="Pairwise distance restraint between two tokens, each "
                           "CHAIN:RESIDUE (or CHAIN:ATOM_NAME on a ligand chain), e.g. "
                           "'A:123,L:1' or 'A:123,L:1,4.5'. Repeatable. Boltz-2 only.")
    dgen.add_argument("--contact-max-distance", type=float, default=5.0, metavar="ANGSTROM",
                      help="Default max distance for --contact entries without their own "
                           "third field (default: 5.0)")
    dgen.add_argument("--contact-force", action="store_true",
                      help="Enforce the --contact restraints with a steering potential")
    dgen.add_argument("--bond", action="append", default=None,
                      metavar="CHAIN:RES:ATOM,CHAIN:RES:ATOM",
                      help="Explicit covalent bond between two atoms, e.g. "
                           "'A:123:SG,L:1:C12'. Repeatable. Boltz-2 only.")
    dgen.add_argument("--template", action="append", default=None, metavar="CIF",
                      help="Structural template for the receptor (Boltz-2 only; protein "
                           "chains only). Biases the fold towards a known conformation — "
                           "e.g. an open/active state the model would not sample on its "
                           "own. Repeatable. The ligand pose is still predicted.")
    dgen.add_argument("--template-chains", default=None, metavar="IDS",
                      help="Chains of THIS config to template, e.g. 'A,B,C,D' "
                           "(default: Boltz picks the best matches)")
    dgen.add_argument("--sequence-pdb", default=None, metavar="PDB",
                      help="Take the protein sequence from this PDB/CIF (works for any engine; "
                           "used only when no --sequence/--sequence-file is given)")
    dgen.add_argument("--sequence-pdb-chains", default=None, metavar="IDS",
                      help="Protein chains of --sequence-pdb to use (default: all)")
    dgen.add_argument("--sequence-from-template", action="store_true",
                      help="Take the protein sequence from the first --template PDB/CIF "
                           "(used only when no --sequence/--sequence-file is given)")
    dgen.add_argument("--template-keep-chains", default=None, metavar="IDS",
                      help="Protein chains of the template file to use (default: all)")
    dgen.add_argument("--template-ids", default=None, metavar="IDS",
                      help="Matching chain ids inside the template file, one per "
                           "--template-chains entry (default: best match)")
    dgen.add_argument("--template-force", action="store_true",
                      help="Enforce the template with a steering potential during "
                           "diffusion instead of using it as a soft input feature. Needed "
                           "when the model disprefers the templated conformation.")
    dgen.add_argument("--template-threshold", type=float, default=None, metavar="ANGSTROM",
                      help="How far the backbone may deviate from the template before the "
                           "potential pulls back (default with --template-force: 2.0)")
    dgen.add_argument("--cache-dir", default=None,
                      help="Model/CCD weights cache (boltz --cache / chai CHAI_DOWNLOADS_DIR). "
                           "Point at /data or scratch to avoid the HOME disk quota.")
    dgen.add_argument("--diffusion-samples", type=int, default=1,
                      help="Predicted poses (boltz --diffusion_samples / chai --num-diffn-samples)")
    dgen.add_argument("--recycling-steps", type=int, default=3,
                      help="boltz --recycling_steps / chai --num-trunk-recycles")
    dgen.add_argument("--sampling-steps", type=int, default=200, help="boltz only")
    dgen.add_argument("--kernels", action=argparse.BooleanOptionalAction, default=True,
                      help="Enable Boltz-2's cuequivariance/trifast GPU kernels (default: off "
                           "→ pure-PyTorch). They live in their own env — install it with "
                           "`chemflow install boltz` — because they conflict with chai's "
                           "torch<2.7 pin. With --kernels, a sibling conda env named 'boltz' "
                           "is preferred automatically; use --boltz-env to name another one.")
    dgen.add_argument("--boltz-env", default=None, metavar="NAME",
                      help="Conda env that holds Boltz-2 (default: the sibling env "
                           "named 'boltz', from `chemflow install boltz`). Resolved "
                           "to an absolute boltz_command in the config.")
    dgen.add_argument("--boltz-command", default=None, metavar="PATH",
                      help="Explicit path to the boltz executable (overrides --boltz-env)")
    dgen.add_argument("--chai-env", default=None, metavar="NAME",
                      help="Conda env that holds Chai-1 (default: the sibling env "
                           "named 'chai', from `chemflow install chai`)")
    dgen.add_argument("--chai-command", default=None, metavar="PATH",
                      help="Explicit path to the chai-lab executable (overrides --chai-env)")
    dgen.add_argument("--predict-affinity", action="store_true",
                      help="Boltz-2 only: predict binding affinity (pIC50 = 6 - affinity_pred_value)")
    dgen.add_argument("--affinity-binder", default=None,
                      help="Ligand id to score when --predict-affinity (default: the ligand id)")
    dgen.add_argument("--use-msa-server", action=argparse.BooleanOptionalAction, default=True,
                      help="Compute MSAs via the model's server (needs internet; "
                           "use --no-use-msa-server on offline compute nodes)")
    dgen.add_argument("--force", action="store_true", help="Overwrite an existing file")
    dgen.set_defaults(func=_dock_generate)

    dval = dock_commands.add_parser("validate", help="Validate the docking config")
    dval.add_argument("config", type=Path, help="Docking YAML config")
    dval.set_defaults(func=_dock_validate)

    dstage = dock_commands.add_parser("stage", help="Write a runner script")
    dstage.add_argument("config", type=Path, help="Docking YAML config")
    dstage.add_argument("--target", choices=["localhost", "hpc"], default="localhost",
                        help="localhost: a plain bash runner. hpc: a SLURM submit "
                             "script (single-node single-GPU). (default: localhost)")
    _hpc_presets = list(_hpc_preset_names())
    dstage.add_argument("--hpc-preset", choices=_hpc_presets, default=_hpc_default_preset(),
                        help="HPC walltime preset (used with --target hpc). "
                             f"Choices: {', '.join(_hpc_presets)}")
    dstage.add_argument("--gpu-type", choices=_hpc_gpu_types(), default=None,
                        help="GPU type for --gres (used with --target hpc; overrides "
                             "the preset's gpu_type; '' = any)")
    dstage.add_argument("--partition", default=None, help="SLURM partition (--target hpc)")
    dstage.add_argument("--account", default=None, help="SLURM account (--target hpc)")
    dstage.add_argument("--cpus-per-task", type=int, default=None,
                        help="SLURM --cpus-per-task (--target hpc)")
    dstage.add_argument("--mem", default=None, help="SLURM --mem (--target hpc)")
    dstage.add_argument("--conda-env", default=None,
                        help="conda env to activate in the SLURM job (--target hpc)")
    dstage.set_defaults(func=_dock_stage)

    drun = dock_commands.add_parser("run", help="Run docking now (requires the engine)")
    drun.add_argument("config", type=Path, help="Docking YAML config")
    drun.add_argument("--dry-run", action="store_true",
                      help="Write engine inputs + print the command without running")
    drun.set_defaults(func=_dock_run)

    # --- Virtual screening (shard a library -> SLURM array -> rank) ---
    screen = commands.add_parser(
        "screen",
        help="Virtual screening: shard a ligand library, dock on a SLURM array, rank",
    )
    screen_commands = screen.add_subparsers(dest="screen_command", required=True)

    sgen = screen_commands.add_parser(
        "generate", help="Write a commented screening config for a chosen engine"
    )
    sgen.add_argument("--engine", choices=["boltz", "chai", "diffdock", "gnina"],
                      default="boltz")
    sgen.add_argument("--library", choices=["zinc20", "enamine_real", "custom"], default="zinc20",
                      help="Source ligand catalog (default: zinc20). zinc20/enamine_real "
                           "use the files under screen_db/ unless --ligand-files is given; "
                           "custom needs --ligand-files")
    sgen.add_argument("--receptor-pdb", default=None,
                      help="Receptor structure (PDB) — required for engines diffdock and gnina")
    sgen.add_argument("--diffdock-samples", type=int, default=10,
                      help="engine diffdock: poses sampled per ligand (default 10)")
    sgen.add_argument("--diffdock-steps", type=int, default=20,
                      help="engine diffdock: denoising (reverse-diffusion) steps (default 20)")
    sgen.add_argument("--diffdock-batch-size", type=int, default=None,
                      help="engine diffdock: GPU batch over one ligand's poses (default 10; only helps "
                           "when --diffdock-samples is larger)")
    sgen.add_argument("--diffdock-trajectory", action="store_true",
                      help="engine diffdock: save each ligand's best-pose diffusion trajectory "
                           "(multi-frame PDB) to <job>/trajectories/<id>.pdb")
    _add_gnina_arguments(sgen)
    sgen.add_argument("--jobname", default=None,
                      help="Job name: everything (split library, SLURM scripts, poses, "
                           "results, ranking) is written under <workdir>/<jobname>/")
    sgen.add_argument("--predict-affinity", action=argparse.BooleanOptionalAction, default=False,
                      help="Boltz-2 only: predict binding affinity for every ligand "
                           "(adds affinity_pred_value + affinity_probability_binary)")
    sgen.add_argument("--kernels", action=argparse.BooleanOptionalAction, default=True,
                      help="Boltz-2 only: enable the cuequivariance/trifast GPU kernels "
                           "(default: off → pure-PyTorch). Needs the separate env from "
                           "`chemflow install boltz`; pass --boltz-env so the SLURM "
                           "tasks activate it.")
    sgen.add_argument("--boltz-env", default=None, metavar="NAME",
                      help="Conda env holding Boltz-2 (default: the sibling env 'boltz'); "
                           "resolves boltz_command for the shard jobs")
    sgen.add_argument("--boltz-command", default=None, metavar="PATH",
                      help="Explicit path to the boltz executable (overrides --boltz-env)")
    sgen.add_argument("--chai-env", default=None, metavar="NAME",
                      help="Conda env that holds Chai-1 (default: the sibling env 'chai')")
    sgen.add_argument("--chai-command", default=None, metavar="PATH",
                      help="Explicit path to the chai-lab executable (overrides --chai-env)")
    sgen.add_argument("--rank-metric", default="auto",
                      choices=["auto", "affinity_probability_binary", "affinity_pred_value",
                               "confidence_score", "confidence", "iptm", "ptm", "complex_plddt"],
                      help="Score used to rank hits (default: auto)")
    sgen.add_argument("--cleanup", action=argparse.BooleanOptionalAction, default=True,
                      help="After ranking, delete intermediate files (split library, shard "
                           "work folders) when all ligands finished (default: on)")
    sgen.add_argument("--ligand-files", nargs="+", default=None, metavar="FILE",
                      help="Library file(s) to screen (.smi/.csv/.cxsmiles, .bz2/.gz; "
                           "globs ok). Overrides the catalog's default files")
    sgen.add_argument("--max-ligands", type=int, default=0,
                      help="Dock only this many ligands, sampled from the library "
                           "(0 = all; REQUIRED for Enamine REAL, which is billions)")
    sgen.add_argument("--sample", choices=["random", "head"], default="random",
                      help="How to pick --max-ligands: random (uniform; decompresses the "
                           "whole library — slow on huge files) or head (first N, instant)")
    _scr_presets = list(_hpc_preset_names("screening"))
    sgen.add_argument("--hpc-preset", choices=_scr_presets, default=None,
                      help="SLURM screening preset from env/hpc.yaml (sets walltime, "
                           f"shards, GPUs/task). Choices: {', '.join(_scr_presets)}")
    sgen.add_argument("--n-shards", type=int, default=None,
                      help="Number of shards = parallel GPUs (SLURM array size); "
                           "overrides the preset")
    sgen.add_argument("--gpus-per-task", type=int, default=None,
                      help="GPUs per shard task (>1 enables Boltz DDP); overrides the preset")
    sgen.add_argument("--gpu-type", default=None,
                      help="GPU type for --gres, e.g. a100 ('' = any); overrides the preset")
    sgen.add_argument("-o", "--output", type=Path,
                      help="Output YAML path (default: <jobname>/screen.yaml, or screen.yaml "
                           "without --jobname)")
    sgen.add_argument("--sequence", default=None, help="Receptor sequence to pre-fill")
    # Receptor steering + model settings, applied to every shard of the screen.
    sgen.add_argument("--sequence-pdb", default=None, metavar="PDB",
                      help="Take the receptor sequence from this PDB/CIF")
    sgen.add_argument("--sequence-pdb-chains", default=None, metavar="IDS",
                      help="Protein chains of --sequence-pdb to use (default: all)")
    sgen.add_argument("--template", action="append", default=None, metavar="CIF",
                      help="Receptor template (Boltz-2 only; .cif or .pdb, converted for Boltz)")
    sgen.add_argument("--template-chains", default=None, metavar="IDS")
    sgen.add_argument("--template-keep-chains", default=None, metavar="IDS")
    sgen.add_argument("--template-ids", default=None, metavar="IDS")
    sgen.add_argument("--template-force", action="store_true")
    sgen.add_argument("--template-threshold", type=float, default=None, metavar="ANGSTROM")
    sgen.add_argument("--pocket-contacts", default=None, metavar="CHAIN:RES,...")
    sgen.add_argument("--pocket-max-distance", type=float, default=6.0)
    sgen.add_argument("--pocket-force", action="store_true")
    sgen.add_argument("--contact", action="append", default=None, metavar="TOK,TOK[,DIST]")
    sgen.add_argument("--contact-max-distance", type=float, default=5.0)
    sgen.add_argument("--contact-force", action="store_true")
    sgen.add_argument("--bond", action="append", default=None,
                      metavar="CHAIN:RES:ATOM,CHAIN:RES:ATOM")
    sgen.add_argument("--diffusion-samples", type=int, default=None)
    sgen.add_argument("--recycling-steps", type=int, default=None)
    sgen.add_argument("--sampling-steps", type=int, default=None)
    sgen.add_argument("--sequence-file", default=None,
                      help="FASTA/.fa file to read the receptor sequence(s) from "
                           "(each record becomes a chain A, B, C, …; overrides --sequence)")
    sgen.add_argument("--force", action="store_true", help="Overwrite an existing file")
    sgen.set_defaults(func=_screen_generate)

    sval = screen_commands.add_parser("validate", help="Validate the screening config")
    sval.add_argument("config", type=Path, help="Screening YAML config")
    sval.set_defaults(func=_screen_validate)

    sstage = screen_commands.add_parser(
        "stage", help="Shard the library and write the SLURM array + ranking jobs"
    )
    sstage.add_argument("config", type=Path, help="Screening YAML config")
    sstage.set_defaults(func=_screen_stage)

    sclean = screen_commands.add_parser(
        "clean", help="Delete intermediate files (split library, shard work folders)"
    )
    sclean.add_argument("config", type=Path, help="Screening YAML config")
    sclean.add_argument("--force", action="store_true",
                        help="Clean even if some ligands failed / are missing")
    sclean.set_defaults(func=_screen_clean)

    sstatus = screen_commands.add_parser(
        "status", help="How many compounds have finished, out of the total staged"
    )
    sstatus.add_argument("config", type=Path, help="Screening YAML config")
    sstatus.set_defaults(func=_screen_status)

    srank = screen_commands.add_parser(
        "rank", help="Rank completed screening results and keep the top hits"
    )
    srank.add_argument("config", type=Path, help="Screening YAML config")
    srank.set_defaults(func=_screen_rank)

    # --- Repair an existing DiffDock trajectory (frozen hydrogens, frame order) ---
    tfix = commands.add_parser(
        "trajectory-fix",
        help="Clean a DiffDock rank<k>_reverseprocess.pdb: drop frozen hydrogens, fix frame order")
    tfix.add_argument("trajectory", type=Path, help="DiffDock trajectory PDB")
    tfix.add_argument("-o", "--output", type=Path, default=None,
                      help="Output PDB (default: <name>_clean.pdb next to the input)")
    tfix.set_defaults(func=_trajectory_fix)

    # --- Boltz template prep (PDB -> Boltz-safe CIF, sequence extraction) ---
    tprep = commands.add_parser(
        "template-prep",
        help="Convert a PDB to a Boltz-safe template CIF and/or print its protein sequence(s)")
    tprep.add_argument("structure", type=Path, help="template PDB or mmCIF")
    tprep.add_argument("-o", "--output", type=Path, default=None,
                       help="write the Boltz-safe template CIF here")
    tprep.add_argument("--chains", default="", help="comma list of protein chains to keep (default: all)")
    tprep.add_argument("--sequence", action="store_true",
                       help="print FASTA of the protein chain sequence(s)")
    tprep.set_defaults(func=_template_prep)

    # --- DiffDock batch docking (backend of the active-learning DiffDock gate) ---
    from alchemfold import dock_batch

    dock_batch.add_parser(commands)

    # --- GPU / multi-GPU / tiny-example test (run inside a GPU allocation) ---
    gtest = commands.add_parser(
        "gpu-test",
        help="Check GPUs, multi-GPU srun launch, and optionally run a tiny built-in Boltz screen",
    )
    gtest.add_argument("--gpus", type=int, default=1,
                       help="GPUs per shard to test (>1 also probes the srun/NCCL launch)")
    gtest.add_argument("--boltz", action="store_true",
                       help="Also run a tiny real Boltz screen (4 ligands, 35-residue protein, "
                            "no MSA server) through the normal stage->run->rank path")
    gtest.add_argument("--diffdock", action="store_true",
                       help="Also run a tiny DiffDock-L screen (4 ligands, DiffDock's bundled 1a0q "
                            "receptor) through stage->run->rank; needs `chemflow install diffdock` "
                            "+ `chemflow install diffdock warmup`")
    gtest.add_argument("--affinity", action="store_true",
                       help="With --boltz: also exercise Boltz-2 affinity prediction")
    gtest.add_argument("--submit", action="store_true",
                       help="With --boltz: sbatch the staged array instead of running in the "
                            "current allocation (tests the real submit script)")
    gtest.add_argument("--jobname", default="gpu_test",
                       help="Job folder name for the example (default: gpu_test)")
    gtest.add_argument("--workdir", type=Path, default=Path("."),
                       help="Base folder; the example is written to <workdir>/<jobname>/")
    gtest.add_argument("--boltz-command", default=None, help=argparse.SUPPRESS)
    gtest.set_defaults(func=_gpu_test)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
