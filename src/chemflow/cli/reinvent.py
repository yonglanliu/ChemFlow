"""``chemflow generate reinvent`` — REINVENT4 generative design.

    chemflow generate reinvent generate [--model M] [--run-type T] -o reinvent.yaml
    chemflow generate reinvent validate reinvent.yaml
    chemflow generate reinvent stage    reinvent.yaml     # write the REINVENT TOML
    chemflow generate reinvent run      reinvent.yaml [--dry-run]
    chemflow generate reinvent export   results.csv --top 100 [--sdf]
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from chemflow.generative.reinvent.config import (
    SUPPORTED_MODELS,
    SUPPORTED_RUN_TYPES,
    default_yaml_text,
    load_config,
    validate_config,
)


def _generate(args) -> int:
    text = default_yaml_text(args.model, args.run_type)
    output = Path(args.output).expanduser()
    if output.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {output} (use --force)", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text, encoding="utf-8")
    print(f"Wrote example REINVENT config: {output}")
    return 0


def _validate(args) -> int:
    validate_config(load_config(args.config))
    print(f"Valid REINVENT configuration: {args.config}")
    return 0


def _stage(args) -> int:
    from chemflow.generative.reinvent.run import stage_inputs

    conf = load_config(args.config)
    validate_config(conf)
    toml_path, _ = stage_inputs(conf)
    print(f"Wrote REINVENT TOML: {toml_path}")
    return 0


def _run(args) -> int:
    from chemflow.generative.reinvent.run import run_from_config

    return run_from_config(Path(args.config), dry_run=args.dry_run)


def _export(args) -> int:
    from chemflow.generative.reinvent.export import export_results

    result = export_results(
        args.csv, args.output, top=args.top, min_score=args.min_score, sdf=args.sdf
    )
    print(f"Exported {result['count']} molecules:")
    for key in ("smi", "csv", "sdf"):
        if key in result:
            print(f"  {key}: {result[key]}")
    if args.sdf:
        print(f"  3D-embedded: {result['sdf_count']}/{result['count']}")
    return 0


def _load_head_molecule(file_arg, smiles_arg, label):
    from chemflow.generative.reinvent.linker.heads import load_molecule, mol_from_smiles

    if file_arg and smiles_arg:
        raise ValueError(f"give either --{label}-file or --{label}-smiles, not both")
    if file_arg:
        return load_molecule(file_arg)
    if smiles_arg:
        return mol_from_smiles(smiles_arg)
    raise ValueError(f"--{label}-file or --{label}-smiles is required")


def _print_atoms(mol1, mol2, protein_xyz=None, *, full: bool = False) -> None:
    """Rank both heads' substitutable atoms against the protein and each other."""
    from chemflow.generative.reinvent.linker.exits import (
        format_table, heavy_xyz, rank_exits, suggest_pair,
    )

    limit = 0 if full else 15
    xyz1, xyz2 = heavy_xyz(mol1), heavy_xyz(mol2)
    print(format_table(rank_exits(mol1, protein_xyz=protein_xyz, partner_xyz=xyz2),
                       "head1", limit=limit))
    print()
    print(format_table(rank_exits(mol2, protein_xyz=protein_xyz, partner_xyz=xyz1),
                       "head2", limit=limit))
    if protein_xyz is None or not len(protein_xyz):
        print("\nno --protein given: 'clear' is blank and the ranking is ligand geometry only.")
    print("\nclear = closest protein atom along the exit ray (A; under 3.0 the linker "
          "starts into the protein)")
    print("aim   = how directly that ray points at the other warhead (1 = straight at it, "
          "negative = away)")
    suggestion = suggest_pair(mol1, mol2, protein_xyz=protein_xyz)
    if suggestion is not None:
        print(f"\nsuggested: --atom1 {suggestion.atom1} --atom2 {suggestion.atom2}")
        for note in suggestion.notes:
            print(f"  - {note}")


def _suggest_atoms(mol1, mol2, protein_xyz, atom1, atom2):
    """Fill in whichever of the two attachment atoms was not given.

    An atom the user did give is pinned, so the other is chosen to point at it
    rather than at some better atom they did not pick.

    Picking at all is a real choice, not a default, so it is always said out loud
    with the reasoning -- a silently chosen exit vector that points into the
    protein makes every later fit fail for reasons that look like a
    linker-length problem.
    """
    from chemflow.generative.reinvent.linker.exits import suggest_pair

    suggestion = suggest_pair(mol1, mol2, protein_xyz=protein_xyz,
                              fix1=atom1, fix2=atom2)
    if suggestion is None:
        raise ValueError(
            "--atom1 and --atom2 are required: neither head has an atom carrying a "
            "hydrogen, so there is nowhere to attach a linker (--list-atoms to look)"
        )
    missing = ", ".join(n for n, v in (("--atom1", atom1), ("--atom2", atom2)) if v is None)
    held = "" if atom1 is not None and atom2 is not None else (
        " (holding the atom you gave)" if atom1 is not None or atom2 is not None else "")
    print(f"{missing} not given: chose --atom1 {suggestion.atom1} "
          f"--atom2 {suggestion.atom2} from the protein-conditioned ranking{held}")
    for note in suggestion.notes:
        print(f"  - {note}")
    print("  - re-run with --list-atoms to see the alternatives, or pass the atoms "
          "explicitly to override")
    return suggestion.atom1, suggestion.atom2


def _parse_model_spec(spec: str) -> dict:
    """``NAME=PATH`` or ``NAME=PATH:COLUMN`` -> {"name", "path", "column"}."""
    if "=" not in spec:
        raise ValueError(f"--model expects NAME=PATH[:COLUMN], got {spec!r}")
    name, rest = spec.split("=", 1)
    path, column = rest, "prediction"
    head, sep, tail = rest.rpartition(":")
    if sep and head and "/" not in tail and "\\" not in tail:
        path, column = head, tail
    return {"name": name.strip(), "path": path.strip(), "column": column.strip()}


def _linker_submit(args) -> int:
    """Render an sbatch script for this exact command and queue it."""
    import subprocess

    from hpc import presets

    from chemflow.generative.reinvent.linker import hpc as linker_hpc

    if getattr(args, "list_hpc_presets", False):
        for name in presets.names(linker_hpc.MODULE):
            res = presets.resources(linker_hpc.MODULE, name)
            gpu = f"{res.gpus}x{res.gpu_type or 'any'}" if res.gpus else "no gpu"
            print(f"  {name:<18} {res.partition:<6} {res.cpus_per_task:>3} cpu  "
                  f"{res.mem:>6}  {res.time:>12}  {gpu}")
        print(f"\ndefault: {presets.default_name(linker_hpc.MODULE)}   "
              "(override any field with the flags above; site overrides go in "
              "env/hpc.yaml under `linker:`)")
        return 0

    override = {k: v for k, v in (
        ("partition", args.partition), ("account", args.account),
        ("cpus_per_task", args.cpus), ("mem", args.mem), ("time", args.walltime),
        ("gpus", args.gpus), ("gpu_type", args.gpu_type), ("conda_env", args.conda_env),
    ) if v is not None}
    try:
        res = linker_hpc.resolve(args.hpc_preset, override)
    except KeyError:
        print(f"unknown preset {args.hpc_preset!r}; try --list-hpc-presets", file=sys.stderr)
        return 1

    from chemflow.generative.reinvent.linker.layout import resolve_out_dir

    paths = resolve_out_dir(args.out_dir, args.job_name).create()
    steering = bool(args.steer)
    notes = linker_hpc.warnings(res, steering=steering, fit_top=args.fit_top,
                                rounds=args.max_rounds, num_smiles=args.num)
    script = linker_hpc.write_submit_script(
        ["chemflow", *sys.argv[1:]], res, job_name=paths.job_name, workdir=paths.root,
        path=args.script or paths.script, notes=notes)
    for note in notes:
        print(f"NOTE: {note}", file=sys.stderr)

    if args.dry_run_submit:
        print(script.read_text(encoding="utf-8"))
        print(f"--dry-run-submit: wrote {script} but did not submit. "
              f"To queue it: sbatch {script.name}")
        return 0

    print(f"Wrote {script}\nsbatch {script.name}")
    try:
        done = subprocess.run(["sbatch", script.name], cwd=str(script.parent),
                              capture_output=True, text=True)
    except FileNotFoundError:
        print("sbatch not found — this is not a SLURM login node. Copy the script to the "
              "cluster and submit it there.", file=sys.stderr)
        return 1
    sys.stdout.write(done.stdout)
    sys.stderr.write(done.stderr)
    if done.returncode == 0:
        print(f"Watch it with: tail -f {paths.root}/{paths.job_name}_<jobid>.out")
    return done.returncode


def _linker(args) -> int:
    # Report expected user mistakes (bad path, bad atom, REINVENT failure) as a
    # single clean line instead of a Python traceback.
    try:
        if getattr(args, "list_hpc_presets", False) or getattr(args, "submit", False):
            return _linker_submit(args)
        return _linker_impl(args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _say(line: str) -> None:
    """Log a line that reaches a redirected .out immediately, not at job end."""
    print(line, flush=True)


def _linker_impl(args) -> int:
    from chemflow.generative.reinvent.linker.designer import (
        DesignOptions, design_linkers, export_design, table_columns, table_rows, write_warheads,
    )
    from chemflow.generative.reinvent.linker.fit3d import FitContext, exit_clearance, read_pdb_heavy_atoms
    from chemflow.generative.reinvent.linker.heads import make_head

    mol1 = _load_head_molecule(args.head1_file, args.head1_smiles, "head1")
    mol2 = _load_head_molecule(args.head2_file, args.head2_smiles, "head2")
    protein = read_pdb_heavy_atoms(args.protein) if args.protein else None
    if args.conformers and not args.molecules:
        # The conformer file already contains the molecules; asking for them twice
        # would be asking for something we have been handed.
        args.molecules = args.conformers
        _say(f"molecules taken from {args.conformers} (the conformer file)")
    if args.list_atoms or getattr(args, "list_atoms_all", False):
        _print_atoms(mol1, mol2, protein, full=getattr(args, "list_atoms_all", False))
        return 0

    atom1, atom2 = args.atom1, args.atom2
    if atom1 is None or atom2 is None:
        if args.molecules:
            # The molecules already contain both warheads joined to a linker, so
            # the attachment atoms are a fact to read off, not a choice to make.
            from chemflow.generative.reinvent.linker.designer import (
                infer_attachment_atoms, read_smiles_file,
            )

            found1, found2 = infer_attachment_atoms(
                mol1, mol2, read_smiles_file(args.molecules, limit=20), log=_say)
            atom1 = found1 if atom1 is None else atom1
            atom2 = found2 if atom2 is None else atom2
        else:
            atom1, atom2 = _suggest_atoms(mol1, mol2, protein, atom1, atom2)

    head1 = make_head(mol1, atom1, name="head1", protein_xyz=protein)
    head2 = make_head(mol2, atom2, name="head2", protein_xyz=protein)
    print(f"head1 warhead: {head1.smiles}")
    print(f"head2 warhead: {head2.smiles}")
    for head in (head1, head2):
        clearance = exit_clearance(head, protein)
        if clearance is not None:
            print(f"  {head.name} exit-vector clearance: {clearance:.2f} A "
                  f"({'open' if clearance >= 3.0 else 'CROWDED: the linker would leave into the protein'})")

    from chemflow.generative.reinvent.linker.layout import resolve_out_dir

    paths = resolve_out_dir(args.out_dir, args.job_name).create()
    out_dir = paths.root
    print(f"job '{paths.job_name}' -> {out_dir}")
    if args.dry_run:
        path = write_warheads(head1, head2, paths.inputs / "warheads.smi")
        print(f"Wrote LinkInvent input: {path}")
        return 0

    fit = None
    if args.fit_top > 0:
        if args.separate_frames:
            print("3D fit skipped: --separate-frames means the heads share no coordinate frame.")
        elif not (head1.has_3d and head2.has_3d):
            print("3D fit skipped: it needs 3D coordinates for both heads (give --head1-file/--head2-file).")
        else:
            conformers = None
            if args.sampling == "presampled":
                from chemflow.generative.reinvent.linker.fit3d import read_conformers

                conformers = read_conformers(args.conformers) if args.conformers else None
                if not conformers:
                    raise ValueError("--sampling presampled needs --conformers FILE.sdf "
                                     "holding 3D conformers of the molecules to fit")
                _say(f"presampled: {sum(len(v) for v in conformers.values())} conformer(s) "
                     f"for {len(conformers)} molecule(s) from {args.conformers}")
            elif args.conformers:
                raise ValueError("--conformers is only used with --sampling presampled")
            fit = FitContext(head1=head1, head2=head2, protein_xyz=protein, same_frame=True,
                             n_threads=args.fit_threads, protocol=args.sampling,
                             warheads=args.warheads,
                             conformers=conformers, mc_steps=args.mc_steps,
                             ccd_probe=args.ccd_probe)
            if args.n_confs > 0:
                fit = replace(fit, n_confs=args.n_confs)

    models = [_parse_model_spec(spec) for spec in (args.model or [])]
    if args.molecules:
        from chemflow.generative.reinvent.linker.designer import design_from_molecules

        print(f"Scoring molecules you already have: {args.molecules}")
        candidates = design_from_molecules(
            head1, head2, args.molecules, models=models, fit=fit, fit_top=args.fit_top,
            min_length=args.min_length, max_length=args.max_length,
            min_rings=args.min_rings, max_rings=args.max_rings,
            sdf_path=args.sdf_path if args.sdf_path is not None else str(paths.sdf),
            fit_workers=args.fit_workers, log=_say,
        )
        if not candidates:
            print("None of those molecules contain both warheads — are these the right two?",
                  file=sys.stderr)
            return 1
    elif args.library:
        from chemflow.generative.reinvent.linker.library import design_from_library

        print(f"Searching linker library: {args.library}")
        candidates = design_from_library(
            head1, head2, args.library, models=models, fit=fit, fit_top=args.fit_top,
            log=_say,
            min_length=args.min_length, max_length=args.max_length,
            min_rings=args.min_rings, max_rings=args.max_rings,
            sdf_path=args.sdf_path if args.sdf_path is not None else str(paths.sdf),
            fit_workers=args.fit_workers,
        )
        if not candidates:
            print("No PROTACs could be assembled from the library for these warheads.")
            return 1
    else:
        if not args.prior:
            raise ValueError("--prior (path to linkinvent.prior) is required, or use "
                             "--library to search a linker library instead")
        steer = reward = None
        if args.steer:
            from chemflow.generative.reinvent.linker.steer import RewardParams, SteerParams

            steer = SteerParams(steps=args.steer_steps, batch_size=args.steer_batch,
                                sigma=args.steer_sigma, rate=args.steer_rate,
                                stop_score=args.steer_stop_score)
            if args.pose_reward and head1.has_3d and head2.has_3d:
                reward = RewardParams()
            elif args.pose_reward:
                print("pose-aware reward skipped: it needs 3D coordinates for both heads; "
                      "steering on the length/ring window only.")
        opts = DesignOptions(
            reinvent_command=args.reinvent_command, prior_file=args.prior, workdir=str(out_dir),
            out_dir=str(out_dir), num_smiles=args.num, device=args.device, seed=args.seed,
            min_length=args.min_length, max_length=args.max_length,
            min_rings=args.min_rings, max_rings=args.max_rings,
            want_in_window=args.want_in_window, max_rounds=args.max_rounds,
            steer=steer, reward=reward, protein_xyz=protein,
            sdf_path=args.sdf_path if args.sdf_path is not None else str(paths.sdf),
            fit_workers=args.fit_workers,
        )
        candidates = design_linkers(head1, head2, opts, models=models, fit=fit,
                                    fit_top=args.fit_top, log=_say)
        if not candidates:
            print("REINVENT4 returned no valid linkers.")
            return 1
    files = export_design(candidates, paths.results, with_fit=fit is not None,
                          proteins=args.protein,
                          heads=[f for f in (args.head1_file, args.head2_file) if f])

    columns = table_columns(candidates, with_fit=fit is not None)[:8]
    print("\n" + "  ".join(["id", "NLL"] + [label for _k, label, _f in columns]))
    for row in table_rows(candidates[:10], columns):
        print("  ".join([row[0], row[2]] + row[3:]))
    print(f"\n{len(candidates)} linkers written:")
    for key, path in files.items():
        print(f"  {key}: {path}")
    if "view" in files:
        print(f"\nsee the poses in their pockets:  pymol {files['view']}")
    return 0


def _prepare(args) -> int:
    from chemflow.generative.reinvent.linker.pdb_prep import list_ligands, prepare_complex

    if not args.pdb and not args.pdb_file:
        print("error: give --pdb <ID> or --pdb-file <FILE>", file=sys.stderr)
        return 1
    if args.list:
        from chemflow.generative.reinvent.linker.pdb_prep import fetch_pdb

        path = args.pdb_file or fetch_pdb(args.pdb, args.out_dir)
        records = list_ligands(path, include_ions=args.include_ions)
        if not records:
            print("No non-water ligands found.")
            return 0
        print(f"Ligands in {path} (largest first — the PROTAC is usually biggest):")
        for rec in records:
            print(f"  {rec.label}")
        print("\nExtract with: --ligand RESNAME[:CHAIN] (repeat for both warheads)")
        return 0

    result = prepare_complex(
        pdb_id=args.pdb, pdb_file=args.pdb_file, out_dir=args.out_dir,
        ligands=args.ligand, keep_hetatm=args.keep_hetatm, use_templates=not args.no_template,
    )
    if not args.ligand:
        print(f"Downloaded: {result['pdb']}")
        print("Available ligands:")
        for rec in result["available"]:
            print(f"  {rec.label}")
        print("\nRe-run with --ligand RESNAME[:CHAIN] for each warhead to extract them + protein.")
        return 0
    print(f"protein: {result['protein']}")
    for path in result["ligands"]:
        print(f"ligand:  {path}")
    print("\nLoad these in the designer: Load Ligand 1 / Ligand 2 (the SDFs) + Load Protein (protein.pdb).")
    print("Check the extracted ligand structures before use (PDB coordinates carry no bond orders).")
    return 0


def add_reinvent_parser(generate_subparsers) -> None:
    parser = generate_subparsers.add_parser(
        "reinvent", help="REINVENT4 generative design (de novo, scaffold, linker, mol2mol)"
    )
    sub = parser.add_subparsers(dest="reinvent_command", required=True)

    gen = sub.add_parser("generate", help="Write a commented example config")
    gen.add_argument("--model", choices=sorted(SUPPORTED_MODELS), default="reinvent")
    gen.add_argument("--run-type", choices=sorted(SUPPORTED_RUN_TYPES), default="sampling")
    gen.add_argument("-o", "--output", default="reinvent.yaml")
    gen.add_argument("--force", action="store_true")
    gen.set_defaults(func=_generate)

    for name, func, help_text in (
        ("validate", _validate, "Validate a config (no REINVENT needed)"),
        ("stage", _stage, "Write the REINVENT TOML without running"),
        ("run", _run, "Run REINVENT4"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("config")
        if name == "run":
            p.add_argument("--dry-run", action="store_true",
                           help="Write the TOML and print the command only")
        p.set_defaults(func=func)

    exp = sub.add_parser("export", help="Select top molecules; write .smi/.csv (and 3D .sdf)")
    exp.add_argument("csv", help="REINVENT output CSV")
    exp.add_argument("-o", "--output", default=None, help="Output prefix (default: <csv>_top)")
    exp.add_argument("--top", type=int, default=100)
    exp.add_argument("--min-score", type=float, default=None)
    exp.add_argument("--sdf", action="store_true", help="Also write 3D-embedded SDF (needs RDKit)")
    exp.set_defaults(func=_export)

    lk = sub.add_parser(
        "linker",
        help="PROTAC linker design: pick one atom on each head, LinkInvent proposes scored linkers",
    )
    for n in ("1", "2"):
        lk.add_argument(f"--head{n}-file", help=f"head {n} structure (.sdf/.mol/.mol2/.pdb; 3D enables the fit check)")
        lk.add_argument(f"--head{n}-smiles", help=f"head {n} as a SMILES (2D)")
        lk.add_argument(f"--atom{n}", type=int,
                        help=f"atom index on head {n} where the linker attaches "
                             "(optional: omitted, it is chosen from the protein-conditioned "
                             "ranking and reported)")
    lk.add_argument("--list-atoms", action="store_true",
                    help="rank both heads' attachment atoms by protein clearance and "
                         "aim at the partner, then exit")
    lk.add_argument("--list-atoms-all", action="store_true",
                    help="as --list-atoms but every atom, not just the best 15")
    lk.add_argument("--protein", action="append", default=[],
                    help="protein PDB (repeat for several); used for exit-vector clearance and clash checks")
    lk.add_argument("--separate-frames", action="store_true",
                    help="the two heads come from different structures (no 3D fit possible)")
    lk.add_argument("--prior", help="path to linkinvent.prior, or a steered .chkpt to reuse")
    lk.add_argument("--molecules", help="score and 3D-fit COMPLETE molecules you already have "
                                        "(.smi/.csv of warhead-linker-warhead SMILES) instead "
                                        "of generating new ones")
    lk.add_argument("--library", help="search a linker library file (.smi/.csv/.sdf of bifunctional "
                                      "linkers, e.g. Enamine) instead of generating with LinkInvent")
    lk.add_argument("--min-length", type=int, default=None,
                    help="minimum linker length in bonds between the attachment points")
    lk.add_argument("--max-length", type=int, default=None,
                    help="maximum linker length in bonds between the attachment points")
    lk.add_argument("--min-rings", type=int, default=None,
                    help="minimum number of rings in the linker (--min-rings 1 --max-rings 1 "
                         "= exactly one ring)")
    lk.add_argument("--max-rings", type=int, default=None,
                    help="maximum number of rings in the linker")
    lk.add_argument("--want-in-window", type=int, default=0,
                    help="resample with a new seed until this many linkers fall inside the "
                         "length window (0 = a single sampling run)")
    lk.add_argument("--max-rounds", type=int, default=12,
                    help="give up after this many resampling rounds (see --want-in-window)")

    steer_group = lk.add_argument_group(
        "Steering (reinforcement learning)",
        "Train the generator toward the length/ring window before sampling. Slow — hours on "
        "CPU, minutes on a GPU — so this is the usual reason to submit the job.")
    steer_group.add_argument("--steer", action="store_true",
                             help="fine-tune LinkInvent toward the window before sampling")
    steer_group.add_argument("--steer-steps", type=int, default=100, help="maximum RL steps")
    steer_group.add_argument("--steer-batch", type=int, default=64,
                             help="molecules scored per RL step")
    steer_group.add_argument("--steer-sigma", type=float, default=128.0,
                             help="DAP reward scale (how hard the score pulls from the prior)")
    steer_group.add_argument("--steer-rate", type=float, default=0.0001,
                             help="optimiser learning rate")
    steer_group.add_argument("--steer-stop-score", type=float, default=0.7,
                             help="stop once the batch-average score reaches this")
    steer_group.add_argument("--no-pose-reward", dest="pose_reward", action="store_false",
                             help="steer on the length/ring window only, ignoring the poses "
                                  "and the protein")
    steer_group.set_defaults(pose_reward=True)
    lk.add_argument("--reinvent-command", default="reinvent", help="full path to the reinvent executable")
    lk.add_argument("--device", default="cpu")
    lk.add_argument("--num", type=int, default=200, help="linkers to sample")
    lk.add_argument("--seed", type=int, default=42)
    lk.add_argument("--model", action="append", default=[],
                    help="ChemFlow model score for each PROTAC: NAME=PATH[:COLUMN] (repeatable)")
    lk.add_argument("--fit-top", type=int, default=50,
                    help="run the 3D fit on the N best linkers by NLL (0 disables; it is the slow step)")
    lk.add_argument("--sampling", choices=["etkdg", "mcmm", "ccd", "presampled"],
                    default="etkdg",
                    help="how conformers are produced for the 3D fit. etkdg: distance "
                         "geometry with both warheads pinned (fast, the default; fails on very "
                         "large macrocyclic conjugates). ccd: hold BOTH ligands at their input "
                         "poses and sample only the linker, closing it onto warhead 2 by cyclic "
                         "coordinate descent — the right choice when both poses are "
                         "experimental. mcmm: Monte Carlo over the linker's torsions, seeded "
                         "from any conformer (slow). presampled: score conformers you generated "
                         "elsewhere, via --conformers")
    lk.add_argument("--conformers",
                    help="SDF of 3D conformers to score, for --sampling presampled. Any "
                         "generator will do (MacroModel, OMEGA, CREST, MD); molecules are "
                         "matched by canonical SMILES, so atom order and names need not agree")
    lk.add_argument("--warheads", choices=["fixed", "superimposed"], default="fixed",
                    help="fixed (default): both warheads are placed on their input "
                         "coordinates exactly and only the linker moves — right when each "
                         "pose is an experimental fact. superimposed: the whole molecule is "
                         "rigidly fitted to both poses at once, which is a least-squares "
                         "compromise and moves both warheads a little")
    lk.add_argument("--n-confs", type=int, default=0,
                    help="conformers sampled per molecule in the 3D fit (0 = the design "
                         "mode's default). With --sampling ccd this is the number of "
                         "independent linker closures attempted, so it is the knob that "
                         "decides how thoroughly the linker's conformational space is covered")
    lk.add_argument("--ccd-probe", type=int, default=10,
                    help="with --sampling ccd, abandon a molecule after this many closure "
                         "attempts if none has succeeded and the best is still far outside "
                         "tolerance — a linker that cannot span the gap misses by a wide "
                         "margin every time, so the rest of its budget is wasted. Set it to "
                         "--n-confs (or higher) to switch the early stop off and always "
                         "spend the full budget")
    lk.add_argument("--mc-steps", type=int, default=200,
                    help="Monte Carlo steps per molecule for --sampling mcmm")
    lk.add_argument("--fit-threads", type=int, default=0,
                    help="RDKit conformer-embedding threads for the 3D fit (0 = every visible "
                         "core; under SLURM that is the allocation)")
    lk.add_argument("--fit-workers", type=int, default=0,
                    help="parallel processes for the 3D fit, one molecule each "
                         "(0 = one per available core, 1 = serial)")
    lk.add_argument("--job-name", default=None,
                    help="names this job: outputs go to <job-name>/ (inputs/, scripts/, "
                         "results/) and it is also the SLURM --job-name. Default: linker_design")
    lk.add_argument("-o", "--out-dir", default=None,
                    help="output folder, overriding the one --job-name implies")
    lk.add_argument("--sdf", dest="sdf_path", default=None,
                    help="cumulative SDF every run appends to, deduplicated by assembled "
                         "SMILES (default: <out-dir>/sampled_linkers.sdf; pass '' to disable)")
    lk.add_argument("--dry-run", action="store_true", help="only write the LinkInvent warhead input")

    hpc_group = lk.add_argument_group(
        "HPC (SLURM)",
        "Run the whole workflow as one batch job instead of here. The script re-runs this "
        "exact command on a compute node, so nothing about the run changes.")
    hpc_group.add_argument("--submit", action="store_true",
                           help="write an sbatch script for this command and queue it")
    hpc_group.add_argument("--dry-run-submit", action="store_true",
                           help="write and print the script, but do not sbatch it")
    hpc_group.add_argument("--list-hpc-presets", action="store_true",
                           help="show the available SLURM presets and exit")
    hpc_group.add_argument("--hpc-preset", default=None,
                           help="SLURM preset name (default: the linker module's default)")
    hpc_group.add_argument("--script", default=None,
                           help="where to write the sbatch script (default: <job>/scripts/<job>.sh)")
    hpc_group.add_argument("--partition", default=None)
    hpc_group.add_argument("--account", default=None)
    hpc_group.add_argument("--cpus", type=int, default=None, help="--cpus-per-task")
    hpc_group.add_argument("--mem", default=None)
    hpc_group.add_argument("--walltime", default=None, help="--time, e.g. 12:00:00")
    hpc_group.add_argument("--gpus", type=int, default=None)
    hpc_group.add_argument("--gpu-type", default=None, help="e.g. a100 (empty = any)")
    hpc_group.add_argument("--conda-env", default=None,
                           help="conda env the job activates (default: chemflow)")
    lk.set_defaults(func=_linker)

    prep = sub.add_parser(
        "prepare",
        help="Download a PDB complex and split it into protein.pdb + ligand SDFs for the designer",
    )
    prep.add_argument("--pdb", help="4-character PDB id to download from RCSB (e.g. 5T35)")
    prep.add_argument("--pdb-file", help="use a local PDB file instead of downloading")
    prep.add_argument("-o", "--out-dir", default="complex_prep")
    prep.add_argument("--list", action="store_true", help="list the ligands in the structure and exit")
    prep.add_argument("--include-ions", action="store_true", help="also list common ions/buffers")
    prep.add_argument("--ligand", action="append", default=[],
                      help="ligand to extract as RESNAME or RESNAME:CHAIN (repeat for both warheads)")
    prep.add_argument("--keep-hetatm", action="store_true",
                      help="keep metals/cofactors (non-water HETATM) in protein.pdb")
    prep.add_argument("--no-template", action="store_true",
                      help="skip downloading the ideal-SDF bond-order template (faster, less accurate)")
    prep.set_defaults(func=_prepare)
