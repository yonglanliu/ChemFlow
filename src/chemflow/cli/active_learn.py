"""``chemflow active-learn`` — active-learning virtual screening driver.

    chemflow active-learn new pde4b_al --engine vsw   # a whole campaign folder
    chemflow active-learn generate -o al.yaml         # just the commented config
    chemflow active-learn run al.yaml [--dry-run]     # run the loop here
    chemflow active-learn submit al.yaml              # or as one SLURM job
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chemflow.cli.al_template import build_template as _build_template


def _new_job(args: argparse.Namespace) -> int:
    """Create a whole campaign folder in one command.

    A job is never just a config: it is the config, the oracle wrapper scripts
    that config calls, and (on a cluster) the sbatch file that runs the loop.
    Making them separately is three chances to put one in the wrong directory,
    so this writes all of them into ``<workdir>/<job_name>/`` — the layout every
    other ChemFlow module uses — and prints what to edit before running.
    """
    from chemflow.active_learning.scaffold import write_assets

    job_dir = (Path(args.dir).expanduser() / args.job_name).resolve()
    config = job_dir / "al.yaml"
    if config.exists() and not args.force:
        print(f"Refusing to overwrite {config} (use --force)", file=sys.stderr)
        return 1
    job_dir.mkdir(parents=True, exist_ok=True)

    try:
        text = _build_template(args.engine, args.rescore)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    # The config sits IN the job folder, so the loop's own workdir is this
    # folder and job_name is empty — otherwise outputs nest one level deeper.
    text = text.replace("workdir: .", f"workdir: {job_dir}", 1)
    text = text.replace("job_name: al_run", 'job_name: ""', 1)
    if args.library:
        text = text.replace('library_shards: "screen_db/enamine_real/*.cxsmiles.bz2"',
                            f'library_shards: "{args.library}"', 1)
    if args.receptor:
        for placeholder in ('"grid/grid_target.zip"', '"receptor.pdbqt"',
                            '"receptor.pdb"', '"target.fasta"'):
            if placeholder in text:
                text = text.replace(placeholder, f'"{args.receptor}"', 1)
                break
    if args.rounds:
        text = text.replace("rounds: 5", f"rounds: {args.rounds}", 1)
    config.write_text(text, encoding="utf-8")

    which = args.engine if args.engine in ("vsw", "glide") else "predict"
    written = write_assets(job_dir, which=which, force=args.force)
    if which != "predict":                       # the sharded predictor too
        written += write_assets(job_dir, which="predict", force=args.force)

    print(f"\nActive-learning job ready: {job_dir}")
    print(f"  al.yaml            {args.engine}"
          + (f" + {args.rescore} rescore" if args.rescore != "none" else "")
          + f", {args.rounds or 5} rounds")
    for path in written:
        print(f"  {path.name}")
    print("\nEdit al.yaml — receptor, library_shards, dock_top_n — then:")
    print(f"  chemflow active-learn run {config} --dry-run     # print the plan")
    print(f"  chemflow active-learn submit {config}            # one SLURM job")
    return 0


def _generate(args: argparse.Namespace) -> int:
    out = Path(args.output) if args.output else Path("al.yaml")
    out = out.expanduser()
    if out.exists() and not args.force:
        print(f"Refusing to overwrite existing file: {out} (use --force)", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = _build_template(args.engine, args.rescore)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    out.write_text(text, encoding="utf-8")
    print(f"Wrote active-learning config: {out}  (docking_engine: {args.engine}, "
          f"rescore: {args.rescore})")
    print("Next:")
    print("  chemflow active-learn scaffold           # write VSW template + oracle wrapper + monitor")
    print("  chemflow active-learn seed --db 'screen_db/*.cxsmiles' --n 10000   # make seed.smi")
    print(f"  chemflow active-learn run {out} --dry-run   # check the plan")
    print(f"  chemflow active-learn run {out}          # launch the loop (docks each round)")
    return 0


def _run(args: argparse.Namespace) -> int:
    from chemflow.active_learning.workflow import run_loop

    return run_loop(Path(args.config), dry_run=args.dry_run)


def _seed(args: argparse.Namespace) -> int:
    """Create a seed .smi (SMILES<TAB>id) by sampling the library."""
    import csv
    import glob

    from chemflow.active_learning.workflows.seed import select_seed
    from chemflow.active_learning.workflow import _LIBRARY_PRESETS, _chemflow_root

    preset = _LIBRARY_PRESETS.get(args.library, {})
    db = args.db or preset.get("library_shards")
    if not db:
        print("Set --db (a shard glob) or pick --library enamine_real|zinc20", file=sys.stderr)
        return 1
    # Preset fills the columns unless the user overrode them on the CLI.
    smiles_col = args.smiles_col if args.smiles_col is not None else preset.get("smiles_column", 0)
    id_col = args.id_col if args.id_col is not None else preset.get("id_column", 1)

    db_expanded = str(Path(db).expanduser())
    shards = sorted(glob.glob(db_expanded))
    if not shards and not Path(db).is_absolute():
        # Fall back to the ChemFlow install root (screen_db lives there), so this
        # works no matter which directory you run from.
        root = _chemflow_root()
        if root is not None:
            shards = sorted(glob.glob(str(root / db)))
    if not shards:
        print(f"No library shards matched {db!r}", file=sys.stderr)
        return 1
    # Compounds earlier draws already took. Excluding them is what makes successive
    # batches disjoint: a different --seed alone only makes the overlap random, and
    # two 1M draws from a 10M library still collide on ~10% of their compounds.
    seen: set[str] = set()
    for path in args.exclude or []:
        path = Path(path).expanduser()
        if not path.is_file():
            print(f"--exclude: file not found: {path}", file=sys.stderr)
            return 1
        found = _read_wanted_ids(path, "id")
        seen |= found
        print(f"  excluding {len(found):,} ids from {path.name}")
    from chemflow.active_learning.workflows.seed import check_library_format, ensure_smiles_library

    check_library_format(shards)
    shards = [str(s) for s in ensure_smiles_library(shards)]
    print(f"Library '{args.library}': {len(shards)} shard(s); selecting {args.n} via "
          f"'{args.method}' (seed {args.seed}"
          + (f", {len(seen):,} excluded)" if seen else ")") + " …")
    recs = select_seed(
        shards, args.n, method=args.method, pool=args.pool,
        smiles_col=smiles_col, id_col=id_col,
        include_file=(args.include or args.actives or None),
        seed=args.seed, scan_cap=args.scan_cap, exclude=seen,
    )
    if seen & {cid for cid, _ in recs}:          # cannot happen; assert it anyway
        print("WARNING: the draw returned excluded compounds", file=sys.stderr)
    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{smi}\t{cid}\n" for cid, smi in recs), encoding="utf-8")
    csv_out = out.with_suffix(".csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "SMILES"])
        w.writerows((cid, smi) for cid, smi in recs)
    print(f"Wrote {len(recs)} compounds -> {out} (SMILES<TAB>id) and {csv_out}")
    print("Feed this into your docking oracle (VSW/Glide/Vina) to get round-0 labels.")
    return 0


def _resolve_shards(args) -> tuple[list[str], int, int] | None:
    """(shards, smiles_col, id_col) from a --library preset and/or an explicit --db glob."""
    import glob

    from chemflow.active_learning.workflow import _LIBRARY_PRESETS, _chemflow_root

    preset = _LIBRARY_PRESETS.get(args.library, {})
    db = args.db or preset.get("library_shards")
    if not db:
        print("Set --db (a shard glob) or pick --library enamine_real|zinc20", file=sys.stderr)
        return None
    smiles_col = args.smiles_col if args.smiles_col is not None else preset.get("smiles_column", 0)
    id_col = args.id_col if args.id_col is not None else preset.get("id_column", 1)

    shards = sorted(glob.glob(str(Path(db).expanduser())))
    if not shards and not Path(db).is_absolute():
        root = _chemflow_root()                 # screen_db lives under the install root
        if root is not None:
            shards = sorted(glob.glob(str(root / db)))
    if not shards:
        print(f"No library shards matched {db!r}", file=sys.stderr)
        return None
    return shards, smiles_col, id_col


def _read_wanted_ids(path: Path, id_col: str) -> set[str]:
    """Ids to fetch: a CSV with an id column, or a text file with one id per line."""
    import csv

    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.readline()
    if "," in head or "\t" in head:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            names = reader.fieldnames or []
            field = next((c for c in (id_col, "id", "ligand_id", "ID", "name", "title")
                          if c in names), None)
            if field:
                return {(r.get(field) or "").strip() for r in reader
                        if (r.get(field) or "").strip()}
    with open(path, encoding="utf-8", errors="replace") as fh:
        return {line.split()[0].strip() for line in fh if line.strip()}


def _fetch(args: argparse.Namespace) -> int:
    """Pull specific compounds out of the sharded library by id."""
    import csv

    from chemflow.active_learning.workflow import _fetch_smiles

    if not str(args.ids).strip():
        print("no id file given (an empty argument — is a shell variable unset?).\n"
              "  Usage: chemflow active-learn fetch <ids.csv> --library enamine_real",
              file=sys.stderr)
        return 1
    ids_path = Path(args.ids).expanduser()
    if not ids_path.is_file():
        print(f"id file not found: {ids_path} (cwd: {Path.cwd()})\n"
              "  Give a CSV with an 'id' column (e.g. a batch selection) or one id per "
              "line.\n  To SAMPLE compounds instead, use: chemflow active-learn seed",
              file=sys.stderr)
        return 1
    wanted = _read_wanted_ids(ids_path, args.id_name)
    if not wanted:
        print(f"no ids read from {ids_path}", file=sys.stderr)
        return 1

    resolved = _resolve_shards(args)
    if resolved is None:
        return 1
    shards, smiles_col, id_col = resolved
    from chemflow.active_learning.workflows.seed import check_library_format, ensure_smiles_library

    check_library_format(shards)
    shards = [str(s) for s in ensure_smiles_library(shards)]
    print(f"{len(wanted):,} ids wanted; scanning {len(shards)} shard(s) of "
          f"'{args.library}' …")

    found = _fetch_smiles([Path(s) for s in shards], set(wanted), smiles_col, id_col)

    out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{smi}\t{cid}\n" for cid, smi in found.items()), encoding="utf-8")
    csv_out = out.with_suffix(".csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "SMILES"])
        w.writerows(found.items())
    print(f"Wrote {len(found):,} compounds -> {out} (SMILES<TAB>id) and {csv_out}")

    missing = sorted(wanted - set(found))
    if missing:
        miss_path = out.with_suffix(".missing.txt")
        miss_path.write_text("\n".join(missing) + "\n", encoding="utf-8")
        print(f"WARNING: {len(missing):,} id(s) not found in the library "
              f"(different REAL release, or ids from elsewhere) -> {miss_path}")
    return 0


def _convert_library(args: argparse.Namespace) -> int:
    """Turn an SDF or CSV library into the SMILES table the screen reads."""
    import glob as _glob

    from chemflow.active_learning.workflows.seed import ensure_smiles_library, needs_conversion

    shards = sorted(_glob.glob(str(Path(args.library).expanduser())))
    if not shards:
        print(f"no files matched {args.library!r}", file=sys.stderr)
        return 1
    todo = [s for s in shards if needs_conversion(s)]
    if not todo:
        print(f"{len(shards)} file(s) matched and all are already SMILES tables — "
              "nothing to convert.")
        return 0
    out = ensure_smiles_library(todo, args.outdir)
    print(f"\nConverted {len(out)} shard(s). Point the library at:")
    parent = Path(out[0]).parent
    print(f"  library_shards: \"{parent / '*.smi'}\"")
    return 0


def _scaffold(args: argparse.Namespace) -> int:
    """Write the cluster-side helper scripts (VSW template + wrapper + monitor)."""
    from chemflow.active_learning.scaffold import write_assets

    written = write_assets(args.dir, which=args.which, force=args.force)
    if written:
        lister = ("GLIDE_LIST_CONS=1 bash glide_dock.sh" if args.which == "glide"
                  else "VSW_LIST_CONS=1 bash vsw_dock.sh")
        print(f"Scaffolded {len(written)} file(s) into {args.dir}. "
              "Set the grid in your al.yaml (constraints come from the grid itself "
              f"— run {lister} x.smi grid.zip out.csv to see "
              "them), then: "
              "chemflow active-learn run al.yaml")
    return 0


def _submit(args: argparse.Namespace) -> int:
    """Run the whole loop as ONE SLURM job: render its script, then sbatch it.

    The driver blocks on every stage, so there is nothing to fan out — the
    allocation exists to hold cores for the oracle's subjobs (and a GPU for the
    surrogate). What this adds over hand-writing an sbatch file is the agreement
    check: the CPU count in the oracle command, the modules the engine needs and
    the GPU a rescore needs are all read out of the config and compared with the
    allocation BEFORE the job is queued.
    """
    import subprocess

    from hpc import presets

    from chemflow.active_learning.workflows import hpc as al_hpc

    if getattr(args, "list_presets", False):
        for name in presets.names(al_hpc.MODULE):
            res = presets.resources(al_hpc.MODULE, name)
            gpu = f"{res.gpus}x{res.gpu_type or 'any'}" if res.gpus else "no gpu"
            print(f"  {name:<16} {res.partition:<6} {res.cpus_per_task:>3} cpu  "
                  f"{res.mem:>6}  {res.time:>12}  {gpu}")
        print(f"\ndefault: {presets.default_name(al_hpc.MODULE)}   "
              "(override any field with the flags above; site overrides go in "
              "env/hpc.yaml under `active_learning:`)")
        return 0

    config = Path(args.config).expanduser().resolve() if args.config else None
    if config is None:
        print("which config? pass the al.yaml to submit (or --list-presets)",
              file=sys.stderr)
        return 1
    if not config.is_file():
        print(f"config not found: {config}", file=sys.stderr)
        return 1
    override = {k: v for k, v in (
        ("partition", args.partition), ("account", args.account),
        ("cpus_per_task", args.cpus), ("mem", args.mem), ("time", args.time),
        ("gpus", args.gpus), ("gpu_type", args.gpu_type),
        ("conda_env", args.conda_env), ("lscratch", args.lscratch),
    ) if v is not None}
    try:
        res = al_hpc.resolve(args.preset, override)
    except KeyError:
        print(f"unknown preset {args.preset!r}; try --list-presets", file=sys.stderr)
        return 1

    script = al_hpc.write_submit_script(config, res, job_name=args.job_name,
                                        path=args.script)
    for note in al_hpc.warnings(al_hpc.load_config(config), res):
        print(f"NOTE: {note}", file=sys.stderr)

    if args.dry_run:
        print(script.read_text(encoding="utf-8"))
        print(f"--dry-run: wrote {script} but did not submit. "
              f"To queue it: sbatch {script.name}")
        return 0

    print(f"Wrote {script}\nsbatch {script.name}")
    try:
        done = subprocess.run(["sbatch", script.name], cwd=str(script.parent),
                              capture_output=True, text=True)
    except FileNotFoundError:
        print("sbatch not found — this is not a SLURM login node. Copy the script "
              "to the cluster and submit it there.", file=sys.stderr)
        return 1
    sys.stdout.write(done.stdout)
    sys.stderr.write(done.stderr)
    if done.returncode == 0:
        print(f"Watch it with: tail -f {script.parent}/{args.job_name}_<jobid>.out")
    return done.returncode


def add_active_learn_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "active-learn",
        help="Active learning virtual screening (Chemprop surrogate + Glide/Vina/VSW oracle)",
    )
    commands = parser.add_subparsers(dest="active_learn_command", required=True)

    nw = commands.add_parser(
        "new", help="Create a campaign folder: config + wrapper scripts, ready to edit")
    nw.add_argument("job_name", nargs="?", default="al_run",
                    help="folder created under --dir (default: al_run)")
    nw.add_argument("--dir", default=".", help="where the job folder goes (default: .)")
    nw.add_argument("--engine", default="vsw",
                    choices=["vsw", "glide", "vina", "gnina", "diffdock", "boltz2"],
                    help="docking oracle (only its keys are written)")
    nw.add_argument("--rescore", default="gnina", choices=["gnina", "none"],
                    help="rescore the docked poses with GNINA's CNN (default: gnina)")
    nw.add_argument("--library", default="", help="library shard glob for al.yaml")
    nw.add_argument("--receptor", default="", help="grid .zip / receptor file for al.yaml")
    nw.add_argument("--rounds", type=int, default=0, help="active-learning rounds")
    nw.add_argument("--force", action="store_true", help="overwrite an existing job")
    nw.set_defaults(func=_new_job)

    gen = commands.add_parser("generate", help="Write a commented active-learning config")
    gen.add_argument("-o", "--output", type=Path, help="Output YAML (default: al.yaml)")
    gen.add_argument("--engine", default="vsw",
                     choices=["vsw", "glide", "vina", "gnina", "diffdock", "boltz2"],
                     help="docking oracle to configure (only its keys are written)")
    gen.add_argument("--rescore", default="gnina", choices=["gnina", "none"],
                     help="rescore the docked poses with GNINA's CNN (default: gnina "
                          "→ multitask training). Dropped automatically for engines "
                          "that expose no poses.")
    gen.add_argument("--force", action="store_true", help="Overwrite an existing file")
    gen.set_defaults(func=_generate)

    sd = commands.add_parser("seed", help="Create a seed .smi by sampling the library")
    sd.add_argument("--library", choices=["enamine_real", "zinc20", "custom"], default="custom",
                    help="library preset → sets a default --db glob + SMILES/id columns")
    sd.add_argument("--db", help="library shard glob, e.g. 'screen_db/*.cxsmiles' "
                                 "(optional if --library enamine_real|zinc20)")
    sd.add_argument("--n", type=int, default=10000, help="seed size (default 10000)")
    sd.add_argument("--method", choices=["diverse", "random", "scaffold"], default="diverse")
    sd.add_argument("--pool", type=int, default=0, help="oversample for diverse/scaffold (0 = ~20x n)")
    sd.add_argument("--scan-cap", type=int, default=0,
                    help="max records read per shard for compressed libs (.bz2/.gz); 0 = auto (~40x n)")
    sd.add_argument("--smiles-col", type=int, default=None, help="override preset SMILES column")
    sd.add_argument("--id-col", type=int, default=None, help="override preset id column")
    sd.add_argument("--include", default=None,
                    help=".smi or .csv/.tsv of compounds to force into the seed; a CSV must have a "
                         "smiles column (reference series, "
                         "in-house compounds); they are oracle-scored like any other seed compound")
    sd.add_argument("--actives", default=None, help=argparse.SUPPRESS)   # old name
    sd.add_argument("--seed", type=int, default=0,
                    help="RNG seed. CHANGE IT for every draw (e.g. the round number), or "
                         "you get the same compounds back; better still, also pass "
                         "--exclude so the draws cannot overlap at all.")
    sd.add_argument("--exclude", action="append", metavar="FILE",
                    help="never draw these compounds: a CSV with an id column "
                         "(labels.csv, a previous batch) or one id per line. Repeatable.")
    sd.add_argument("-o", "--output", default="seed.smi")
    sd.set_defaults(func=_seed)

    ft = commands.add_parser("fetch",
                             help="Pull compounds out of the library by id (-> SMILES<TAB>id)")
    ft.add_argument("ids", help="CSV with an id column, or a text file of ids")
    ft.add_argument("--library", choices=["enamine_real", "zinc20", "custom"], default="custom",
                    help="library preset → sets a default --db glob + SMILES/id columns")
    ft.add_argument("--db", help="library shard glob (optional with --library)")
    ft.add_argument("--id-name", default="id",
                    help="id COLUMN NAME in the input CSV (default: id)")
    ft.add_argument("--smiles-col", type=int, default=None,
                    help="override the preset SMILES column INDEX in the shards")
    ft.add_argument("--id-col", type=int, default=None,
                    help="override the preset id column INDEX in the shards")
    ft.add_argument("-o", "--output", default="fetched.smi")
    ft.set_defaults(func=_fetch)

    cv = commands.add_parser(
        "convert-library",
        help="Convert an SDF or CSV library to the SMILES table the screen reads")
    cv.add_argument("library",
                    help="SDF/CSV path or glob, e.g. 'screen_db/mine/*.sdf.gz'. "
                         "A CSV must have a smiles column (any case).")
    cv.add_argument("-o", "--outdir", default=None,
                    help="where the .smi files go (default: beside the SDFs)")
    cv.set_defaults(func=_convert_library)

    sc = commands.add_parser("scaffold", help="Write the VSW template + oracle wrapper + monitor")
    sc.add_argument("--dir", default=".", help="destination directory (default: current)")
    sc.add_argument("--which",
                    choices=["vsw", "glide", "predict", "slurm", "all"], default="all",
                    help="which helper set to write (default: all)")
    sc.add_argument("--force", action="store_true", help="overwrite existing files")
    sc.set_defaults(func=_scaffold)

    run = commands.add_parser("run", help="Run the active-learning loop (launches docking jobs)")
    run.add_argument("config", type=Path, help="Active-learning YAML config")
    run.add_argument("--dry-run", action="store_true",
                     help="Print each round's plan and commands without executing")
    run.set_defaults(func=_run)

    sub = commands.add_parser(
        "submit",
        help="Run the loop on SLURM: write its sbatch script and submit it")
    sub.add_argument("config", type=Path, nargs="?",
                     help="Active-learning YAML config (not needed with --list-presets)")
    sub.add_argument("--preset", default=None,
                     help="SLURM preset from hpc/presets/active_learning.yaml "
                          "(default: the module's default preset)")
    sub.add_argument("--list-presets", action="store_true",
                     help="show the presets and what they ask for, then exit")
    sub.add_argument("--job-name", default="al_loop",
                     help="SLURM job name, also the script's filename (default: al_loop)")
    sub.add_argument("--partition", default=None)
    sub.add_argument("--account", default=None)
    sub.add_argument("--cpus", type=int, default=None,
                     help="--cpus-per-task: what the oracle's subjobs get")
    sub.add_argument("--mem", default=None)
    sub.add_argument("--time", default=None, help="walltime for the WHOLE campaign")
    sub.add_argument("--gpus", type=int, default=None,
                     help="GPUs for the surrogate / GNINA rescore (0 = none)")
    sub.add_argument("--gpu-type", default=None, help="--gres GPU type, e.g. a100")
    sub.add_argument("--lscratch", type=int, default=None,
                     help="GB of node-local scratch for Schrodinger (0 = none)")
    sub.add_argument("--conda-env", default=None)
    sub.add_argument("--script", default=None,
                     help="where to write the script (default: <job-name>.sh beside "
                          "the config)")
    sub.add_argument("--dry-run", action="store_true",
                     help="write and print the script, but do not sbatch it")
    sub.set_defaults(func=_submit)
