"""``alchemfold dock-batch`` — dock a ligand list with one batched call and write a scores CSV.

The backend of two active-learning hooks:

* the **DiffDock pose gate** (``--engine diffdock``, the default): one batched DiffDock call
  over the whole selected batch, writing ``id,smiles,confidence``. Poses (rank 1 per ligand)
  are kept in ``<workdir>/poses/`` so a later rescoring step can use them.
* the **GNINA oracle** (``--engine gnina``): one batched GNINA call, writing
  ``id,smiles,score`` (plus every raw GNINA metric as its own column). This is what
  ``oracle: gnina`` runs, so no wrapper script is needed.

Both read a ``.smi`` batch (``SMILES<TAB>id``, as the active-learning loop writes) plus a
receptor, and both are resumable through the underlying engine's ``results.csv``.

GNINA needs a **box** on top of the receptor — pass ``--gnina-autobox-ligand`` (a crystal
ligand marking the site) or ``--gnina-center``/``--gnina-size``.
"""

from __future__ import annotations

import csv
from pathlib import Path

# GNINA metrics that can drive the oracle score, and whether LOWER is better. Getting this
# backwards silently inverts the whole active-learning loop, so it is stated once, here.
GNINA_METRICS = {
    "cnn_affinity": False,   # predicted pK  — HIGHER is better
    "cnn_score": False,      # pose quality  — HIGHER is better
    "cnn_vs": False,         # CNNscore x CNNaffinity (gnina's CNN_VS) — HIGHER
    "affinity": True,        # Vina kcal/mol — LOWER is better
}


def _xyz(value, flag: str):
    if value in (None, ""):
        return None
    parts = [p for p in str(value).replace(" ", ",").split(",") if p]
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise SystemExit(f"{flag}: expected numbers, got {value!r}") from None
    if len(numbers) == 1:
        return [numbers[0]] * 3
    if len(numbers) != 3:
        raise SystemExit(f"{flag}: expected X,Y,Z (or one number), got {value!r}")
    return numbers


def _job_paths(args) -> tuple[Path, Path, Path, Path]:
    ligands = Path(args.ligands).expanduser().resolve()
    receptor = Path(args.receptor).expanduser().resolve()
    workdir = (Path(args.workdir).expanduser() if args.workdir
               else Path(args.jobname or "dock_batch")).resolve()
    if not ligands.is_file():
        raise FileNotFoundError(f"ligands file not found: {ligands}")
    if not receptor.is_file():
        raise FileNotFoundError(f"receptor not found: {receptor}")
    workdir.mkdir(parents=True, exist_ok=True)
    default_out = "gate_scores.csv" if args.engine == "diffdock" else "oracle_scores.csv"
    out = Path(args.out).expanduser().resolve() if args.out else workdir / default_out
    return ligands, receptor, workdir, out


def _write_config(workdir: Path, cfg: dict) -> Path:
    import yaml

    config = workdir / "dock_batch.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return config


def run_diffdock(args) -> int:
    from alchemfold.dock_run import run_from_config

    ligands, receptor, workdir, out = _job_paths(args)
    cfg = {
        "engine": "diffdock",
        "workdir": str(workdir),
        "receptor_pdb": str(receptor),
        "ligand_file": str(ligands),
        "ligand_file_format": "auto",
        "diffdock_samples": int(args.samples),
        "diffdock_inference_steps": int(args.steps),
        "poses_dir": str(workdir / "poses"),
        "results_csv": str(workdir / "results.csv"),
        "keep_raw": bool(args.keep_raw),
        "diffdock_trajectory": bool(args.trajectory),
        **({"diffdock_batch_size": int(args.batch_size)} if args.batch_size else {}),
        "trajectories_dir": str(workdir / "trajectories"),
        "proteins": [{"id": "A", "sequence": ""}],   # unused by DiffDock (receptor_pdb is used)
    }
    if args.diffdock_python:
        cfg["diffdock_python"] = args.diffdock_python
    if args.diffdock_dir:
        cfg["diffdock_dir"] = args.diffdock_dir
    rc = run_from_config(_write_config(workdir, cfg))

    results = workdir / "results.csv"
    n_ok = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        # 'confidence' is what the active-learning GATE reads; 'score' is the generic
        # column every ORACLE reader looks for. Writing both lets the same command serve
        # as either without a second code path — they are the same number.
        w.writerow(["id", "smiles", "confidence", "score"])
        if results.is_file():
            with results.open(newline="", encoding="utf-8") as rf:
                for row in csv.DictReader(rf):
                    if row.get("status") == "ok" and row.get("confidence") not in (None, ""):
                        w.writerow([row["ligand_id"], row.get("smiles", ""),
                                    row["confidence"], row["confidence"]])
                        n_ok += 1
    print(f"dock-batch: {n_ok} ligand(s) with a DiffDock pose -> {out}")
    print("  score column = DiffDock confidence (HIGHER is better -> "
          "lower_is_better: false). It rates the POSE, not binding affinity.")
    return rc if rc != 0 else (0 if n_ok else 1)


def _batch_ids(path: Path) -> list[tuple[str, str]]:
    """``[(id, smiles)]`` from a batch ``.smi`` (``SMILES<TAB>id`` per line)."""
    out: list[tuple[str, str]] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split("\t") if "\t" in line else line.split()
        if len(parts) >= 2 and parts[0].strip() and parts[1].strip():
            out.append((parts[1].strip(), parts[0].strip()))
    return out


def gather_poses(batch: Path, poses_dir: Path, dest: Path) -> tuple[Path, list[str]]:
    """Collect ``<poses_dir>/<id>.sdf`` for every compound in ``batch`` into one SDF.

    This is what lets GNINA *rescore* inside an active-learning loop: the batch itself is
    SMILES, which have no coordinates, so the poses have to come from an earlier step —
    the DiffDock gate (``<round>/gate/poses``) or a previous GNINA oracle
    (``<round>/oracle_<name>/poses``), both of which already write one SDF per compound id.

    Returns ``(path, missing_ids)``. SDF records are concatenated as text (the format is
    concatenation-safe) and each record's title line is rewritten to the compound id, so
    scores map back even if the upstream tool named them differently.
    """
    records: list[str] = []
    missing: list[str] = []
    for cid, _smiles in _batch_ids(batch):
        src = Path(poses_dir) / f"{cid}.sdf"
        if not src.is_file():
            missing.append(cid)
            continue
        text = src.read_text(encoding="utf-8", errors="replace")
        for chunk in text.split("$$$$"):
            if not chunk.strip():
                continue
            lines = chunk.lstrip("\n").splitlines()
            if not lines:
                continue
            lines[0] = cid                      # title line = compound id
            records.append("\n".join(lines) + "\n$$$$\n")
            break                               # one (best) pose per compound
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("".join(records), encoding="utf-8")
    return dest, missing


def run_gnina(args) -> int:
    from alchemfold.dock_run import run_from_config

    ligands, receptor, workdir, out = _job_paths(args)
    metric = str(args.gnina_metric)
    if metric not in GNINA_METRICS:
        raise SystemExit(f"--gnina-metric must be one of {sorted(GNINA_METRICS)}")
    mode = str(args.gnina_mode)

    cfg: dict = {
        "engine": "gnina",
        "workdir": str(workdir),
        "receptor_pdb": str(receptor),
        "poses_dir": str(workdir / "poses"),
        "results_csv": str(workdir / "results.csv"),
        "keep_raw": bool(args.keep_raw),
        "gnina_mode": mode,
        "gnina_exhaustiveness": int(args.gnina_exhaustiveness),
        "gnina_num_modes": int(args.gnina_num_modes),
        "gnina_cnn_scoring": str(args.gnina_cnn_scoring),
        "gnina_pose_sort_order": str(args.gnina_pose_sort_order),
        "gnina_autobox_add": float(args.gnina_autobox_add),
        "gnina_no_gpu": bool(args.gnina_no_gpu),
        "proteins": [{"id": "A", "sequence": ""}],   # unused by GNINA (receptor_pdb is used)
    }

    if mode in ("minimize", "score"):
        # Rescoring needs 3D poses, and an AL batch is SMILES — so the poses must come
        # from an earlier step in the same round.
        if not args.gnina_poses_dir:
            raise SystemExit(
                f"--gnina-mode {mode} rescores existing poses, but an active-learning "
                "batch is SMILES. Point --gnina-poses-dir at a folder of <id>.sdf files "
                "from an earlier step, e.g. 'gate/poses' (the DiffDock gate) or "
                "'oracle_gnina/poses' (a previous GNINA oracle). A relative path is "
                "resolved against the round folder.")
        poses_dir = Path(args.gnina_poses_dir).expanduser()
        if not poses_dir.is_absolute():
            # Relative to the ROUND folder (the parent of this oracle's workdir), so
            # 'gate/poses' refers to the sibling step of the same round.
            poses_dir = (workdir.parent / poses_dir).resolve()
        if not poses_dir.is_dir():
            raise SystemExit(f"--gnina-poses-dir not found: {poses_dir}")
        gathered, missing = gather_poses(ligands, poses_dir, workdir / "to_rescore.sdf")
        n_total = len(_batch_ids(ligands))
        print(f"dock-batch: gathered {n_total - len(missing)}/{n_total} pose(s) from "
              f"{poses_dir}")
        if missing:
            print(f"  {len(missing)} compound(s) had no pose there and are skipped "
                  f"(first: {', '.join(missing[:5])})")
        if n_total and len(missing) == n_total:
            raise SystemExit(
                f"none of the {n_total} batch compounds had a pose in {poses_dir}. Check "
                "the folder, and that the earlier step ran in the same round.")
        cfg["gnina_input_poses"] = str(gathered)
    else:
        cfg["ligand_file"] = str(ligands)
        cfg["ligand_file_format"] = "auto"
        if args.gnina_autobox_ligand:
            cfg["gnina_autobox_ligand"] = str(Path(args.gnina_autobox_ligand).expanduser().resolve())
        center, size = _xyz(args.gnina_center, "--gnina-center"), _xyz(args.gnina_size, "--gnina-size")
        if center:
            cfg["gnina_center"] = center
        if size:
            cfg["gnina_size"] = size
        if args.gnina_whole_receptor:
            cfg["gnina_whole_receptor"] = True

    if args.gnina_cnn:
        cfg["gnina_cnn"] = args.gnina_cnn
    if args.gnina_scoring:
        cfg["gnina_scoring"] = args.gnina_scoring
    if args.gnina_cpu:
        cfg["gnina_cpu"] = int(args.gnina_cpu)
    if args.gnina_binary:
        cfg["gnina_binary"] = str(Path(args.gnina_binary).expanduser())
    if args.gnina_extra_args:
        cfg["gnina_extra_args"] = args.gnina_extra_args

    rc = run_from_config(_write_config(workdir, cfg))

    results = workdir / "results.csv"
    n_ok = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        # 'score' is the column the active-learning loop reads; the raw GNINA metrics are
        # kept alongside it so a run can be re-ranked later without re-docking.
        w = csv.writer(fh)
        w.writerow(["id", "smiles", "score", "cnn_affinity", "cnn_score", "CNN_VS",
                    "affinity"])
        if results.is_file():
            with results.open(newline="", encoding="utf-8") as rf:
                for row in csv.DictReader(rf):
                    if row.get("status") != "ok" or row.get(metric) in (None, ""):
                        continue
                    w.writerow([row["ligand_id"], row.get("smiles", ""), row[metric],
                                row.get("cnn_affinity", ""), row.get("cnn_score", ""),
                                row.get("cnn_vs", ""), row.get("affinity", "")])
                    n_ok += 1
    direction = "LOWER is better" if GNINA_METRICS[metric] else "HIGHER is better"
    print(f"dock-batch: {n_ok} ligand(s) scored by GNINA -> {out}")
    print(f"  score column = {metric} ({direction}); set lower_is_better: "
          f"{str(GNINA_METRICS[metric]).lower()} in the active-learning config.")
    return rc if rc != 0 else (0 if n_ok else 1)


def run(args) -> int:
    return run_gnina(args) if args.engine == "gnina" else run_diffdock(args)


def add_parser(commands) -> None:
    p = commands.add_parser(
        "dock-batch",
        help="Dock a ligand list in one batched call and write a scores CSV "
             "(the active-learning DiffDock gate and GNINA oracle backend)",
    )
    p.add_argument("--engine", choices=["diffdock", "gnina"], default="diffdock",
                   help="diffdock = pose-confidence gate (default); gnina = CNN-scored "
                        "docking oracle")
    p.add_argument("--ligands", required=True,
                   help="Ligand file (.smi 'SMILES<TAB>id', .csv, .cxsmiles)")
    p.add_argument("--receptor", required=True, help="Receptor structure (PDB)")
    p.add_argument("--out", default=None,
                   help="Output CSV (default: <job folder>/gate_scores.csv for diffdock, "
                        "oracle_scores.csv for gnina)")
    p.add_argument("--jobname", default="dock_batch",
                   help="Job folder name: everything is written to ./<jobname>/ (default dock_batch)")
    p.add_argument("--workdir", default=None,
                   help="Use this folder as the job folder instead of ./<jobname>/")
    p.add_argument("--keep-raw", action="store_true", help="Keep the engine's raw output folders")

    dd = p.add_argument_group("DiffDock (--engine diffdock)")
    dd.add_argument("--samples", type=int, default=10, help="Poses per ligand (default 10)")
    dd.add_argument("--steps", type=int, default=20, help="DiffDock inference steps (default 20)")
    dd.add_argument("--trajectory", action="store_true",
                    help="Also save each ligand's best-pose diffusion trajectory (multi-frame PDB) "
                         "to <job folder>/trajectories/")
    dd.add_argument("--batch-size", type=int, default=None,
                    help="GPU batch over ONE ligand's poses (DiffDock default 10)")
    dd.add_argument("--diffdock-python", default=None,
                    help="Interpreter of the diffdock env (auto-detected)")
    dd.add_argument("--diffdock-dir", default=None, help="The DiffDock repo folder (auto-detected)")

    gn = p.add_argument_group(
        "GNINA (--engine gnina)",
        "Docking needs a box: --gnina-autobox-ligand, --gnina-center/--gnina-size, "
        "or --gnina-whole-receptor. Rescoring instead needs --gnina-poses-dir.")
    gn.add_argument("--gnina-mode", choices=["dock", "minimize", "score"], default="dock",
                    help="dock = search in a box (default). minimize/score = RESCORE "
                         "poses produced earlier in the same round (see --gnina-poses-dir)")
    gn.add_argument("--gnina-poses-dir", default=None, metavar="DIR",
                    help="Folder of <compound_id>.sdf poses to rescore, for "
                         "--gnina-mode minimize|score. A relative path resolves against "
                         "the ROUND folder, so 'gate/poses' means the DiffDock gate's "
                         "poses and 'oracle_gnina/poses' a previous GNINA oracle's")
    gn.add_argument("--gnina-autobox-ligand", default=None,
                    help="Reference/crystal ligand file defining the binding box")
    gn.add_argument("--gnina-autobox-add", type=float, default=4.0,
                    help="Padding in Angstrom around that reference (default 4)")
    gn.add_argument("--gnina-center", default=None, metavar="X,Y,Z", help="Explicit box centre")
    gn.add_argument("--gnina-size", default=None, metavar="X,Y,Z",
                    help="Explicit box size (one number = a cube)")
    gn.add_argument("--gnina-whole-receptor", action="store_true",
                    help="Blind docking over the entire receptor (slow, less accurate)")
    gn.add_argument("--gnina-exhaustiveness", type=int, default=8,
                    help="Monte-Carlo chains (default 8)")
    gn.add_argument("--gnina-num-modes", type=int, default=3,
                    help="Poses kept per ligand (default 3; only the best is scored)")
    gn.add_argument("--gnina-cnn-scoring",
                    choices=["none", "rescore", "refinement", "metrorescore", "metrorefine", "all"],
                    default="rescore",
                    help="Where the CNN is used (default rescore; 'none' is fastest)")
    gn.add_argument("--gnina-cnn", default=None,
                    help="Built-in CNN model/ensemble, e.g. 'fast' for very large libraries")
    gn.add_argument("--gnina-scoring", default=None,
                    choices=["default", "vina", "vinardo", "ad4_scoring", "dkoes_scoring"],
                    help="Empirical scoring function driving the search")
    gn.add_argument("--gnina-pose-sort-order", choices=["CNNscore", "CNNaffinity", "Energy"],
                    default="CNNaffinity",
                    help="Pose pool ordering (default CNNaffinity — best for ranking compounds)")
    gn.add_argument("--gnina-metric", choices=sorted(GNINA_METRICS), default="cnn_affinity",
                    help="Which GNINA number becomes the oracle 'score' column "
                         "(default cnn_affinity, HIGHER is better -> lower_is_better: false)")
    gn.add_argument("--gnina-cpu", type=int, default=None, help="CPU threads for the search")
    gn.add_argument("--gnina-no-gpu", action="store_true", help="Force CPU")
    gn.add_argument("--gnina-binary", default=None,
                    help="Path to the gnina wrapper (auto-detected from `chemflow gnina-env install`)")
    gn.add_argument("--gnina-extra-args", default=None, help="Extra GNINA flags appended verbatim")
    p.set_defaults(func=lambda a: run(a))
