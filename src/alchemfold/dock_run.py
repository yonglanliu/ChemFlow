"""AlchemFold docking runner — dispatches to the configured co-folding engine.

Run headlessly with::

    python -m alchemfold.dock_run --config docking.yaml
"""

from __future__ import annotations

import argparse
import copy
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

from alchemfold.dock_config import load_config, load_ligands_from_file, validate_config
from alchemfold.engines import get_engine
from alchemfold._exec import prefer_envs_for, resolve_command


def _screen_chain_id(conf) -> str:
    """Short (<=5 char) ligand chain id that doesn't clash with protein chains.

    Boltz truncates chain names to 5 chars, so long library names used as chain
    ids raise ``KeyError`` in ``parse_boltz_schema``.
    """
    taken = {str(getattr(p, "id", "")) for p in (getattr(conf, "proteins", []) or [])}
    for cand in ("L", "Z", "X", "Y", "M", "N"):
        if cand not in taken:
            return cand
    return "LIG1"


def _run_one(engine, conf, workdir: Path, *, dry_run: bool) -> int:
    import os

    inputs, out_dir = engine.write_inputs(conf, workdir)
    from alchemfold._exec import wrap_srun

    # DiffDock and GNINA are single-process, not Lightning-DDP: never srun-wrap per device.
    devices = 1 if str(getattr(conf, "engine", "")) in ("diffdock", "gnina") \
        else int(getattr(conf, "devices", 1) or 1)
    for w in (engine.preflight(conf) if hasattr(engine, "preflight") else []):
        print(f"WARNING (first-run start-up): {w}", flush=True)
    command = wrap_srun(resolve_command(engine.build_command(conf, inputs, out_dir),
                                        prefer_envs_for(conf)), devices)
    cwd = engine.build_cwd(conf) if hasattr(engine, "build_cwd") else None
    env = os.environ.copy()
    if hasattr(engine, "build_env"):
        extra = engine.build_env(conf) or {}
        env.update({str(k): str(v) for k, v in extra.items()})
    if dry_run:
        print(" ".join(shlex.quote(part) for part in command))
        return 0
    for label, path in inputs.items():
        print(f"  {label}: {path}")
    print(f"Running: {' '.join(shlex.quote(p) for p in command)}")
    captured = None
    if hasattr(engine, "run_capture"):
        # GNINA --score_only reports its scores on the console only; keep a copy for the CSV.
        returncode, captured = engine.run_capture(
            command, env=env, cwd=cwd, log_path=Path(out_dir) / "gnina_stdout.log",
            total=engine.count_ligands(inputs.get("ligands")))
    else:
        returncode = subprocess.run(command, check=False, env=env, cwd=cwd).returncode
    if returncode == 0:
        print(f"  -> predictions in: {out_dir}")
        if hasattr(engine, "post_run"):
            if captured is not None:
                engine.post_run(conf, out_dir, stdout=captured, ligands=inputs.get("ligands"))
            else:
                engine.post_run(conf, out_dir)
    return returncode


def run_from_config(config_path, *, dry_run: bool = False) -> int:
    conf = load_config(config_path)
    validate_config(conf)
    engine = get_engine(conf.engine)

    workdir = Path(conf.workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if not dry_run:
        from alchemfold._gpuinfo import print_run_info

        print_run_info(conf)

    ligand_file = getattr(conf, "ligand_file", None)
    if ligand_file:
        library = load_ligands_from_file(
            ligand_file, getattr(conf, "ligand_file_format", "auto")
        )
        if str(conf.engine) == "boltz":
            # Batched: one boltz call per library, one shared MSA, all poses in
            # one folder and all scores in one CSV (no per-ligand folders).
            from alchemfold.boltz.batch import run_library

            return run_library(conf, library, dry_run=dry_run)
        if str(conf.engine) == "diffdock":
            # Batched too: one DiffDock call, all poses in poses/, scores in one CSV.
            from alchemfold.diffdock.batch import run_library as run_diffdock_library

            return run_diffdock_library(conf, library, dry_run=dry_run)
        if str(conf.engine) == "gnina":
            # Batched: GNINA docks a whole multi-molecule SDF in one process.
            from alchemfold.gnina.batch import run_library as run_gnina_library

            return run_gnina_library(conf, library, dry_run=dry_run)
        print(f"Engine: {conf.engine}; screening {len(library)} ligand(s) from {ligand_file}")
        worst = 0
        for i, lig in enumerate(library, start=1):
            conf_i = copy.deepcopy(conf)
            conf_i.ligand_file = None
            chain_id = _screen_chain_id(conf_i)
            conf_i.ligands = [SimpleNamespace(id=chain_id, smiles=lig["smiles"])]
            # Scope pocket / affinity to the ligand being screened.
            if getattr(conf_i, "pocket", None):
                conf_i.pocket.binder = chain_id
            if getattr(conf_i, "predict_affinity", False):
                conf_i.affinity_binder = chain_id
            ligand_workdir = workdir / "ligands" / lig["id"]
            print(f"[{i}/{len(library)}] ligand {lig['id']}: {lig['smiles']}")
            rc = _run_one(engine, conf_i, ligand_workdir, dry_run=dry_run)
            worst = worst or rc
        if not dry_run and worst == 0:
            print(f"Screen complete. Per-ligand outputs under: {workdir / 'ligands'}")
            print("Feed a predicted complex into: "
                  "alchemforge openmm modeling build-soluble | build-membrane")
        return worst

    # Single complex (inline ligands).
    print(f"Engine: {conf.engine}")
    rc = _run_one(engine, conf, workdir, dry_run=dry_run)
    if not dry_run and rc == 0:
        print("Feed the predicted complex into: "
              "alchemforge openmm modeling build-soluble | build-membrane")
    return rc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="AlchemFold docking (multi-engine: Boltz-2, Chai-1, DiffDock-L, GNINA).",
    )
    parser.add_argument("--config", required=True, help="Docking YAML configuration")
    parser.add_argument("--dry-run", action="store_true",
                        help="Write engine inputs and print the command without running")
    args = parser.parse_args(argv)
    return run_from_config(Path(args.config), dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
