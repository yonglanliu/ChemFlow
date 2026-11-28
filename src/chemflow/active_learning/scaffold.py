"""Write the cluster-side helper assets (VSW template + wrappers) for a project.

`chemflow active-learn scaffold` copies these into the user's working directory so
they don't have to hand-copy scripts: the VSW input template, the oracle wrapper
(ligand-prep + dock + parse), the pose-score extractor, and a job monitor.
"""

from __future__ import annotations

import shutil
import stat
from pathlib import Path

# Engine-neutral helpers live in assets/, the Schrodinger ones in glide/.
_ASSET_DIRS = (Path(__file__).parent / "assets", Path(__file__).parent / "glide")


def _asset(name: str) -> Path:
    for directory in _ASSET_DIRS:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"no scaffold asset named {name!r} in "
                            + ", ".join(str(d) for d in _ASSET_DIRS))

# Which assets each oracle needs. VSW and Glide are different drivers — VSW chains
# the stages itself, glide_dock.sh runs LigPrep then Glide SP directly — so each
# ships its own template + wrapper. Both read their constraints from the grid.
_SETS = {
    "vsw": ["vsw_template.inp", "vsw_dock.sh", "extract_scores.py", "vsw_monitor.py",
            "run_al.sh", "stage_job.sh"],
    "glide": ["glide_template.in", "glide_dock.sh", "extract_scores.py",
              "vsw_monitor.py", "run_al.sh", "stage_job.sh"],
    # No "seed" set: round 0 is selected by the loop itself (workflows/seed.py),
    # or ahead of time with `chemflow active-learn seed`. The old seed_select.py
    # asset duplicated that code and could not even read compressed shards.
    # Sharded library prediction: splits the library, runs one chemprop call per
    # shard (as a SLURM array when there is one), merges to id,pred,sigma,smiles.
    "predict": ["predict_shards.sh", "stage_job.sh"],
    # The sbatch launcher for the loop itself: one allocation, subjobs on localhost.
    "slurm": ["run_al.sh", "stage_job.sh"],
    "all": ["vsw_template.inp", "vsw_dock.sh", "glide_template.in", "glide_dock.sh",
            "extract_scores.py", "vsw_monitor.py", "predict_shards.sh", "run_al.sh",
            "stage_job.sh"],
}


def write_assets(dest, which: str = "all", *, force: bool = False) -> list[Path]:
    """Copy the asset set ``which`` into ``dest``. Returns the files written."""
    names = _SETS.get(which)
    if names is None:
        raise ValueError(f"unknown asset set {which!r}; choose one of {sorted(_SETS)}")
    dest = Path(dest).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name in dict.fromkeys(names):          # dedupe, keep order
        src = _asset(name)
        dst = dest / name
        if dst.exists() and not force:
            print(f"  skip (exists): {dst}  (use --force to overwrite)")
            continue
        shutil.copyfile(src, dst)
        if name.endswith(".sh"):
            dst.chmod(dst.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written.append(dst)
        print(f"  wrote {dst}")
    return written
