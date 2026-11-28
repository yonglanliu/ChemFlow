"""Where a linker-design job puts its files.

Project rule: a job name means **everything for that job lives under
``<workdir>/<job_name>/``**, split so the folder is readable six months later — what went in,
what was submitted, what came out — rather than one directory of mixed artefacts.

    <workdir>/<job_name>/
        inputs/        head1.sdf, head2.sdf, protein*.pdb, warheads.smi
        scripts/       <job_name>.sh          (the sbatch script, if submitted)
        results/       linkers.csv, protacs.smi, sampled_linkers.sdf, poses
        steer/         the RL run: its TOML, checkpoint, per-step CSV, tb_logs
        sampling.csv, reinvent.log, reinvent_sampling.toml   (REINVENT's own output)

Pure paths: nothing here touches the filesystem unless you call :meth:`JobPaths.create`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_JOB_NAME = "linker_design"


def safe_job_name(name: str | None) -> str:
    """A job name usable as both a folder name and a SLURM ``--job-name``."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name or "").strip()).strip("_.")
    return cleaned or DEFAULT_JOB_NAME


@dataclass(frozen=True)
class JobPaths:
    """The folders of one job. ``root`` is ``<workdir>/<job_name>``."""

    root: Path
    job_name: str

    @property
    def inputs(self) -> Path:
        return self.root / "inputs"

    @property
    def scripts(self) -> Path:
        return self.root / "scripts"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def steer(self) -> Path:
        return self.root / "steer"

    @property
    def sdf(self) -> Path:
        """The cumulative SDF every run of this job appends to."""
        return self.results / "sampled_linkers.sdf"

    @property
    def script(self) -> Path:
        return self.scripts / f"{self.job_name}.sh"

    def create(self) -> "JobPaths":
        """Make the folders (idempotent) and return self, for chaining."""
        for folder in (self.root, self.inputs, self.scripts, self.results):
            folder.mkdir(parents=True, exist_ok=True)
        return self


def job_paths(workdir: str | Path, job_name: str | None = None) -> JobPaths:
    """Resolve ``<workdir>/<job_name>``.

    A job name that is already the last element of ``workdir`` is not repeated — pointing the
    working folder straight at a job folder should not create ``my_run/my_run``.
    """
    name = safe_job_name(job_name)
    base = Path(workdir).expanduser()
    root = base if base.name == name else base / name
    return JobPaths(root=root.resolve(), job_name=name)


def resolve_out_dir(out_dir: str | Path | None, job_name: str | None,
                    workdir: str | Path = ".") -> JobPaths:
    """What the CLI needs: an explicit ``-o`` wins, otherwise the job name names the folder."""
    if out_dir:
        path = Path(out_dir).expanduser()
        root = path if path.is_absolute() else Path(workdir).expanduser() / path
        return JobPaths(root=root.resolve(), job_name=safe_job_name(job_name or path.name))
    return job_paths(workdir, job_name)
