"""Submitting the loop to SLURM: one allocation for the whole campaign.

`chemflow active-learn run` is a driver that blocks: it docks a batch, waits for
the poses, trains, predicts, and goes round again. So it is not a job that fans
out — it is ONE long job that holds cores for the oracle's subjobs
(``-HOST localhost:N``) and, optionally, a GPU for the surrogate.

This module renders that job's script from the shared SLURM presets
(``hpc/presets/active_learning.yaml``) plus the al.yaml itself: the config says
which modules to load and how many CPUs the oracle command asks Schrodinger for,
and those must agree with the allocation or the run quietly oversubscribes the
node. Checking it here means finding out at submit time instead of three hours
into a round.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

from hpc import slurm
from hpc.resources import Resources

from chemflow.active_learning.workflows.utils import load_config

MODULE = "active_learning"

__all__ = ["MODULE", "load_config", "resolve", "warnings", "render_submit_script",
           "write_submit_script"]


def _oracle_cpus(conf: dict) -> int:
    """CPUs the oracle command hands Schrodinger, or 0 when it says nothing.

    The wrapper contract is positional — ``bash vsw_dock.sh {batch} {receptor}
    {out} <glide cpus> <ligprep cpus> …`` — so the first bare integer after the
    three placeholders is the Glide process count.
    """
    command = str(conf.get("oracle_command") or "")
    if "{out}" not in command:
        return 0
    tail = command.split("{out}", 1)[1]
    match = re.search(r"\s(\d+)\b", tail)
    return int(match.group(1)) if match else 0


def _scratch_gb(res: Resources) -> int:
    try:
        return int(str(res.extra.get("lscratch", 0)).strip() or 0)
    except (TypeError, ValueError):
        return 0


def _with_scratch(directives: str, gb: int) -> str:
    """Fold ``lscratch:N`` into the --gres line (a second line would replace it)."""
    if gb <= 0:
        return directives
    lines = directives.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("#SBATCH --gres="):
            lines[i] = f"{line},lscratch:{gb}"
            break
    else:
        lines.append(f"#SBATCH --gres=lscratch:{gb}")
    return "\n".join(lines) + "\n"


def resolve(preset: str | None = None, override: dict | None = None) -> Resources:
    """The allocation for a loop job: a preset, with the form's fields on top."""
    from hpc import presets

    return presets.resources(MODULE, preset, override)


def warnings(conf: dict, res: Resources) -> list[str]:
    """Everything about this pairing that will bite later, in plain words."""
    from chemflow.active_learning.workflows.utils import stage_policy

    out: list[str] = []
    submitted = stage_policy(conf)
    asked = _oracle_cpus(conf)
    if asked and asked > res.cpus_per_task and not submitted.get("dock"):
        out.append(
            f"the oracle command asks Schrodinger for {asked} processes but the job "
            f"holds {res.cpus_per_task} cpu(s) — they will oversubscribe the node and "
            "every subjob runs slowly")
    modules = [m for m in (conf.get("modules") or []) if str(m).strip()]
    engine = str(conf.get("docking_engine") or "")
    if engine in ("vsw", "glide"):
        from chemflow.active_learning.glide.grid import grid_problem

        problem = grid_problem(conf.get("receptor") or "")
        if problem:
            out.append(f"the Glide grid cannot be read: {problem}")
    if engine in ("vsw", "glide") and not modules:
        out.append(f"{engine} needs Schrodinger but the config lists no modules — "
                   "add `modules: [schrodinger]` or the job will fail at round 0")
    if engine in ("gnina", "diffdock", "boltz2") and res.gpus <= 0 \
            and not submitted.get("dock"):
        out.append(f"{engine} needs a GPU but this allocation asks for none "
                   "(or submit it: stage_jobs: {dock: submit})")
    if str(conf.get("rescore") or "none") != "none" and res.gpus <= 0 \
            and not submitted.get("rescore"):
        out.append("the GNINA rescore needs a GPU but this allocation asks for none "
                   "(or submit it: stage_jobs: {rescore: submit})")
    if submitted and res.gpus > 0 and submitted.get("train") and submitted.get("rescore"):
        out.append("every GPU stage is submitted separately, so the GPU in this "
                   "allocation would sit idle — the al-cpu-driver preset is cheaper")
    return out


def render_submit_script(config: str | Path, res: Resources, *,
                         job_name: str = "al_loop") -> str:
    """The sbatch script that runs the whole loop in this allocation."""
    config = Path(config).expanduser().resolve()
    conf = load_config(config)
    modules = [m for m in (conf.get("modules") or []) if str(m).strip()]
    rescore_modules = [m for m in (conf.get("rescore_modules") or []) if str(m).strip()]
    for m in rescore_modules:                      # the rescore runs in this job too
        if m not in modules:
            modules.append(m)
    # The config's modules are the authority — it is the file the loop reads — but
    # a preset may add site-specific ones (a compiler, a licence server).
    preset_modules = [m for m in str(res.modules or "").replace(",", " ").split()
                      if m not in modules]
    res = res.merged({"modules": " ".join(modules + preset_modules)})

    gb = _scratch_gb(res)
    head = _with_scratch(
        slurm.directives(res, job_name=job_name, output="%x_%j.out"), gb)
    env = slurm.environment(res)
    notes = "".join(f"# NOTE: {w}\n" for w in warnings(conf, res))

    scratch = ""
    if gb > 0:
        scratch = (
            '\n# Node-local scratch for Schrodinger. Wiped when the job ends.\n'
            'export SCHRODINGER_TMPDIR="/lscratch/${SLURM_JOB_ID}"\n'
            'mkdir -p "$SCHRODINGER_TMPDIR"\n')

    # Stages that are submitted start from a bare environment on another node,
    # so they need to be told how to get back into this one.
    from chemflow.active_learning.workflows.utils import stage_policy

    submitted = [s for s, on in stage_policy(conf).items() if on]
    stages_env = ""
    if submitted:
        stages_env = (
            f'\n# Submitted per stage ({", ".join(sorted(submitted))}): each runs as\n'
            "# its own SLURM job (stage_job.sh, sbatch --wait). These say how such a\n"
            "# job rejoins this environment.\n"
            + (f'export STAGE_ENV="{res.conda_env}"\n' if res.conda_env else "")
            + (f'export STAGE_MODULES="{res.modules}"\n' if res.modules else "")
            + 'export STAGE_LOGDIR="$PWD/stage_jobs"\n')

    if submitted:
        how = (f"# This job is the DRIVER only: {', '.join(sorted(submitted))} each run as\n"
               f"# their own SLURM job (sbatch --wait), so this allocation needs just\n"
               f"# {res.cpus_per_task} cpu(s) to sit and orchestrate. Watch them in sjobs as al_<stage>.")
    else:
        how = (f"# The driver blocks on each stage, so the oracle's subjobs run on this node\n"
               f"# (-HOST localhost:{res.cpus_per_task}) and `sjobs` shows ONE job, not a page of\n"
               f"# pending subjobs.")

    return f"""#!/bin/bash
# {job_name} — the active-learning loop, start to finish, in ONE allocation.
#
# Written by `chemflow active-learn submit`. Re-run that command to regenerate
# it, or edit this file and `sbatch` it yourself; the loop reads everything else
# from the config below.
#
#   sbatch {job_name}.sh
#
{how}
# Interrupted? Resubmit: the loop picks up from the last round folder it finished.
{notes}
{head}
set -euo pipefail

{env}{scratch}{stages_env}
# Lightning/DDP leftovers from another step confuse the trainer.
unset WORLD_SIZE RANK LOCAL_RANK MASTER_ADDR MASTER_PORT
export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{res.cpus_per_task}}}"

cd {shlex.quote(str(config.parent))}
echo "node $(hostname) | cpus ${{SLURM_CPUS_PER_TASK:-?}} | gpus ${{SLURM_GPUS_ON_NODE:-0}}"
chemflow active-learn run {shlex.quote(config.name)}
"""


def write_submit_script(config: str | Path, res: Resources, *,
                        job_name: str = "al_loop",
                        path: str | Path | None = None) -> Path:
    """Render the script next to the config (or at ``path``) and return it."""
    config = Path(config).expanduser().resolve()
    target = Path(path).expanduser() if path else config.parent / f"{job_name}.sh"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(render_submit_script(config, res, job_name=job_name),
                      encoding="utf-8")
    target.chmod(0o755)
    return target
