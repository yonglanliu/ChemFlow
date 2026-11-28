"""Submitting a linker-design run to SLURM: one allocation for the whole workflow.

`chemflow generate reinvent linker` is a single blocking driver — optional RL steering,
then sampling (possibly several rounds), then scoring and the 3D fit. Nothing fans out, so
this is one long job rather than an array, and the script simply re-runs the command the
user already typed on a compute node.

What this adds over hand-writing an sbatch file is the agreement check in :func:`warnings`:
steering without a GPU, a large ``--fit-top`` on few cores, or a walltime that cannot plausibly
hold a steering run are all caught before the job is queued rather than four hours in.

Resources come from the shared presets (``hpc/presets/linker.yaml``); nothing here invents
SLURM syntax — :mod:`hpc.slurm` renders the directives.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from hpc import slurm
from hpc.resources import Resources

MODULE = "linker"

__all__ = ["MODULE", "resolve", "warnings", "rebuild_command", "build_linker_command",
           "render_submit_script", "write_submit_script"]

# Flags that must not survive into the script: they are about *submitting*, not about the run.
_SUBMIT_ONLY = {
    "--submit", "--dry-run-submit", "--list-hpc-presets",
}
_SUBMIT_ONLY_WITH_VALUE = {
    "--hpc-preset", "--partition", "--account", "--cpus", "--mem", "--walltime",
    "--gpus", "--gpu-type", "--conda-env", "--job-name", "--script",
}


def resolve(preset: str | None = None, override: dict | None = None) -> Resources:
    """The allocation for a linker job: a preset, with CLI overrides on top."""
    from hpc import presets

    return presets.resources(MODULE, preset, override)


def rebuild_command(argv: list[str]) -> list[str]:
    """The original command with the submit-only flags stripped.

    ``argv`` must include the program name (``["chemflow", "generate", ...]``) — the script
    has to be able to invoke it. The job then runs exactly what the user asked for locally,
    which keeps one source of truth: there is no second code path that could drift from the
    interactive one.
    """
    out: list[str] = []
    skip_next = False
    for token in argv:
        if skip_next:
            skip_next = False
            continue
        name = token.split("=", 1)[0]
        if name in _SUBMIT_ONLY:
            continue
        if name in _SUBMIT_ONLY_WITH_VALUE:
            if "=" not in token:
                skip_next = True
            continue
        out.append(token)
    return out


def _hours(time_spec: str) -> float:
    """SLURM walltime as hours; 0 when it cannot be read."""
    text = str(time_spec or "").strip()
    if not text:
        return 0.0
    days, _, rest = text.partition("-")
    if not rest:
        days, rest = "0", text
    parts = [p for p in rest.split(":") if p != ""]
    try:
        nums = [float(p) for p in parts]
        total = float(days) * 24.0
    except ValueError:
        return 0.0
    for value, unit in zip(nums, (1.0, 1 / 60.0, 1 / 3600.0)):
        total += value * unit
    return total


def warnings(res: Resources, *, steering: bool = False, fit_top: int = 0,
             rounds: int = 1, num_smiles: int = 0) -> list[str]:
    """Everything about this pairing that will bite later, in plain words."""
    out: list[str] = []
    hours = _hours(res.time)
    if steering and res.gpus <= 0:
        out.append("steering is on but this allocation has no GPU — reinforcement learning "
                   "on CPU takes hours per run; use linker-gpu, or drop --want-in-window "
                   "steering and sample from a prior/.chkpt instead")
    if not steering and res.gpus > 0:
        out.append("no steering in this run, so the GPU will sit almost idle — "
                   "linker-cpu is cheaper and usually queues sooner")
    if fit_top >= 200 and res.cpus_per_task < 8:
        out.append(f"--fit-top {fit_top} on {res.cpus_per_task} cpu(s): the 3D fit is RDKit "
                   "conformer embedding and will dominate the wall clock — raise --cpus or "
                   "lower --fit-top")
    if steering and 0 < hours < 4:
        out.append(f"--time {res.time} is short for a steering run; if the job is killed "
                   "mid-training no checkpoint is written and the whole run is lost")
    if rounds > 1 and num_smiles and 0 < hours < 2:
        out.append(f"up to {rounds} sampling rounds of {num_smiles} in {res.time} may not "
                   "finish; each round is a full model load plus generation")
    return out


def build_linker_command(*, head1_file, atom1: int, head2_file, atom2: int,
                         out_dir, prior=None, library=None, reinvent_command: str = "reinvent",
                         protein_files=(), num: int = 200, fit_top: int = 50,
                         device: str = "cpu", seed: int | None = None,
                         min_length: int | None = None, max_length: int | None = None,
                         min_rings: int | None = None, max_rings: int | None = None,
                         want_in_window: int = 0, max_rounds: int = 12,
                         steer=None, pose_reward: bool = True, fit_threads: int = 0,
                         sampling: str = "etkdg", conformers=None, mc_steps: int = 200,
                         warheads: str = "fixed", n_confs: int = 0, ccd_probe: int = 10,
                         program: str = "chemflow") -> list[str]:
    """The ``chemflow generate reinvent linker`` argv for a set of desktop settings.

    The desktop holds molecules in memory, not as a command line, so submitting from it means
    writing the inputs out and reconstructing the equivalent command. Keeping that
    reconstruction here — away from Qt — is what makes it testable.
    """
    argv = [program, "generate", "reinvent", "linker",
            "--head1-file", str(head1_file), "--atom1", str(int(atom1)),
            "--head2-file", str(head2_file), "--atom2", str(int(atom2)),
            "-o", str(out_dir)]
    for protein in protein_files:
        argv += ["--protein", str(protein)]
    if library:
        argv += ["--library", str(library)]
    else:
        argv += ["--prior", str(prior), "--reinvent-command", str(reinvent_command),
                 "--num", str(int(num)), "--device", str(device)]
        if seed is not None:
            argv += ["--seed", str(int(seed))]
        if want_in_window:
            argv += ["--want-in-window", str(int(want_in_window)),
                     "--max-rounds", str(int(max_rounds))]
        if steer is not None:
            argv += ["--steer",
                     "--steer-steps", str(int(steer.steps)),
                     "--steer-batch", str(int(steer.batch_size)),
                     "--steer-sigma", f"{float(steer.sigma):g}",
                     "--steer-rate", f"{float(steer.rate):g}",
                     "--steer-stop-score", f"{float(steer.stop_score):g}"]
            if not pose_reward:
                argv.append("--no-pose-reward")
    if min_length is not None:
        argv += ["--min-length", str(int(min_length))]
    if max_length is not None:
        argv += ["--max-length", str(int(max_length))]
    if min_rings is not None:
        argv += ["--min-rings", str(int(min_rings))]
    if max_rings is not None:
        argv += ["--max-rings", str(int(max_rings))]
    argv += ["--fit-top", str(int(fit_top))]
    if fit_top > 0 and warheads and warheads != "fixed":
        argv += ["--warheads", str(warheads)]
    if fit_top > 0 and sampling and sampling != "etkdg":
        # Only emitted when it differs from the default, so a generated script
        # stays readable and a reader can see at a glance what is non-standard.
        argv += ["--sampling", str(sampling)]
        if sampling == "presampled" and conformers:
            argv += ["--conformers", str(conformers)]
        if sampling == "mcmm":
            argv += ["--mc-steps", str(int(mc_steps))]
        if sampling == "ccd" and int(ccd_probe) != 10:
            argv += ["--ccd-probe", str(int(ccd_probe))]
        if n_confs:
            argv += ["--n-confs", str(int(n_confs))]
    if fit_threads:
        # One fit process per allocated core: the slow stage is per-molecule and independent.
        argv += ["--fit-workers", str(int(fit_threads))]
    return argv


def render_submit_script(argv: list[str], res: Resources, *, job_name: str = "linker",
                         workdir: str | Path = ".", notes: list[str] | None = None) -> str:
    """The sbatch script that runs the whole linker workflow in this allocation."""
    command = " ".join(shlex.quote(t) for t in rebuild_command(argv))
    head = slurm.directives(res, job_name=job_name, output="%x_%j.out")
    env = slurm.environment(res)
    note_block = "".join(f"# NOTE: {n}\n" for n in (notes or []))
    return f"""#!/bin/bash
# {job_name} — PROTAC / bitopic linker design, start to finish, in ONE allocation.
#
# Written by `chemflow generate reinvent linker --submit`. Re-run that to regenerate
# it, or edit this file and sbatch it yourself — it is an ordinary shell script.
#
#   sbatch {job_name}.sh
#
# The run is a single blocking driver (optional RL steering, then sampling, then
# scoring and the 3D fit), so this is one long job and not an array.
{note_block}{head}
set -euo pipefail

{env}
# Unbuffered, or Python holds the progress lines in a pipe buffer and the .out file stays
# empty until the job ends — which is indistinguishable from a hung job.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{res.cpus_per_task}}}"

cd {shlex.quote(str(Path(workdir).expanduser().resolve()))}
echo "node $(hostname) | cpus ${{SLURM_CPUS_PER_TASK:-?}} | gpus ${{SLURM_GPUS_ON_NODE:-0}}"
echo "started $(date '+%Y-%m-%d %H:%M:%S')"
{command}
echo "finished $(date '+%Y-%m-%d %H:%M:%S')"
"""


def write_submit_script(argv: list[str], res: Resources, *, job_name: str = "linker",
                        workdir: str | Path = ".", path: str | Path | None = None,
                        notes: list[str] | None = None) -> Path:
    """Render the script into the output folder (or at ``path``) and return it."""
    target = Path(path).expanduser() if path else Path(workdir).expanduser() / f"{job_name}.sh"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        render_submit_script(argv, res, job_name=job_name, workdir=workdir, notes=notes),
        encoding="utf-8")
    target.chmod(0o755)
    return target
