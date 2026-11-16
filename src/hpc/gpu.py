"""GPU detection shared by every module.

Consolidates what used to be ``alchemfold/_gpuinfo.py`` plus the ad-hoc
``nvidia-smi`` heredoc the desktop pasted into generated SLURM scripts, so a
log always opens with the same report: which node, which SLURM job, which GPU.
GPU model is the single biggest factor in co-folding and MD throughput.
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess

# GPUs without native bfloat16: bf16 autocast (Boltz, OpenFold-style models)
# runs far slower on these.
NO_BF16 = ("P100", "V100", "P40", "K80", "T4", "GTX", "Quadro P", "Quadro M")


def visible_gpus(timeout: int = 20) -> list[dict[str, str]]:
    """``[{index, name, memory, driver}, ...]`` from nvidia-smi; empty if none."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=index,name,memory.total,driver_version",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=timeout, check=False).stdout.strip()
    except Exception:
        return []
    gpus = []
    for row in out.splitlines():
        parts = [p.strip() for p in row.split(",")]
        if len(parts) >= 4:
            gpus.append({"index": parts[0], "name": parts[1],
                         "memory": parts[2], "driver": parts[3]})
    return gpus


def unsupported_gpus(min_cc: float = 7.5, timeout: int = 20) -> list[tuple[str, float]]:
    """``[(name, compute_capability), ...]`` of visible GPUs below ``min_cc``.

    Current PyTorch wheels (Boltz-2's env: torch 2.15 + cu13x) ship kernels only for
    CC >= 7.5, so a P100 (6.0) or V100 (7.0) dies with "no kernel image is available".
    Needs a driver whose nvidia-smi knows ``compute_cap``; returns [] when unknown.
    """
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=timeout, check=False).stdout.strip()
    except Exception:
        return []
    bad = []
    for row in out.splitlines():
        name, _, cap = row.rpartition(",")
        try:
            value = float(cap.strip())
        except ValueError:
            continue
        if value < min_cc:
            bad.append((name.strip(), value))
    return bad


def slow_bf16(names: list[str]) -> list[str]:
    """Which of these GPU names lack native bfloat16."""
    return [n for n in names if any(tag in n for tag in NO_BF16)]


def gpu_report() -> list[str]:
    """Human-readable lines describing the host, SLURM job and visible GPUs."""
    lines = [f"Host: {socket.gethostname()}"]
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        lines.append(f"SLURM job: {job}"
                     + (f" (array task {task})" if task is not None else ""))
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        lines.append(f"CUDA_VISIBLE_DEVICES: {cvd or '(empty)'}")

    if not shutil.which("nvidia-smi"):
        lines.append("GPU: nvidia-smi not found (CPU node, or driver tools not on PATH)")
        return lines
    gpus = visible_gpus()
    if not gpus:
        lines.append("GPU: none visible")
        return lines
    for gpu in gpus:
        lines.append(f"GPU {gpu['index']}: {gpu['name']}, {gpu['memory']}, "
                     f"driver {gpu['driver']}")
    slow = slow_bf16([g["name"] for g in gpus])
    if slow:
        lines.append(
            f"WARNING: {slow[0]} has no native bfloat16 — bf16 autocast is much "
            "slower here; an A100/L40/H100 is typically several times faster.")
    return lines


def gpu_used_summary(conf=None) -> str:
    """One line naming the GPU(s) a run uses, for progress output.

    e.g. ``GPU used: NVIDIA L40S (46068 MiB) x1 on cn0223 [SLURM 35828219.3, CUDA_VISIBLE_DEVICES=0]``.
    """
    if conf is not None and str(getattr(conf, "accelerator", "gpu")) != "gpu":
        return "GPU used: none (accelerator: cpu)"
    gpus = visible_gpus()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not gpus:
        return "GPU used: none visible"
    want = int(getattr(conf, "devices", 0) or 0) if conf is not None else 0
    ids = [i.strip() for i in (cvd or "").split(",") if i.strip().isdigit()]
    if ids:  # nvidia-smi may list every card; narrow to those SLURM exposed to us
        picked = [g for g in gpus if g["index"] in ids] or gpus
    else:
        picked = gpus
    if want:
        picked = picked[:want] or picked
    names = sorted({g["name"] for g in picked})
    text = (f"GPU used: {', '.join(names)} ({picked[0]['memory']}) x{len(picked)} "
            f"on {socket.gethostname()}")
    bits = []
    job = os.environ.get("SLURM_JOB_ID")
    if job:
        task = os.environ.get("SLURM_ARRAY_TASK_ID")
        bits.append(f"SLURM {job}" + (f"_{task}" if task is not None else ""))
    if cvd is not None:
        bits.append(f"CUDA_VISIBLE_DEVICES={cvd or '(empty)'}")
    return text + (f" [{', '.join(bits)}]" if bits else "")


def print_run_info(conf=None) -> None:
    """Print the GPU report (skipped for CPU-only runs)."""
    if conf is not None and str(getattr(conf, "accelerator", "gpu")) != "gpu":
        print("Accelerator: cpu")
        return
    for line in gpu_report():
        print(line, flush=True)


def report_snippet() -> str:
    """A shell fragment that prints the same report from inside a SLURM script.

    Used by the generated job scripts, which run before this package is
    necessarily importable in the activated env.
    """
    return (
        'echo "Host: $(hostname)"\n'
        'echo "SLURM job: ${SLURM_JOB_ID:-none}'
        '${SLURM_ARRAY_TASK_ID:+ (array task $SLURM_ARRAY_TASK_ID)}"\n'
        "command -v nvidia-smi >/dev/null && nvidia-smi -L || "
        'echo "GPU: nvidia-smi not found"\n'
    )
