"""``chemflow install autodock-gpu`` — AutoDock 4 on a GPU, built from source.

    chemflow install autodock-gpu                      # env + clone + build
    chemflow install autodock-gpu --numwi 128          # work items per block
    chemflow install autodock-gpu --device OCLGPU      # OpenCL instead of CUDA
    chemflow install autodock-gpu --targets 86         # compute capability
    chemflow install autodock-gpu --dir /data/ad-gpu   # keep it off HOME
    chemflow install autodock-gpu --dry-run
    chemflow install autodock-gpu status               # binary, GPU, autogrid4

AutoDock-GPU has no conda package worth relying on, and the work-group size is
**compiled in** — ``make DEVICE=CUDA NUMWI=64`` produces ``autodock_gpu_64wi``
— so this installer does what the upstream instructions do, inside an env that
supplies nvcc, the CUDA runtime and autogrid4.

It is AutoDock 4, not Vina: it scores against precomputed grid maps rather than
a box given at run time, so ``autogrid`` is part of the env rather than an
afterthought.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_DEFAULT_ENV = "autodock-gpu"
_ENV_FILE = "environment-autodock-gpu.yaml"
_REPO = "https://github.com/ccsb-scripps/AutoDock-GPU"
_VALID_NUMWI = (1, 2, 4, 8, 16, 32, 64, 128, 256)
_FALLBACK_PACKAGES = ("python=3.11", "pip", "make", "cmake", "git",
                      "c-compiler", "cxx-compiler", "cuda-version=12.*",
                      "cuda-nvcc", "cuda-cudart-dev", "cuda-libraries-dev",
                      "autogrid", "meeko>=0.5", "rdkit>=2023.09",
                      "openbabel>=3.1", "numpy", "pandas", "pyyaml", "tqdm")
_CHANNELS = ("conda-forge", "bioconda")


def _conda_tool(prefer_mamba: bool = True) -> str | None:
    for tool in (("mamba", "conda") if prefer_mamba else ("conda", "mamba")):
        if shutil.which(tool):
            return tool
    return None


def env_file() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "env" / _ENV_FILE
        if candidate.is_file():
            return candidate
    return None


def default_dir() -> str:
    """``<ChemFlow root>/AutoDock-GPU`` — a sibling of src/, like DiffDock/."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "env" / _ENV_FILE).is_file():
            return str(parent / "AutoDock-GPU")
    return "~/AutoDock-GPU"


def binary_name(numwi: int) -> str:
    return f"autodock_gpu_{int(numwi)}wi"


def env_commands(env: str, *, tool: str, yaml_path: Path | None = None,
                 exists: bool = False) -> list[list[str]]:
    """Just the conda part, so the tests can read it without a GPU."""
    if yaml_path is not None:
        if exists:
            return [[tool, "env", "update", "-n", env, "-f", str(yaml_path), "--prune"]]
        return [[tool, "env", "create", "-n", env, "-f", str(yaml_path)]]
    channels: list[str] = []
    for channel in _CHANNELS:
        channels += ["-c", channel]
    return [[tool, "install" if exists else "create", "-y", "-n", env,
             *channels, *_FALLBACK_PACKAGES]]


def build_commands(folder: Path, *, tool: str, env: str, device: str = "CUDA",
                   numwi: int = 64, targets: str = "",
                   cloned: bool = False) -> list[list[str]]:
    """Clone (if needed) and ``make`` inside the env. Pure, for testing."""
    commands: list[list[str]] = []
    if not cloned:
        commands.append(["git", "clone", "--depth", "1", _REPO, str(folder)])
    make = [tool, "run", "-n", env, "make", "-C", str(folder),
            f"DEVICE={device}", f"NUMWI={int(numwi)}"]
    if targets:
        make.append(f'TARGETS={targets}')
    commands.append(make)
    return commands


def _env_exists(tool: str, env: str) -> bool:
    """False when the tool is missing too — a dry run must not need conda."""
    try:
        return subprocess.run([tool, "run", "-n", env, "python", "-c", ""],
                              capture_output=True).returncode == 0
    except (FileNotFoundError, OSError):
        return False


_PROBE_SOURCE = r'''
import json, os, shutil, subprocess, sys
report = {"autogrid": shutil.which("autogrid4") or "",
          "nvcc": shutil.which("nvcc") or "",
          "obabel": shutil.which("obabel") or ""}
folder = sys.argv[1] if len(sys.argv) > 1 else ""
found = []
if folder and os.path.isdir(os.path.join(folder, "bin")):
    for name in sorted(os.listdir(os.path.join(folder, "bin"))):
        if name.startswith("autodock_"):
            found.append(os.path.join(folder, "bin", name))
report["binaries"] = found or ([shutil.which("autodock_gpu_64wi")]
                               if shutil.which("autodock_gpu_64wi") else [])
try:
    import meeko
    report["meeko"] = str(getattr(meeko, "__version__", "") or "yes")
except BaseException as exc:
    report["meeko"] = ""
try:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name",
                          "--format=csv,noheader"], capture_output=True,
                         text=True, timeout=30)
    report["gpu"] = (out.stdout or "").strip().splitlines()[:4]
except BaseException:
    report["gpu"] = []
print("CHEMFLOW_ADGPU_PROBE " + json.dumps(report))
'''


def _probe(tool: str, env: str, folder: str) -> dict:
    import json

    try:
        result = subprocess.run(
            [tool, "run", "-n", env, "python", "-c", _PROBE_SOURCE, folder],
            capture_output=True, text=True)
    except (FileNotFoundError, OSError) as exc:
        print(f"could not run {tool}: {exc}", file=sys.stderr)
        return {}
    for line in (result.stdout or "").splitlines():
        if line.startswith("CHEMFLOW_ADGPU_PROBE "):
            try:
                return json.loads(line.split(" ", 1)[1])
            except ValueError:
                break
    print(f"could not inspect env '{env}':\n"
          f"{(result.stderr or '').strip()[:500]}", file=sys.stderr)
    return {}


def _print_report(report: dict, env: str) -> None:
    if not report:
        return
    binaries = report.get("binaries") or []
    if binaries:
        for path in binaries:
            print(f"  {'binary':10s}-> {path}")
    else:
        print(f"  {'binary':10s}-> not built yet")
    print(f"  {'autogrid4':10s}-> {report.get('autogrid') or 'MISSING — no grid maps without it'}")
    print(f"  {'meeko':10s}-> {report.get('meeko') or 'not importable'}")
    print(f"  {'nvcc':10s}-> {report.get('nvcc') or 'not in this env'}")
    gpus = report.get("gpu") or []
    print(f"  {'GPU':10s}-> " + (", ".join(gpus) if gpus else
                                 "not visible from here (expected on a login node)"))
    usable = bool(binaries) and bool(report.get("autogrid"))
    print(f"\n  AutoDock-GPU usable: {'yes' if usable else 'no'} (env '{env}')")


def _install(args) -> int:
    tool = args.tool or _conda_tool()
    if not tool:
        print("error: neither mamba nor conda found on PATH. On HPC, load conda "
              "first, then retry; otherwise install Miniforge.", file=sys.stderr)
        return 1
    if int(args.numwi) not in _VALID_NUMWI:
        print(f"error: --numwi must be one of {', '.join(map(str, _VALID_NUMWI))} "
              "(it is compiled in, and names the binary)", file=sys.stderr)
        return 1

    folder = Path(args.dir).expanduser() if args.dir else Path(default_dir()).expanduser()
    yaml_path = None if args.no_env_file else env_file()
    commands: list[list[str]] = []

    exists = _env_exists(tool, args.env)
    if args.recreate and exists:
        commands.append([tool, "env", "remove", "-y", "-n", args.env])
        exists = False
    elif exists:
        print(f"Environment '{args.env}' already exists — updating it "
              "(use --recreate for a clean rebuild).")
    if not args.no_env:
        commands += env_commands(args.env, tool=tool, yaml_path=yaml_path,
                                 exists=exists)
    commands += build_commands(folder, tool=tool, env=args.env,
                               device=args.device, numwi=args.numwi,
                               targets=args.targets or "",
                               cloned=(folder / "Makefile").is_file())

    for command in commands:
        print("$ " + " ".join(command))
        if args.dry_run:
            continue
        rc = subprocess.run(command, check=False,
                            env={**os.environ,
                                 "GPU_INCLUDE_PATH": os.environ.get("GPU_INCLUDE_PATH", ""),
                                 "GPU_LIBRARY_PATH": os.environ.get("GPU_LIBRARY_PATH", "")}
                            ).returncode
        if rc != 0:
            print(f"error: command failed (exit {rc}): {' '.join(command)}",
                  file=sys.stderr)
            if "make" in command:
                print("hint: the build needs nvcc and the CUDA headers. Inside "
                      "this env they come from cuda-nvcc / cuda-cudart-dev; with "
                      "a system CUDA set GPU_INCLUDE_PATH and GPU_LIBRARY_PATH "
                      "to its include/ and lib64/ and retry. For a non-NVIDIA "
                      "card use --device OCLGPU.", file=sys.stderr)
            return rc
    if args.dry_run:
        return 0

    print()
    _print_report(_probe(tool, args.env, str(folder)), args.env)
    print(f"\nBinary: {folder / 'bin' / binary_name(args.numwi)}")
    print("Write a config for it with:")
    print("    chemflow docking generate --engine autodock-gpu -o autodock-gpu.yaml")
    print("\nRemember the maps: AutoDock-GPU scores against autogrid4 grids, so "
          "build them first (or set maps.autogrid.enabled in the config).")
    return 0


def _status(args) -> int:
    tool = args.tool or _conda_tool()
    folder = Path(args.dir).expanduser() if args.dir else Path(default_dir()).expanduser()
    print(f"AutoDock-GPU environment: {args.env}")
    print(f"  source: {folder}{'' if folder.is_dir() else '  (not cloned yet)'}")
    path = env_file()
    print(f"  env file: {path if path else '(not found — package-list install)'}")
    if not tool:
        print("  (no conda/mamba on PATH to inspect it)")
        return 0
    if not _env_exists(tool, args.env):
        print(f"  env '{args.env}' does not exist yet — run: "
              "chemflow install autodock-gpu")
        return 0
    _print_report(_probe(tool, args.env, str(folder)), args.env)
    return 0


def add_autodock_gpu_install_parser(subparsers, aliases: tuple[str, ...] = ()) -> None:
    parser = subparsers.add_parser(
        "autodock-gpu", aliases=list(aliases),
        help="Build AutoDock-GPU (AutoDock 4 on a GPU) and install autogrid4")
    commands = parser.add_subparsers(dest="autodock_gpu_env_command",
                                     required=False, metavar="[ACTION]")

    install = parser      # `chemflow install autodock-gpu` IS the install action
    install.add_argument("--env", default=_DEFAULT_ENV,
                         help=f"conda env name (default {_DEFAULT_ENV})")
    install.add_argument("--dir", default=None,
                         help=f"where to clone and build (default {default_dir()})")
    install.add_argument("--device", default="CUDA",
                         choices=["CUDA", "OCLGPU", "OPENCL", "GPU", "CPU"],
                         help="build target (default CUDA; OCLGPU for non-NVIDIA)")
    install.add_argument("--numwi", type=int, default=64,
                         help="work items per block, compiled in and part of the "
                              "binary name (default 64; 128 also common)")
    install.add_argument("--targets", default=None,
                         help="CUDA compute capabilities to build for, e.g. 86 "
                              "or \"80 86 90\" (default: the Makefile's list)")
    install.add_argument("--no-env", action="store_true",
                         help="skip the conda env and build with what is on PATH")
    install.add_argument("--no-env-file", action="store_true",
                         help="ignore env/" + _ENV_FILE + " and use the package list")
    install.add_argument("--recreate", action="store_true",
                         help="remove the env first and rebuild it cleanly")
    install.add_argument("--tool", default=None, help="mamba | conda")
    install.add_argument("--dry-run", action="store_true",
                         help="print the commands only")
    install.set_defaults(func=_install)

    status = commands.add_parser(
        "status", help="Show the built binaries, autogrid4, Meeko and the GPU")
    status.add_argument("--env", default=_DEFAULT_ENV)
    status.add_argument("--dir", default=None)
    status.add_argument("--tool", default=None, help="mamba | conda")
    status.set_defaults(func=_status)
