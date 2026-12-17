"""``chemflow install reinvent`` — create the REINVENT4 environment.

REINVENT4 pins torch and other heavy deps, so it must live in its own conda env
(co-installing breaks ChemFlow's ML stack). This builds a py3.11 env and installs
REINVENT4 from its source clone. The resulting ``reinvent`` executable is then
auto-detected by the linker designer (or set via the REINVENT4 executable field).

    chemflow install reinvent status
    chemflow install reinvent --reinvent-src ~/REINVENT4
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


_REPO_URL = "https://github.com/MolecularAI/REINVENT4.git"


def _conda_tool(prefer_mamba: bool = True) -> str | None:
    """Find mamba/conda: PATH first, then well-known install locations.

    A desktop app launched from Finder/Dock does not inherit the shell PATH that
    ``conda init`` set up, so ``shutil.which`` alone fails there. Returns the bare
    name when it is on PATH, otherwise the absolute path of the executable.
    """
    names = ("mamba", "conda") if prefer_mamba else ("conda", "mamba")
    for tool in names:
        if shutil.which(tool):
            return tool
    home = Path.home()
    roots = [Path(p) for p in (os.environ.get("CONDA_PREFIX"), os.environ.get("MAMBA_ROOT_PREFIX"))
             if p]
    exe = os.environ.get("CONDA_EXE")
    if exe:
        roots.append(Path(exe).resolve().parent.parent)
    for base in ("miniforge3", "mambaforge", "miniconda3", "anaconda3", "micromamba",
                 "miniconda", "anaconda"):
        roots.append(home / base)
    roots += [Path("/opt/homebrew/Caskroom/miniforge/base"),
              Path("/opt/homebrew/Caskroom/miniconda/base"),
              Path("/opt/homebrew/anaconda3"), Path("/opt/miniconda3"),
              Path("/opt/anaconda3"), Path("/usr/local/miniconda3"),
              Path("/usr/local/anaconda3")]
    for tool in names:
        for root in roots:
            # An active env lives in <base>/envs/<name>; also try the base two levels up.
            for base in (root, root.parent.parent if root.parent.name == "envs" else root):
                candidate = base / "bin" / tool
                if candidate.is_file() and os.access(candidate, os.X_OK):
                    return str(candidate)
    return None


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "env" / "environment-reinvent.yaml").is_file():
            return parent
    return here.parents[4]


def _is_reinvent_src(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "reinvent").is_dir()


def _default_reinvent_src() -> Path | None:
    """An existing REINVENT4 clone: $CHEMFLOW_REINVENT4_DIR, else REINVENT4/ in any parent."""
    env = os.environ.get("CHEMFLOW_REINVENT4_DIR", "").strip()
    if env and _is_reinvent_src(Path(env).expanduser()):
        return Path(env).expanduser()
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "REINVENT4"
        if _is_reinvent_src(candidate):
            return candidate
    return None


def _clone_target() -> Path:
    """Where to clone REINVENT4 when none exists: ``<ChemFlow root>/REINVENT4``."""
    env = os.environ.get("CHEMFLOW_REINVENT4_DIR", "").strip()
    return Path(env).expanduser() if env else _repo_root() / "REINVENT4"


def clone_commands(repo_dir: Path, url: str = _REPO_URL) -> list[list[str]]:
    """Commands that put the REINVENT4 source in ``repo_dir`` (pure, for testing)."""
    d = str(repo_dir)
    if (repo_dir / ".git").is_dir():
        return [["git", "-C", d, "pull", "--ff-only"]]
    try:
        entries = os.listdir(repo_dir) if repo_dir.is_dir() else []
    except OSError:
        entries = []
    if entries:
        # Non-empty dir (e.g. SMB .smbdelete placeholders): `git clone` refuses it,
        # so initialise in place and fetch instead.
        return [["git", "-C", d, "init", "-q"],
                ["git", "-C", d, "remote", "add", "origin", url],
                ["git", "-C", d, "fetch", "--depth", "1", "origin", "HEAD"],
                ["git", "-C", d, "checkout", "-q", "-B", "main", "FETCH_HEAD"]]
    return [["git", "clone", "--depth", "1", url, d]]


def install_commands(env: str, reinvent_src: str, *, tool: str,
                     channel: str = "conda-forge", python_version: str = "3.11",
                     no_build_isolation: bool = True) -> list[list[str]]:
    """Commands to build the REINVENT4 env (pure, for testing).

    1. create a py3.11 env; 2. pip install REINVENT4 from source (``--no-build-
    isolation`` works around the macOS distutils issue); 3. add scipy (upstream
    omits it).
    """
    create = [tool, "create", "-y", "-n", env, "-c", channel, f"python={python_version}"]
    install = [tool, "run", "-n", env, "pip", "install", "-e", reinvent_src]
    if no_build_isolation:
        install.append("--no-build-isolation")
    scipy = [tool, "run", "-n", env, "pip", "install", "scipy"]
    return [create, install, scipy]


def _install(args) -> int:
    tool = args.tool or _conda_tool()
    if not tool:
        print("error: neither mamba nor conda found on PATH. On HPC, load conda first "
              "(e.g. `module load miniconda` or `source <conda-prefix>/etc/profile.d/conda.sh`), "
              "then retry. Otherwise install Miniforge.", file=sys.stderr)
        return 1
    commands: list[list[str]] = []
    if args.reinvent_src:
        src = Path(args.reinvent_src).expanduser().resolve()
        if not _is_reinvent_src(src):
            print(f"error: {src} is not a REINVENT4 source tree (no pyproject.toml / reinvent/).",
                  file=sys.stderr)
            return 1
    else:
        src = _default_reinvent_src()
        if src is None:
            # No bundled clone (the live repo does not ship REINVENT4/): fetch it.
            if not shutil.which("git"):
                print("error: REINVENT4 source not found and git is not installed; "
                      "pass --reinvent-src /path/to/REINVENT4", file=sys.stderr)
                return 1
            src = _clone_target()
            commands += clone_commands(src)
    commands += install_commands(args.env, str(src), tool=tool, channel=args.channel,
                                 python_version=args.python_version,
                                 no_build_isolation=not args.build_isolation)
    if not args.build_isolation:
        # --no-build-isolation needs setuptools/wheel already in the env; a fresh
        # conda-forge python env does not always ship them. Goes right after `create`.
        idx = next(i for i, c in enumerate(commands) if len(c) > 1 and c[1] == "create")
        commands.insert(idx + 1, [tool, "run", "-n", args.env, "pip", "install",
                                  "-U", "setuptools", "wheel"])
    run_env = dict(os.environ)
    # macOS/miniforge pip build of REINVENT4 needs the stdlib distutils shim.
    run_env.setdefault("SETUPTOOLS_USE_DISTUTILS", "stdlib")
    for command in commands:
        print("$ " + " ".join(command))
        if args.dry_run:
            continue
        rc = subprocess.run(command, check=False, env=run_env).returncode
        if rc != 0:
            print(f"error: command failed (exit {rc}): {' '.join(command)}", file=sys.stderr)
            return rc
    if not args.dry_run:
        exe = Path.home()  # informational
        print(f"\nREINVENT4 environment '{args.env}' is ready. Its 'reinvent' executable is "
              f"auto-detected by the linker designer (envs/{args.env}/bin/reinvent).")
    return 0


def _status(args) -> int:
    from chemflow.generative.reinvent.locate import find_reinvent_command

    cmd = find_reinvent_command()
    print(f"REINVENT4 executable: {cmd}")
    if cmd == "reinvent":
        print("  (not found on PATH or in a reinvent env — run 'chemflow install reinvent')")
    return 0


def add_reinvent_install_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "reinvent", help="Create the REINVENT4 conda environment from source")
    commands = parser.add_subparsers(dest="reinvent_env_command", required=False, metavar="[ACTION]")

    install = parser   # `chemflow install reinvent` IS the install action
    install.add_argument("--env", default="reinvent", help="conda env name (default reinvent)")
    install.add_argument("--reinvent-src", default=None,
                         help="path to the REINVENT4 source clone (default: bundled REINVENT4/)")
    install.add_argument("--channel", default="conda-forge")
    install.add_argument("--python-version", default="3.11")
    install.add_argument("--build-isolation", action="store_true",
                         help="use pip build isolation (default off, for the macOS distutils fix)")
    install.add_argument("--tool", default=None, help="mamba | conda (default: mamba if present)")
    install.add_argument("--dry-run", action="store_true", help="print the commands only")
    install.set_defaults(func=_install)

    status = commands.add_parser("status", help="Show the detected REINVENT4 executable")
    status.set_defaults(func=_status)
