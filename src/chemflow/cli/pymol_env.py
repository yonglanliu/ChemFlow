"""``chemflow pymol-env`` — set up the PyMOL viewer ChemFlow Studio drives.

PyMOL comes in two editions and ChemFlow supports both:

* **open-source** — installed here from conda-forge into its own ``pymol`` env::

      chemflow pymol-env install                      # same as --edition open-source
      chemflow pymol-env install --recreate

* **licensed** (Incentive PyMOL from Schrodinger) — already on the machine at many sites.
  Nothing is installed; ChemFlow just records where it is, so your licence, plugins and
  settings are left exactly as they are::

      chemflow pymol-env install --edition licensed --pymol /path/to/pymol
      chemflow pymol-env install --edition licensed          # auto-detect on PATH

Either way the desktop then drives a **persistent session** over PyMOL's XML-RPC server
(``pymol -R``, port 9123), so poses load into the window you already have open instead of
spawning a new one per click::

      chemflow pymol-env status            # which PyMOL, is a session live?
      chemflow pymol-env launch            # start the session now
      chemflow pymol-env show pose.sdf -r receptor.pdb   # push a pose into it
      chemflow pymol-env stop

The choice is recorded in ``~/.config/chemflow/pymol.yaml`` (``binary``, ``edition``,
``port``); ``$CHEMFLOW_PYMOL`` overrides it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from chemflow.viz import pymol_link

_DEFAULT_ENV = "pymol"


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "env" / "environment-pymol.yaml").is_file():
            return parent
    return here.parents[3]


def _conda_tool(prefer_mamba: bool = True) -> str | None:
    for tool in (("mamba", "conda") if prefer_mamba else ("conda", "mamba")):
        if shutil.which(tool):
            return tool
    return None


def _env_exists(tool: str, env: str) -> bool:
    return subprocess.run([tool, "run", "-n", env, "python", "-c", ""],
                          capture_output=True).returncode == 0


def _env_prefix(tool: str, env: str) -> str | None:
    proc = subprocess.run([tool, "run", "-n", env, "python", "-c",
                           "import sys;print(sys.prefix)"], capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return lines[-1].strip() if proc.returncode == 0 and lines else None


def _pymol_version(binary: str) -> str:
    """PyMOL prints its version and exits with ``-cq`` plus a one-line script."""
    try:
        proc = subprocess.run([binary, "-cq", "-d", "print('PyMOL', cmd.get_version()[0])"],
                              capture_output=True, text=True, timeout=120)
    except Exception as exc:
        return f"FAILED to run: {type(exc).__name__}: {exc}"
    for line in (proc.stdout or "").splitlines():
        if "PyMOL" in line:
            return line.strip()
    lines = [ln.strip() for ln in (proc.stdout or proc.stderr or "").splitlines() if ln.strip()]
    return lines[-1] if lines else ""


# --------------------------------------------------------------------------- install


def _install_licensed(args) -> int:
    """Register an existing (Incentive/Schrodinger) PyMOL — install nothing."""
    # resolve_executable accepts an app bundle or an install folder, not just the binary,
    # because that is what a file picker (or a user) usually hands over.
    binary = pymol_link.resolve_executable(args.pymol) if args.pymol else pymol_link.find_pymol()
    if not binary:
        given = f" (from {args.pymol!r})" if args.pymol else ""
        print(f"error: could not find a licensed PyMOL{given}. Pass its path explicitly:\n"
              "    chemflow pymol-env install --edition licensed --pymol /path/to/pymol\n"
              "On macOS you can give the bundle itself "
              "(/Applications/PyMOL.app) — the executable inside is found for you.",
              file=sys.stderr)
        return 1
    binary = str(Path(binary).expanduser().resolve())
    if args.dry_run:
        print(f"$ record licensed PyMOL: {binary}")
        return 0
    version = _pymol_version(binary)
    where = pymol_link.write_location(binary, "licensed", args.port)
    print(f"Registered licensed PyMOL\n  binary:  {binary}\n  version: {version or '(unknown)'}\n"
          f"  recorded in {where}")
    if "FAILED" in version:
        print("\nwarning: that binary did not run. Check the path and your licence "
              "(Incentive PyMOL needs a valid licence file).", file=sys.stderr)
    print("\nNothing was installed — your existing PyMOL, licence and plugins are untouched.\n"
          "Next: `chemflow pymol-env launch`, then use 'Open in PyMOL' on the docking page.")
    return 0


def _install_open_source(args) -> int:
    tool = args.tool or _conda_tool()
    if not tool:
        print("error: neither mamba nor conda found on PATH. On HPC, load conda first; "
              "otherwise install Miniforge. (If you already have a licensed PyMOL, use "
              "--edition licensed instead — that installs nothing.)", file=sys.stderr)
        return 1
    source = _repo_root() / "env" / "environment-pymol.yaml"
    if not source.is_file():
        print(f"error: {source} not found", file=sys.stderr)
        return 1

    exists = _env_exists(tool, args.env)
    commands: list[list[str]] = []
    if args.recreate and exists:
        commands.append([tool, "env", "remove", "-y", "-n", args.env])
        exists = False
    elif exists:
        print(f"Environment '{args.env}' already exists — updating it "
              f"(use --recreate for a clean rebuild).")
    commands.append([tool, "env", "update", "-n", args.env, "-f", str(source)] if exists
                    else [tool, "env", "create", "-y", "-n", args.env, "-f", str(source)])

    for command in commands:
        print("$ " + " ".join(command))
        if args.dry_run:
            continue
        rc = subprocess.run(command, check=False).returncode
        if rc != 0:
            print(f"error: command failed (exit {rc}): {' '.join(command)}", file=sys.stderr)
            return rc
    if args.dry_run:
        return 0

    prefix = _env_prefix(tool, args.env)
    binary = str(Path(prefix) / "bin" / "pymol") if prefix else None
    if not binary or not Path(binary).is_file():
        print("error: the env was created but no `pymol` executable was found in it.",
              file=sys.stderr)
        return 1
    version = _pymol_version(binary)
    where = pymol_link.write_location(binary, "open-source", args.port)
    print(f"\nOpen-source PyMOL ready\n  env:     {args.env}\n  binary:  {binary}\n"
          f"  version: {version or '(unknown)'}\n  recorded in {where}")
    print("\nNext: `chemflow pymol-env launch` (or just click 'Open in PyMOL' on the "
          "docking page — it starts the session for you).")
    return 0


def _install(args) -> int:
    return (_install_licensed(args) if args.edition == "licensed"
            else _install_open_source(args))


# --------------------------------------------------------------------------- the rest


def _status(args) -> int:
    recorded = pymol_link.recorded()
    binary = pymol_link.find_pymol(args.pymol)
    port = args.port or pymol_link.configured_port()
    print("PyMOL")
    print(f"  edition   {recorded.get('edition', '(not registered)')}")
    if not binary:
        print("  binary    NOT found — run `chemflow pymol-env install`")
        return 1
    print(f"  binary    {binary}")
    print(f"  version   {_pymol_version(binary) or '(unknown)'}")
    live = pymol_link.is_running(port)
    print(f"  session   {'live on port ' + str(port) if live else 'not running'}")
    if not live:
        print("            (the desktop starts one on demand; `pymol-env launch` does it now)")
    return 0


def _launch(args) -> int:
    port = args.port or pymol_link.configured_port()
    if pymol_link.is_running(port):
        print(f"A PyMOL session is already live on port {port} — reusing it.")
        return 0
    try:
        pymol_link.launch(args.pymol, port)
    except pymol_link.PymolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"PyMOL session started on port {port}.")
    return 0


def _stop(args) -> int:
    port = args.port or pymol_link.configured_port()
    if pymol_link.stop(port):
        print(f"Asked the PyMOL session on port {port} to quit.")
        return 0
    print(f"No PyMOL session running on port {port}.")
    return 0


def _show(args) -> int:
    try:
        notes = pymol_link.show_pose(args.pose, receptor=args.receptor,
                                     trajectory=args.trajectory, port=args.port,
                                     binary=args.pymol, reset=args.reset, label=args.label)
    except pymol_link.PymolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for note in notes:
        print(f"  {note}")
    return 0


def add_pymol_env_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "pymol-env",
        help="Set up and drive PyMOL (open-source from conda, or your licensed install)")
    commands = parser.add_subparsers(dest="pymol_env_command", required=True)

    install = commands.add_parser(
        "install", help="Install open-source PyMOL, or register a licensed one")
    install.add_argument("--edition", choices=["open-source", "licensed"],
                         default="open-source",
                         help="open-source: install pymol-open-source from conda-forge "
                              "(default). licensed: register an existing Incentive PyMOL "
                              "without installing anything.")
    install.add_argument("--pymol", default=None,
                         help="path to an existing PyMOL executable, app bundle "
                              "(/Applications/PyMOL.app) or install folder — for "
                              "--edition licensed; auto-detected when omitted")
    install.add_argument("--env", default=_DEFAULT_ENV,
                         help=f"conda env name for the open-source build (default {_DEFAULT_ENV})")
    install.add_argument("--port", type=int, default=pymol_link.DEFAULT_PORT,
                         help=f"XML-RPC port for the session (default {pymol_link.DEFAULT_PORT})")
    install.add_argument("--recreate", action="store_true",
                         help="remove the env first and rebuild (open-source only)")
    install.add_argument("--tool", default=None, help="mamba | conda (default: mamba if present)")
    install.add_argument("--dry-run", action="store_true", help="print the steps only")
    install.set_defaults(func=_install)

    status = commands.add_parser("status", help="Which PyMOL is used, and is a session live?")
    status.add_argument("--pymol", default=None)
    status.add_argument("--port", type=int, default=None)
    status.set_defaults(func=_status)

    launch = commands.add_parser("launch", help="Start the interactive session (pymol -R)")
    launch.add_argument("--pymol", default=None)
    launch.add_argument("--port", type=int, default=None)
    launch.set_defaults(func=_launch)

    stop = commands.add_parser("stop", help="Quit the running session")
    stop.add_argument("--port", type=int, default=None)
    stop.set_defaults(func=_stop)

    show = commands.add_parser(
        "show", help="Load a pose into the running session (starting it if needed)")
    show.add_argument("pose", help="Docked pose or complex (.sdf/.pdb/.cif)")
    show.add_argument("-r", "--receptor", default=None,
                      help="Receptor PDB, for ligand-only poses")
    show.add_argument("-t", "--trajectory", default=None,
                      help="Optional multi-frame PDB (loaded as movie states)")
    show.add_argument("--label", default="", help="Suffix for the PyMOL object name")
    show.add_argument("--reset", action="store_true",
                      help="Clear the session first (default: keep previous poses so they "
                           "can be compared)")
    show.add_argument("--pymol", default=None)
    show.add_argument("--port", type=int, default=None)
    show.set_defaults(func=_show)
