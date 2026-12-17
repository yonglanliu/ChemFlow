"""``chemflow install vina`` — AutoDock Vina in its own conda env.

    chemflow install vina                 # build the env from env/environment-vina.yaml
    chemflow install vina --recreate      # clean rebuild
    chemflow install vina --dry-run       # print the commands only
    chemflow install vina status          # vina on PATH? Meeko? what version?

One env per docking engine, as for boltz / chai / diffdock / gnina. Vina is the
cheap one: no GPU, no weights, a few hundred megabytes. What it needs beyond
the binary is a way to make PDBQT files, which is Meeko (the maintained
replacement for the old AutoDockTools prepare_ligand4.py scripts), with Open
Babel as the fallback converter.

The env file is the source of truth; when it cannot be found this module falls
back to an explicit package list so a copy of ChemFlow without ``env/`` can
still install.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_DEFAULT_ENV = "vina"
_ENV_FILE = "environment-vina.yaml"

#: Used when env/environment-vina.yaml is not next to the installed package.
_FALLBACK_PACKAGES = ("python=3.11", "pip", "setuptools>=80", "wheel",
                      "vina", "meeko>=0.5", "rdkit>=2023.09", "openbabel>=3.1",
                      "biopython", "numpy", "pandas", "pyyaml", "tqdm", "scipy")
_CHANNELS = ("conda-forge", "bioconda")


def _conda_tool(prefer_mamba: bool = True) -> str | None:
    for tool in (("mamba", "conda") if prefer_mamba else ("conda", "mamba")):
        if shutil.which(tool):
            return tool
    return None


def env_file() -> Path | None:
    """``env/environment-vina.yaml`` in the repo this package lives in."""
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "env" / _ENV_FILE
        if candidate.is_file():
            return candidate
    return None


def install_commands(env: str, *, tool: str, yaml_path: Path | None = None,
                     channels: tuple[str, ...] = _CHANNELS,
                     packages: tuple[str, ...] = _FALLBACK_PACKAGES,
                     exists: bool = False) -> list[list[str]]:
    """The commands that build the env. Pure, so the tests can read them.

    With the env file: ``conda env create`` (or ``update`` when it is already
    there). Without it: a plain ``create``/``install`` from the package list.
    """
    if yaml_path is not None:
        if exists:
            return [[tool, "env", "update", "-n", env, "-f", str(yaml_path), "--prune"]]
        return [[tool, "env", "create", "-n", env, "-f", str(yaml_path)]]
    channel_args: list[str] = []
    for channel in channels:
        channel_args += ["-c", channel]
    action = "install" if exists else "create"
    return [[tool, action, "-y", "-n", env, *channel_args, *packages]]


def _env_exists(tool: str, env: str) -> bool:
    """False when the tool is missing too — a dry run must not need conda."""
    try:
        return subprocess.run([tool, "run", "-n", env, "python", "-c", ""],
                              capture_output=True).returncode == 0
    except (FileNotFoundError, OSError):
        return False


def _env_bin(tool: str, env: str, exe: str) -> str | None:
    probe = subprocess.run(
        [tool, "run", "-n", env, "python", "-c",
         "import shutil,sys; print(shutil.which(sys.argv[1]) or '')", exe],
        capture_output=True, text=True)
    return probe.stdout.strip() or None


_PROBE_SOURCE = r'''
import importlib, json, shutil, subprocess
report = {"exe": shutil.which("vina") or ""}
if report["exe"]:
    try:
        out = subprocess.run([report["exe"], "--version"], capture_output=True,
                             text=True, timeout=30)
        report["version"] = (out.stdout or out.stderr).strip().splitlines()[0][:120]
    except BaseException as exc:
        report["version"] = f"{type(exc).__name__}: {exc}"[:120]
for name in ("vina", "meeko", "rdkit"):
    try:
        module = importlib.import_module(name)
        report[name] = {"ok": True,
                        "version": str(getattr(module, "__version__", "") or "")}
    except BaseException as exc:
        report[name] = {"ok": False, "err": f"{type(exc).__name__}: {exc}"[:200]}
report["obabel"] = shutil.which("obabel") or ""
print("CHEMFLOW_VINA_PROBE " + json.dumps(report))
'''


def _probe(tool: str, env: str) -> dict:
    import json

    try:
        result = subprocess.run([tool, "run", "-n", env, "python", "-c", _PROBE_SOURCE],
                                capture_output=True, text=True)
    except (FileNotFoundError, OSError) as exc:
        print(f"could not run {tool}: {exc}", file=sys.stderr)
        return {}
    for line in (result.stdout or "").splitlines():
        if line.startswith("CHEMFLOW_VINA_PROBE "):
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
    executable = report.get("exe") or ""
    if executable:
        print(f"  {'vina':10s}-> {executable}")
        if report.get("version"):
            print(f"  {'':10s}   {report['version']}")
    else:
        print(f"  {'vina':10s}-> NOT on PATH in this env")
    for name in ("vina", "meeko", "rdkit"):
        info = report.get(name) or {}
        if info.get("ok"):
            extra = f"  {info['version']}" if info.get("version") else ""
            print(f"  {name + ' (py)':10s}-> importable ✓{extra}")
        else:
            print(f"  {name + ' (py)':10s}-> not importable")
            if info.get("err"):
                print(f"  {'':10s}   {info['err']}")
    print(f"  {'obabel':10s}-> {report.get('obabel') or 'not on PATH'}")
    usable = bool(executable) or bool((report.get("vina") or {}).get("ok"))
    print(f"\n  Vina usable: {'yes' if usable else 'no'} (env '{env}')")
    if usable and not (report.get("meeko") or {}).get("ok"):
        print("  note: Meeko is missing — ChemFlow needs it (or Open Babel) to "
              "write the PDBQT files Vina reads.")


def _install(args) -> int:
    tool = args.tool or _conda_tool()
    if not tool:
        print("error: neither mamba nor conda found on PATH. On HPC, load conda "
              "first, then retry; otherwise install Miniforge.", file=sys.stderr)
        return 1

    yaml_path = None if args.no_env_file else (
        Path(args.env_file).expanduser() if args.env_file else env_file())
    if args.env_file and yaml_path and not yaml_path.is_file():
        print(f"error: no such env file: {yaml_path}", file=sys.stderr)
        return 1
    if yaml_path is None:
        print("note: env/environment-vina.yaml not found — installing from the "
              "built-in package list instead.")

    preamble: list[list[str]] = []
    exists = _env_exists(tool, args.env)
    if args.recreate and exists:
        preamble.append([tool, "env", "remove", "-y", "-n", args.env])
        exists = False
    elif exists:
        print(f"Environment '{args.env}' already exists — updating it "
              "(use --recreate for a clean rebuild).")

    commands = preamble + install_commands(
        args.env, tool=tool, yaml_path=yaml_path, exists=exists)
    for command in commands:
        print("$ " + " ".join(command))
        if args.dry_run:
            continue
        rc = subprocess.run(command, check=False).returncode
        if rc != 0:
            print(f"error: command failed (exit {rc}): {' '.join(command)}",
                  file=sys.stderr)
            if "vina" in " ".join(command):
                print("hint: if the conda-forge `vina` build is unavailable for "
                      "this platform, try bioconda's binary instead:\n"
                      f"      {tool} install -y -n {args.env} -c bioconda autodock-vina",
                      file=sys.stderr)
            return rc
    if args.dry_run:
        return 0

    print()
    report = _probe(tool, args.env)
    _print_report(report, args.env)
    path = report.get("exe") or _env_bin(tool, args.env, "vina")
    if path:
        print("\nWrite a config for it with:")
        print("    chemflow docking generate --engine vina -o vina.yaml")
        print(f"\nThe binary this env provides:\n    {path}")
    print("\nVina is CPU-only: raise `search.cpu` for threads per ligand and run "
          "many ligands in parallel for throughput.")
    return 0


def _status(args) -> int:
    tool = args.tool or _conda_tool()
    print(f"AutoDock Vina environment: {args.env}")
    path = env_file()
    print(f"  env file: {path if path else '(not found — package-list install)'}")
    if not tool:
        print("  (no conda/mamba on PATH to inspect it)")
        return 0
    if not _env_exists(tool, args.env):
        print(f"  env '{args.env}' does not exist yet — run: chemflow install vina")
        return 0
    _print_report(_probe(tool, args.env), args.env)
    return 0


def add_vina_install_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "vina", help="Create the AutoDock Vina conda env (CPU docking + Meeko prep)")
    commands = parser.add_subparsers(dest="vina_env_command", required=False,
                                     metavar="[ACTION]")

    install = parser       # `chemflow install vina` IS the install action
    install.add_argument("--env", default=_DEFAULT_ENV,
                         help=f"conda env name (default {_DEFAULT_ENV})")
    install.add_argument("--env-file", default=None,
                         help="use this environment YAML instead of env/"
                              + _ENV_FILE)
    install.add_argument("--no-env-file", action="store_true",
                         help="ignore the YAML and install the built-in package list")
    install.add_argument("--recreate", action="store_true",
                         help="remove the env first and rebuild it cleanly")
    install.add_argument("--tool", default=None,
                         help="mamba | conda (default: mamba if present)")
    install.add_argument("--dry-run", action="store_true",
                         help="print the commands only")
    install.set_defaults(func=_install)

    status = commands.add_parser(
        "status", help="Show the vina binary, its version, Meeko and Open Babel")
    status.add_argument("--env", default=_DEFAULT_ENV,
                        help=f"conda env name (default {_DEFAULT_ENV})")
    status.add_argument("--tool", default=None, help="mamba | conda")
    status.set_defaults(func=_status)
