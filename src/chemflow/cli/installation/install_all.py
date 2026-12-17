"""``chemflow install all`` — build every ChemFlow conda environment in one go.

    chemflow install all                       # all of them, default options
    chemflow install all --dry-run             # print every command, change nothing
    chemflow install all --cuda 12.6           # GPU builds where the installer takes --cuda
    chemflow install all --skip gnina,rosetta  # leave some out
    chemflow install all --only boltz,chai     # or pick a few

Each environment is installed by its own installer, exactly as
``chemflow install <name>`` would. A failure does not stop the rest (use
``--stop-on-error`` for that); a summary table closes the run and the exit code is
non-zero if anything failed. Environments that already exist are left to the
individual installers (pass ``--recreate`` to rebuild them).
"""

from __future__ import annotations

import argparse
import time

from chemflow.cli.installation import ALL_ENVS


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


def _build_tree():
    """A throwaway parser tree holding the real per-env installer parsers."""
    from chemflow.cli.installation import register_installers

    top = argparse.ArgumentParser(prog="chemflow install")
    sub = top.add_subparsers(dest="target")
    register_installers(sub)
    return top, sub


def _argv_for(name: str, parser: argparse.ArgumentParser, args) -> tuple[list[str], list[str]]:
    """Forward the shared flags this installer understands. Returns (argv, notes)."""
    argv, notes = [name], []
    options = parser._option_string_actions

    def forward(flag: str, value=None, *, choices_check: bool = False) -> None:
        action = options.get(flag)
        if action is None:
            notes.append(f"{flag} ignored (not supported by {name})")
            return
        if value is not None and choices_check and action.choices and value not in action.choices:
            notes.append(f"{flag} {value} ignored ({name} accepts {', '.join(map(str, action.choices))})")
            return
        argv.extend([flag] if value is None else [flag, value])

    if args.cuda:
        forward("--cuda", args.cuda, choices_check=True)
    if args.recreate:
        forward("--recreate")
    if args.tool:
        forward("--tool", args.tool)
    if args.dry_run:
        forward("--dry-run")
    return argv, notes


def _run(args) -> int:
    selected = _csv(args.only) if args.only else list(ALL_ENVS)
    skip = set(_csv(args.skip)) if args.skip else set()
    unknown = [n for n in selected + sorted(skip) if n not in ALL_ENVS]
    if unknown:
        print(f"error: not an installable environment: {', '.join(unknown)}. "
              f"Choose from: {', '.join(ALL_ENVS)}")
        return 2
    selected = [n for n in selected if n not in skip]

    top, tree = _build_tree()
    parsers = tree.choices
    results: list[tuple[str, str, float]] = []

    for index, name in enumerate(selected, 1):
        print(f"\n{'=' * 70}\n[{index}/{len(selected)}] chemflow install {name}\n{'=' * 70}",
              flush=True)
        started = time.time()
        parser = parsers.get(name)
        if parser is None:
            results.append((name, "unavailable (installer failed to load)", 0.0))
            print(f"installer for {name} could not be loaded in this environment")
            if args.stop_on_error:
                break
            continue
        argv, notes = _argv_for(name, parser, args)
        for note in notes:
            print(f"  note: {note}")
        status = "ok"
        try:
            ns = top.parse_args(argv)
            rc = ns.func(ns)
            if rc not in (None, 0):
                status = f"FAILED (exit {rc})"
        except SystemExit as exc:
            if exc.code not in (None, 0):
                status = f"FAILED (exit {exc.code})"
        except Exception as exc:   # one broken installer must not sink the rest
            status = f"FAILED ({type(exc).__name__}: {exc})"
        results.append((name, status, time.time() - started))
        if status != "ok" and args.stop_on_error:
            break

    print(f"\n{'=' * 70}\nchemflow install all — summary\n{'=' * 70}")
    width = max((len(n) for n, _, _ in results), default=4)
    for name, status, seconds in results:
        print(f"  {name:<{width}}  {status:<40}  {seconds / 60:6.1f} min")
    failed = [n for n, s, _ in results if s != "ok"]
    if failed:
        print(f"\n{len(failed)} failed: {', '.join(failed)}. "
              f"Re-run one with `chemflow install <name>`.")
    return 1 if failed else 0


def add_install_all_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "all", help="Install every ChemFlow conda environment",
        formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    p.add_argument("--only", metavar="A,B", help="comma-separated subset to install")
    p.add_argument("--skip", metavar="A,B", help="comma-separated environments to leave out")
    p.add_argument("--cuda", default=None,
                   help="CUDA version, forwarded to installers that take --cuda "
                        "(e.g. 12.6; skipped where the value isn't one that installer accepts)")
    p.add_argument("--recreate", action="store_true",
                   help="rebuild environments that already exist")
    p.add_argument("--tool", default=None, help="mamba | conda")
    p.add_argument("--dry-run", action="store_true", help="print the commands only")
    p.add_argument("--stop-on-error", action="store_true",
                   help="stop at the first failing environment (default: keep going)")
    p.set_defaults(func=_run)
