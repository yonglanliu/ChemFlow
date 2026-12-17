"""``chemflow install`` — every environment/tool installer, in one place.

    chemflow install list-available          # what can be installed, what already exists
    chemflow install all                     # install every conda environment below
    chemflow install <name> [options]        # install one
    chemflow install <name> status           # per-installer extras (status, warmup, gpu-test, ...)

Names: alchemforge (aliases: fe, gmx), boltz, chai, diffdock, gnina, vina, autodock-gpu (alias adgpu), rosetta, pymol,
reinvent, strain (MayaChemTools, not a conda env) and the deprecated alchemfold.

Layout of this package: one ``<name>_env.py`` per installer, each exposing
``add_<name>_install_parser(subparsers)``; ``list_available.py`` (the catalogue)
and ``install_all.py`` (``install all``); the registry is :data:`INSTALLERS` below.
Adding an installer = drop a module here and add one line to that table.
"""

from __future__ import annotations

import importlib
import os
import sys

# (command name, module, parser-builder, aliases). Ordered the way someone setting a
# machine up would work through them — ``install all`` follows this order.
INSTALLERS: tuple[tuple[str, str, str, tuple[str, ...]], ...] = (
    ("alchemforge", "chemflow.cli.installation.fe_env", "add_alchemforge_install_parser", ("fe", "gmx")),
    ("boltz", "chemflow.cli.installation.boltz_env", "add_boltz_install_parser", ()),
    ("chai", "chemflow.cli.installation.chai_env", "add_chai_install_parser", ()),
    ("diffdock", "chemflow.cli.installation.diffdock_env", "add_diffdock_install_parser", ()),
    ("gnina", "chemflow.cli.installation.gnina_env", "add_gnina_install_parser", ()),
    ("vina", "chemflow.cli.installation.vina_env", "add_vina_install_parser", ()),
    ("autodock-gpu", "chemflow.cli.installation.autodock_gpu_env",
     "add_autodock_gpu_install_parser", ("adgpu",)),
    ("rosetta", "chemflow.cli.installation.rosetta_env", "add_rosetta_install_parser", ()),
    ("pymol", "chemflow.cli.installation.pymol_env", "add_pymol_install_parser", ()),
    ("reinvent", "chemflow.cli.installation.reinvent_env", "add_reinvent_install_parser", ()),
    ("strain", "chemflow.cli.installation.strain_env", "add_strain_install_parser", ()),
    ("alchemfold", "chemflow.cli.installation.alchemfold_env", "add_alchemfold_install_parser", ()),
)

# What ``chemflow install all`` builds: the conda environments, not the deprecated shared
# env and not the MayaChemTools clone.
ALL_ENVS: tuple[str, ...] = ("alchemforge", "boltz", "chai", "diffdock",
                             "gnina", "vina", "autodock-gpu", "rosetta",
                             "pymol", "reinvent")


def register_installers(install_subparsers) -> None:
    """Add every ``chemflow install <name>`` parser. A module whose optional
    dependencies are missing is skipped (``CHEMFLOW_CLI_DEBUG=1`` says why)."""
    debug = bool(os.environ.get("CHEMFLOW_CLI_DEBUG"))
    for name, module, func_name, aliases in INSTALLERS:
        try:
            func = getattr(importlib.import_module(module), func_name)
            if aliases:
                func(install_subparsers, aliases=aliases)
            else:
                func(install_subparsers)
        except Exception as exc:
            if debug:
                print(f"[chemflow] skipped installer {name} ({exc})", file=sys.stderr)


def add_install_parser(subparsers) -> None:
    """Register ``chemflow install`` with all its sub-commands."""
    parser = subparsers.add_parser(
        "install",
        help="Install ChemFlow's conda environments and external tools "
             "(try: chemflow install list-available)",
        description=__doc__,
        formatter_class=__import__("argparse").RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="install_target", metavar="TARGET")
    parser.set_defaults(func=lambda args: (parser.print_help(), 0)[1])

    from chemflow.cli.installation.list_available import add_list_available_parser
    from chemflow.cli.installation.install_all import add_install_all_parser

    add_list_available_parser(sub)
    add_install_all_parser(sub)
    register_installers(sub)
