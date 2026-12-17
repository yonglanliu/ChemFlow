"""``chemflow install strain`` — fetch MayaChemTools, the torsion-strain calculator.

Not a conda env: it clones a Perl toolkit. It lives with the other installers so
every ``chemflow install <thing>`` is in one place.

    chemflow install strain [--dir PATH] [--force]
    chemflow install strain where            # which copy ChemFlow will use
"""

from __future__ import annotations

from chemflow.cli.strain import _install, _where


def add_strain_install_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "strain", help="Install MayaChemTools (the torsion-strain calculator)")
    sub = p.add_subparsers(dest="strain_env_command", required=False, metavar="[ACTION]")

    p.add_argument("--dir", help="where to put it (default ~/mayachemtools "
                                 "or $MAYACHEMTOOLS_DIR)")
    p.add_argument("--force", action="store_true", help="re-clone over an existing copy")
    p.set_defaults(func=_install)

    loc = sub.add_parser("where", help="show the installation ChemFlow will use")
    loc.add_argument("--mayachemtools", help="check this directory instead")
    loc.set_defaults(func=_where)
