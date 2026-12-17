from __future__ import annotations

import argparse
import importlib
import os
import sys

from chemflow.cli.gpu_test import add_gpu_test_parser

# ============================================================
# Build CLI parser
# ============================================================

# (module, function) for every subcommand parser. Registered independently so a
# command whose optional dependencies are missing is simply skipped — this lets
# the free-energy commands run in a lean OpenFE/GROMACS env without the ML stack
# (torch/chemprop), and the ML commands run without the FE stack.
_SUBCOMMANDS = [
    # ML / data-science (need the training stack)
    ("chemflow.cli.train", "add_train_parser"),
    ("chemflow.cli.generate", "add_generate_parser"),
    ("chemflow.cli.predict", "add_predict_parser"),
    ("chemflow.cli.search", "add_search_parser"),
    ("chemflow.cli.uncertainty", "add_uncertainty_parser"),
    ("chemflow.cli.active_learn", "add_active_learn_parser"),
    # Physics-based free energy (OpenFE / GROMACS / OpenMM)
    ("chemflow.cli.free_energy", "add_free_energy_parser"),
    ("chemflow.cli.openfe", "add_openfe_parser"),
    ("chemflow.cli.network", "add_network_parser"),
    ("chemflow.cli.openmm", "add_openmm_parser"),
    ("chemflow.cli.tools", "add_tools_parser"),
    ("chemflow.cli.strain", "add_strain_parser"),
    ("chemflow.cli.properties", "add_properties_parser"),
    ("chemflow.cli.com_sel", "add_com_sel_parser"),
    ("chemflow.cli.docking", "add_docking_parser"),
    ("chemflow.cli.convert", "add_convert_parser"),
    ("alchemforge.gromacs.rbfe.workflow", "add_ligand_rbfe_parser"),
    ("alchemforge.gromacs.rbfe.prep_cli", "add_rbfe_prep_parser"),
    ("alchemforge.gromacs.abfe.workflow", "add_abfe_gromacs_parser"),
    ("alchemforge.gromacs.septop.workflow", "add_septop_gromacs_parser"),
    ("alchemforge.gromacs.resFEP.workflow", "add_resfep_parser"),
    ("alchemforge.gromacs.alanine_scan.workflow", "add_alanine_scan_parser"),
    # PROTAC
    ("chemflow.cli.protac", "add_protac_parser"),
    ("chemflow.cli.alchemfold", "add_alchemfold_parser"),
    # Environment setup: `chemflow install {list-available,all,<env>}` (cli/installation/)
    ("chemflow.cli.installation", "add_install_parser"),
]


def build_parser():
    parser = argparse.ArgumentParser(
        prog="chemflow",
        description="ChemFlow command line interface",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    debug = bool(os.environ.get("CHEMFLOW_CLI_DEBUG"))
    for module, func_name in _SUBCOMMANDS:
        try:
            mod = importlib.import_module(module)
            getattr(mod, func_name)(subparsers)
        except Exception as exc:  # optional deps missing in this env -> skip command
            if debug:
                print(f"[chemflow] skipped {module} ({exc})", file=sys.stderr)

    add_gpu_test_parser(subparsers)   # always available (lightweight)
    return parser



def build_gpu_test_parser():
    """Build the lightweight parser used by ``chemflow gpu-test``."""

    parser = argparse.ArgumentParser(
        prog="chemflow",
        description="ChemFlow command line interface",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    add_gpu_test_parser(subparsers)
    return parser


# ============================================================
# Main
# ============================================================

def main(argv: list[str] | None = None):

    # Apply the tools-config links (chemflow_tools.yaml) so external-tool env
    # vars are set automatically; explicit shell values still take precedence.
    try:
        from chemflow.tools_config import apply_env
        apply_env()
    except Exception:
        pass

    arguments = list(sys.argv[1:] if argv is None else argv)
    parser = (
        build_gpu_test_parser()
        if arguments and arguments[0] == "gpu-test"
        else build_parser()
    )

    args = parser.parse_args(arguments)

    if not hasattr(
        args,
        "func",
    ):

        parser.print_help()

        return

    return args.func(
        args
    )


# ============================================================
# Entry point
# ============================================================

if __name__ == "__main__":
    raise SystemExit(main())
