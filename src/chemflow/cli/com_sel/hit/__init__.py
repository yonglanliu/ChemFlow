"""``chemflow com_sel hit`` — choose what to buy after a virtual screen.

    chemflow com_sel generate --mode hit -o hit.yaml
    chemflow com_sel hit --config hit.yaml
    chemflow com_sel hit --poses gated.sdf -n 200 --figures

The YAML is the workflow: input, gates, the four-tier budget, diversity, the
figures switch and the outputs. Flags are there for a quick run or a one-off
override; anything you pass on the command line wins over the file.

Discovery settings: a wide property window, an efficiency tier that tolerates
small compounds above a heavy-atom floor, and a series tier that buys one
member of each populated scaffold family so a hit arrives with analogues you
can order immediately.

The budget is spent across four complete orderings of the same gated
compounds — potency, consensus, efficiency, series — because on real data two
defensible orderings disagree almost completely: the top 70 by CNN_VS and the
top 70 by ligand efficiency once shared no compounds at all. Sorting once and
cutting bets the whole plate on one score being right.

Figures live in the config under ``figures:`` — set ``enabled: true`` there,
or pass ``--figures`` for one run. They are the property panels (pool against
picks) and the chemical-space map with cluster coverage.
"""

from __future__ import annotations

import argparse

from chemflow.cli.com_sel import common


def _hit(args: argparse.Namespace) -> int:
    return common.execute(args, mode="hit")


def add_hit_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "hit",
        help="Hit selection: gates, four tiers and diversity over a screened pool",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    common.add_figure_arguments(parser)
    parser.set_defaults(func=_hit)
