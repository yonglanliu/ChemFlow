"""``chemflow com_sel lead`` — pick leads to progress from a hit list.

    chemflow com_sel generate --mode lead -o lead.yaml
    chemflow com_sel lead --config lead.yaml
    chemflow com_sel lead --poses confirmed_hits.sdf -n 50

Driven by the same YAML as hit selection — same sections, same keys, same
``figures:`` switch — because it is the same engine. Only the numbers differ,
and they differ because the decision has changed:

* a tighter window (MW 450, cLogP 4, TPSA 100, HBD 3, QED 0.5) — at this stage
  the properties have to be carried, not merely tolerated;
* nothing fragment-sized: the efficiency tier floor rises to 22 heavy atoms;
* more of the budget on consensus and less on raw potency, since a lead has to
  look good to more than one method;
* a stricter diversity rule (Tanimoto 0.55, two per scaffold) and a lower bar
  for what counts as a series, so related compounds are grouped rather than
  bought twice.

Every one of those is a line in the config. ``chemflow com_sel generate
--mode lead`` writes them out with comments, ready to edit.
"""

from __future__ import annotations

import argparse

from chemflow.cli.com_sel import common


def _lead(args: argparse.Namespace) -> int:
    return common.execute(args, mode="lead")


def add_lead_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "lead",
        help="Lead selection: the same engine and YAML with lead-like numbers",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    common.add_common_arguments(parser)
    common.add_figure_arguments(parser)
    parser.set_defaults(func=_lead)
