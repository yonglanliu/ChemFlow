"""``chemflow com_sel`` — compound prioritisation, hit and lead selection.

    chemflow com_sel generate --mode hit  -o hit.yaml    # a config to edit
    chemflow com_sel generate --mode lead -o lead.yaml
    chemflow com_sel hit  --config hit.yaml
    chemflow com_sel lead --config lead.yaml

Both selections are YAML-driven and run the same engine — read the pool, keep
the best pose of each compound, apply gates for the irreparable, then spend
the budget across four complete orderings of the survivors with diversity
enforced while filling. They differ only in the numbers, which live in the
config so you can read and change them without touching code. Command-line
flags exist for quick runs and override the file.

Layout, for when you come back to this in six months:

    cli/com_sel/__init__.py   this file — the parser and `generate`
    cli/com_sel/common.py     the flags both selections share
    cli/com_sel/hit/          hit selection
    cli/com_sel/lead.py       lead selection
    selection/prioritize/     the engine: config, pool, tiers, figures, report
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chemflow.cli.com_sel.hit import add_hit_parser
from chemflow.cli.com_sel.lead import add_lead_parser
from chemflow.selection.prioritize import config as config_mod


def _generate(args: argparse.Namespace) -> int:
    try:
        cfg = config_mod.preset(args.mode)
    except config_mod.ConfigError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.poses:
        cfg["input"]["poses"] = args.poses
    if args.n:
        cfg["selection"]["n"] = args.n
    if args.figures is not None:
        cfg["figures"]["enabled"] = args.figures
    text = config_mod.to_yaml(cfg, commented=not args.plain)
    if args.output in (None, "-"):
        print(text)
        return 0
    path = Path(args.output).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")
    print(f"edit it, then: chemflow com_sel {args.mode} --config {path}")
    return 0


def add_generate_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "generate", help="Write a commented workflow YAML for hit or lead selection")
    parser.add_argument("-o", "--output", default=None,
                        help="file to write (default: print to stdout)")
    parser.add_argument("--mode", default="hit", choices=sorted(config_mod.PRESETS),
                        help="which preset to start from (default hit)")
    parser.add_argument("--poses", help="fill in input.poses while you are here")
    parser.add_argument("-n", "--n", type=int, help="fill in selection.n")
    parser.add_argument("--figures", action="store_true", default=None,
                        help="set figures.enabled: true in the written config")
    parser.add_argument("--no-figures", action="store_false", dest="figures",
                        help="set figures.enabled: false")
    parser.add_argument("--plain", action="store_true",
                        help="no comments, just the values")
    parser.set_defaults(func=_generate)


def add_com_sel_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "com_sel",
        help="Compound prioritisation: hit and lead selection, driven by a YAML",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="com_sel_command", required=True)
    add_hit_parser(commands)
    add_lead_parser(commands)
    add_generate_parser(commands)
