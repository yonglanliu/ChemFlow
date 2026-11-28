"""Pose-aware linker reward as a REINVENT4 ``ExternalProcess`` scoring component.

REINVENT4 starts this module once per RL step, writes one full-molecule SMILES per line to
stdin, and reads JSON from stdout::

    {"version": 1, "payload": {"score": [0.82, NaN, 0.10]}}

Molecules that cannot be scored (unparseable, warheads not found, no 3D pose) get ``NaN``,
which REINVENT4 treats as invalid. Everything except the JSON goes to stderr so library
output cannot corrupt the protocol (same convention as ``chemflow.generative.reinvent.scorer``).

    python -m chemflow.generative.reinvent.linker.geom_scorer \\
        --heads heads.json [--protein protein_xyz.npy] --metric geometry|pocket|pose
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from typing import Callable, Sequence, TextIO

METRICS = ("geometry", "pocket", "pose")


def format_payload(scores: Sequence[float | None]) -> str:
    values = [float("nan") if s is None else float(s) for s in scores]
    return json.dumps({"version": 1, "payload": {"score": values}})


def score_all(smiles: Sequence[str], metric: str,
              score_one: Callable[[str], dict | None]) -> list[float | None]:
    """``metric`` of each SMILES via ``score_one``; ``None`` when a molecule fails."""
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS} (got {metric!r})")
    out: list[float | None] = []
    for smi in smiles:
        try:
            result = score_one(smi)
        except Exception as exc:                 # one bad molecule must not kill the RL step
            print(f"geom_scorer: could not score {smi}: {type(exc).__name__}: {exc}", file=sys.stderr)
            result = None
        out.append(None if result is None else result[metric])
    return out


def main(argv: Sequence[str] | None = None, stdin: TextIO | None = None,
         stdout: TextIO | None = None,
         score_one: Callable[[str], dict | None] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pose-aware linker score for REINVENT4.")
    parser.add_argument("--heads", required=True, help="heads.json written by the designer")
    parser.add_argument("--protein", default=None, help="protein_xyz.npy (heavy-atom coordinates)")
    parser.add_argument("--metric", default="pose", choices=METRICS)
    parser.add_argument("--confs", type=int, default=30)
    parser.add_argument("--sigma", type=float, default=0.6)
    parser.add_argument("--cutoff", type=float, default=3.0)
    parser.add_argument("--scale", type=float, default=3.0)
    parser.add_argument("--geometry-min", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    smiles = [line.strip() for line in stdin if line.strip()]

    with contextlib.redirect_stdout(sys.stderr):         # library chatter must not reach stdout
        if score_one is None:
            import numpy as np

            from chemflow.generative.reinvent.linker import geom_reward as gr

            head1, head2 = gr.heads_from_file(args.heads)
            protein = np.load(args.protein) if args.protein else None
            params = gr.PoseRewardParams(
                n_confs=args.confs, sigma=args.sigma, clash_cutoff=args.cutoff,
                clash_scale=args.scale, geometry_min=args.geometry_min, seed=args.seed)

            def score_one(smi: str):
                return gr.score_molecule(smi, head1, head2, protein, params)

        scores = score_all(smiles, args.metric, score_one)

    stdout.write(format_payload(scores) + "\n")
    stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
