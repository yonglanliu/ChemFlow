#!/usr/bin/env python
"""Thin wrapper kept for convenience; the logic lives in alchemfold.boltz.template_prep.

    python pdb_to_boltz_template.py in.pdb out.cif [--keep-chains A,B]
or: alchemfold template-prep in.pdb -o out.cif --chains A --sequence
"""
import argparse

from alchemfold.boltz.template_prep import pdb_to_template_cif


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pdb")
    ap.add_argument("cif")
    ap.add_argument("--keep-chains", default="")
    a = ap.parse_args()
    for chain, n in pdb_to_template_cif(a.pdb, a.cif, a.keep_chains).items():
        print(f"chain {chain}: {n} residues")
    print("wrote", a.cif)


if __name__ == "__main__":
    main()
