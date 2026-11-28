"""Runs INSIDE PyMOL (not in the chemflow env): registers the ``chemflow_dump`` command.

XML-RPC cannot return a selection's atoms (``get_model`` is not serialisable) and PyMOL has no
click callback, so the desktop asks PyMOL to write the current selection to a small JSON file
and reads that. ``chemflow_dump <json path>, <selection>`` writes ``[[object, index], ...]``
where ``index`` is PyMOL's 1-based atom order -- for a ligand loaded from an SDF written by
RDKit that is ``RDKit atom index + 1``.

Loaded by :func:`chemflow.viz.pymol_linker.install_helper`; PyMOL's interpreter has no
ChemFlow, so this file may only use PyMOL and the standard library.
"""

import json

from pymol import cmd


def chemflow_dump(path, selection="sele"):
    rows = []
    try:
        cmd.iterate("(%s)" % selection, "rows.append((model, index))", space={"rows": rows})
    except Exception:
        rows = []                      # no such selection yet == nothing picked
    with open(str(path), "w") as handle:
        json.dump([[m, int(i)] for m, i in rows], handle)


cmd.extend("chemflow_dump", chemflow_dump)
