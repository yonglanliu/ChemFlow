"""Visualization helpers that drive external viewers.

Currently just :mod:`chemflow.viz.pymol_link`, which controls a live PyMOL session over
its XML-RPC interface. Kept out of ``chemflow.desktop`` on purpose: the CLI
(``chemflow pymol-env``) uses it too, and it must stay importable without Qt.
"""
