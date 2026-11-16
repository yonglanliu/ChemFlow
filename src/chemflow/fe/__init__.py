"""Backward-compatibility alias: ``chemflow.fe.X`` -> ``alchemforge.X``.

The free-energy engines (``gromacs``, ``openfe``, ``openmm_modeling``) live in the
``alchemforge`` package. This shim keeps old imports such as
``import chemflow.fe.openfe.workflow_defaults`` working by resolving them to the
very same module objects as ``alchemforge.openfe.workflow_defaults``. New code
should import from ``alchemforge`` directly.
"""
from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys

_PREFIX = __name__ + "."          # "chemflow.fe."
_TARGET = "alchemforge."


class _AliasLoader(importlib.abc.Loader):
    def __init__(self, target: str) -> None:
        self._target = target

    def create_module(self, spec):
        return importlib.import_module(self._target)

    def exec_module(self, module) -> None:  # already executed under its real name
        return None


class _AliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        real = _TARGET + fullname[len(_PREFIX):]
        try:
            if importlib.util.find_spec(real) is None:
                return None
        except (ImportError, ValueError):
            return None
        return importlib.util.spec_from_loader(fullname, _AliasLoader(real))


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
