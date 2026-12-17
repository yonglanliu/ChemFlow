"""Docking configuration: one command, six engines, one file per engine.

    chemflow docking generate --engine vina  -o vina.yaml
    chemflow docking generate --engine glide -o glide.yaml
    chemflow docking validate vina.yaml

Every engine asks for different things — a Vina run needs a box, a Glide run
needs a grid archive and a licence, a co-folding run needs a sequence and no
receptor at all — so there is no shared schema pretending otherwise. What is
shared is the first line of every file:

    engine: vina

That key is what the rest of ChemFlow reads to know how to run the job, so a
config is self-describing: you can hand someone a YAML without also telling
them which program it belongs to.

Four of the engines already have a full generator in AlchemFold and this
module delegates to it rather than keeping a second copy:

    boltz, chai        co-folding — sequence in, complex out
    diffdock, gnina    pose prediction / CNN docking against a receptor PDB

The two it owns are the classic docking programs:

    vina               AutoDock Vina / Vinardo, a receptor and a box
    glide              Schrodinger Glide, a prepared grid and a precision

``chemflow alchemfold dock generate`` still exposes every AlchemFold option;
this command is the short route that covers all six engines the same way.
"""

from chemflow.docking.engines import (  # noqa: F401
    ENGINES,
    SUPPORTED_ENGINES,
    EngineError,
    describe,
    generate,
    validate,
    validate_file,
)

__all__ = ["ENGINES", "SUPPORTED_ENGINES", "EngineError", "describe",
           "generate", "validate", "validate_file"]
