"""Compound prioritisation: one engine, two presets, one YAML.

``hit``  discovery — a wide window and four tiers spanning potency, consensus,
         efficiency and series coverage. What to buy after a virtual screen.
``lead`` the same engine with lead-like numbers: tighter window, no fragments,
         more budget on compounds two methods agree about, stricter diversity.

    from chemflow.selection.prioritize import config, run
    run(config.load("hit_sel.yaml"))

The command line is ``chemflow com_sel hit`` / ``lead``; the desktop
Compound Selection page writes and reads the same file.
"""

from chemflow.selection.prioritize.config import (  # noqa: F401
    DEFAULTS,
    PRESETS,
    TIERS,
    ConfigError,
    load,
    preset,
    to_yaml,
    validate,
    write_template,
)
from chemflow.selection.prioritize.workflow import Result, run  # noqa: F401

__all__ = ["DEFAULTS", "PRESETS", "TIERS", "ConfigError", "Result", "load",
           "preset", "run", "to_yaml", "validate", "write_template"]
