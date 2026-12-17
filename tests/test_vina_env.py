"""`chemflow install vina` — the commands it would run, and how it is registered.

Nothing here touches conda: the installer's command building is a pure
function so the shape of the install can be asserted without a network, and
the rest is registry wiring that is easy to break silently.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from chemflow.cli.installation import ALL_ENVS, INSTALLERS
from chemflow.cli.installation import vina_env as V


# ---------------------------------------------------------------- commands
def test_env_file_is_shipped_and_found():
    path = V.env_file()
    assert path is not None and path.name == "environment-vina.yaml"
    assert path.is_file()


def test_install_from_the_env_file_creates_then_updates():
    yaml_path = Path("/tmp/environment-vina.yaml")
    create = V.install_commands("vina", tool="mamba", yaml_path=yaml_path)
    assert create == [["mamba", "env", "create", "-n", "vina", "-f", str(yaml_path)]]
    update = V.install_commands("vina", tool="mamba", yaml_path=yaml_path, exists=True)
    assert update[0][1:4] == ["env", "update", "-n"]
    assert "--prune" in update[0]          # an existing env is reconciled, not layered


def test_the_package_list_fallback_names_the_engine_and_the_prep():
    commands = V.install_commands("vina", tool="conda", yaml_path=None)
    assert len(commands) == 1
    flat = " ".join(commands[0])
    assert flat.startswith("conda create -y -n vina")
    for channel in ("conda-forge", "bioconda"):
        assert f"-c {channel}" in flat
    assert " vina" in flat                 # the engine
    assert "meeko" in flat                 # what writes the PDBQT files
    assert "rdkit" in flat and "openbabel" in flat
    # an existing env is installed into, not recreated
    assert V.install_commands("vina", tool="conda", yaml_path=None,
                              exists=True)[0][1] == "install"


# ---------------------------------------------------------------- registry
def test_vina_is_registered_as_an_installer_and_in_install_all():
    names = [name for name, *_rest in INSTALLERS]
    assert "vina" in names
    assert "vina" in ALL_ENVS
    # it sits with the other docking engines, before the non-docking tools
    assert names.index("vina") < names.index("rosetta")


def test_the_parser_offers_install_and_status():
    parser = argparse.ArgumentParser()
    V.add_vina_install_parser(parser.add_subparsers())
    args = parser.parse_args(["vina", "--dry-run"])
    assert args.func is V._install and args.env == "vina"
    args = parser.parse_args(["vina", "status"])
    assert args.func is V._status


def test_the_catalogue_lists_it():
    from chemflow.cli.installation.list_available import ENVIRONMENTS

    row = next((e for e in ENVIRONMENTS if e.env == "vina"), None)
    assert row is not None
    assert row.command == "chemflow install vina"
    assert row.yaml == "environment-vina.yaml"


# ------------------------------------------------------------------ the env
def test_the_environment_yaml_is_cpu_only_and_has_what_vina_needs():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(V.env_file().read_text())
    assert data["name"] == "vina"
    assert set(data["channels"]) >= {"conda-forge", "bioconda"}
    packages = " ".join(str(d) for d in data["dependencies"])
    for needed in ("vina", "meeko", "rdkit", "openbabel", "python=3.11"):
        assert needed in packages
    # Vina is a CPU search: nothing CUDA belongs in this env
    for gpu_only in ("cudnn", "cuda-version", "pytorch-cuda"):
        assert gpu_only not in packages


def test_the_desktop_offers_it_without_a_gpu_option():
    pytest.importorskip("PySide6")
    from chemflow.desktop.environments_page import ENVIRONMENTS

    spec = next((e for e in ENVIRONMENTS if e.key == "vina"), None)
    assert spec is not None
    assert spec.default_env == "vina" and spec.recreate is True
    assert spec.gpu is False               # no card, no CUDA box on the card
