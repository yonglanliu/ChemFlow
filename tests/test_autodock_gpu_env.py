"""`chemflow install autodock-gpu` — the build it would run, and its wiring.

AutoDock-GPU compiles the work-group size into the binary, so the install is a
clone plus a `make`, and the thing most worth asserting is that the command
carries DEVICE, NUMWI and the folder, and that the binary name follows NUMWI.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from chemflow.cli.installation import ALL_ENVS, INSTALLERS
from chemflow.cli.installation import autodock_gpu_env as A


def test_the_binary_name_follows_numwi():
    assert A.binary_name(64) == "autodock_gpu_64wi"
    assert A.binary_name(128) == "autodock_gpu_128wi"


def test_env_file_is_shipped():
    path = A.env_file()
    assert path is not None and path.is_file()
    assert path.name == "environment-autodock-gpu.yaml"


def test_the_env_brings_nvcc_and_autogrid():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load(A.env_file().read_text())
    packages = " ".join(str(d) for d in data["dependencies"])
    assert "cuda-nvcc" in packages          # the build needs a compiler
    assert "autogrid" in packages           # no maps, no docking
    assert "meeko" in packages              # PDBQT in, SDF out


def test_the_build_command_carries_device_numwi_and_folder():
    folder = Path("/tmp/AutoDock-GPU")
    commands = A.build_commands(folder, tool="mamba", env="autodock-gpu",
                                device="CUDA", numwi=128, targets="86")
    assert commands[0][:2] == ["git", "clone"]
    make = " ".join(commands[1])
    assert "make -C /tmp/AutoDock-GPU" in make
    assert "DEVICE=CUDA" in make and "NUMWI=128" in make and "TARGETS=86" in make
    assert make.startswith("mamba run -n autodock-gpu")   # built inside the env


def test_an_existing_clone_is_not_cloned_again():
    commands = A.build_commands(Path("/tmp/x"), tool="conda", env="e", cloned=True)
    assert len(commands) == 1 and commands[0][0] == "conda"


def test_env_commands_create_then_update():
    yaml_path = Path("/tmp/environment-autodock-gpu.yaml")
    create = A.env_commands("adgpu", tool="mamba", yaml_path=yaml_path)
    assert create[0][1:3] == ["env", "create"]
    update = A.env_commands("adgpu", tool="mamba", yaml_path=yaml_path, exists=True)
    assert "--prune" in update[0]


def test_registered_with_an_alias_and_in_install_all():
    entry = next((e for e in INSTALLERS if e[0] == "autodock-gpu"), None)
    assert entry is not None
    assert entry[3] == ("adgpu",)
    assert "autodock-gpu" in ALL_ENVS


def test_the_parser_takes_the_build_options():
    parser = argparse.ArgumentParser()
    A.add_autodock_gpu_install_parser(parser.add_subparsers(), aliases=("adgpu",))
    args = parser.parse_args(["autodock-gpu", "--numwi", "128", "--device",
                              "OCLGPU", "--dry-run"])
    assert args.numwi == 128 and args.device == "OCLGPU" and args.func is A._install
    assert parser.parse_args(["adgpu", "status"]).func is A._status


def test_a_numwi_that_is_not_a_power_of_two_is_refused():
    args = argparse.Namespace(tool="conda", numwi=100, env="e", dir=None,
                              device="CUDA", targets=None, no_env=False,
                              no_env_file=False, recreate=False, dry_run=True)
    assert A._install(args) == 1
