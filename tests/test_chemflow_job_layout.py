"""Job-name folder rule: everything for a job under <workdir>/<job_name>/."""

from __future__ import annotations

from pathlib import Path

from chemflow.generative.reinvent.linker.layout import (
    DEFAULT_JOB_NAME, job_paths, resolve_out_dir, safe_job_name,
)


def test_job_name_makes_the_folder():
    p = job_paths("/work", "rapa_linker")
    assert p.root == Path("/work/rapa_linker")
    assert p.inputs == Path("/work/rapa_linker/inputs")
    assert p.scripts == Path("/work/rapa_linker/scripts")
    assert p.results == Path("/work/rapa_linker/results")
    assert p.steer == Path("/work/rapa_linker/steer")


def test_outputs_land_in_results_and_the_script_in_scripts():
    p = job_paths("/work", "rapa")
    assert p.sdf == Path("/work/rapa/results/sampled_linkers.sdf")
    assert p.script == Path("/work/rapa/scripts/rapa.sh")


def test_pointing_the_working_folder_at_the_job_does_not_nest_it_twice():
    # /work/rapa + job "rapa" must not become /work/rapa/rapa
    assert job_paths("/work/rapa", "rapa").root == Path("/work/rapa")


def test_no_job_name_keeps_the_historical_folder():
    assert job_paths("/work", None).root == Path("/work") / DEFAULT_JOB_NAME
    assert job_paths("/work", "   ").root.name == DEFAULT_JOB_NAME


def test_job_names_are_safe_as_folders_and_slurm_names():
    assert safe_job_name("my run/v2 *beta*") == "my_run_v2_beta"
    assert safe_job_name("../../etc/passwd") == "etc_passwd"       # no traversal
    assert safe_job_name("") == DEFAULT_JOB_NAME
    assert safe_job_name("keep-this_one.2") == "keep-this_one.2"


def test_explicit_out_dir_wins_over_the_job_name():
    p = resolve_out_dir("somewhere_else", "rapa", workdir="/work")
    assert p.root == Path("/work/somewhere_else")
    assert p.job_name == "rapa"            # the SLURM name still comes from --job-name


def test_out_dir_alone_names_the_job_after_the_folder():
    p = resolve_out_dir("/abs/run7", None, workdir="/work")
    assert p.root == Path("/abs/run7") and p.job_name == "run7"


def test_no_out_dir_falls_back_to_the_job_name():
    assert resolve_out_dir(None, "rapa", workdir="/work").root == Path("/work/rapa")


def test_create_makes_the_folders_and_is_idempotent(tmp_path):
    p = job_paths(tmp_path, "run1").create()
    for folder in (p.root, p.inputs, p.scripts, p.results):
        assert folder.is_dir()
    assert p.create() is not None          # running twice must not raise
