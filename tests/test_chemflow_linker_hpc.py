"""SLURM submission for the linker workflow: presets, command rebuild, script, warnings."""

from __future__ import annotations

from hpc import presets
from hpc.resources import Resources

from chemflow.generative.reinvent.linker import hpc as H

ARGV = ["chemflow", "generate", "reinvent", "linker",
        "--head1-file", "ligand.sdf", "--atom1", "2",
        "--head2-file", "rap.sdf", "--atom2", "13",
        "--prior", "steer/rapa.chkpt",
        "--min-length", "20", "--max-length", "30",
        "--num", "500", "--want-in-window", "50", "--fit-top", "50",
        "-o", "out_linker"]


# ----------------------------------------------------------------- presets


def test_linker_presets_exist_and_are_registered():
    assert "linker" in presets.MODULES
    names = presets.names("linker")
    assert "linker-gpu" in names and "linker-cpu" in names
    assert presets.default_name("linker") in names


def test_gpu_and_cpu_presets_differ_where_it_matters():
    gpu = presets.resources("linker", "linker-gpu")
    cpu = presets.resources("linker", "linker-cpu")
    assert gpu.gpus >= 1 and cpu.gpus == 0
    assert cpu.partition != gpu.partition


def test_overrides_beat_the_preset():
    res = H.resolve("linker-cpu", {"cpus_per_task": 16, "time": "2-00:00:00"})
    assert res.cpus_per_task == 16 and res.time == "2-00:00:00" and res.gpus == 0


# ----------------------------------------------------------------- command rebuild


def test_submit_flags_are_stripped_and_run_flags_kept():
    argv = ARGV + ["--submit", "--hpc-preset", "linker-cpu", "--cpus", "16",
                   "--job-name", "rapa", "--gpu-type", "a100"]
    out = H.rebuild_command(argv)
    for gone in ("--submit", "--hpc-preset", "linker-cpu", "--cpus", "16",
                 "--job-name", "rapa", "--gpu-type", "a100"):
        assert gone not in out, gone
    assert out[0] == "chemflow"                       # the script must be able to call it
    for kept in ("--prior", "steer/rapa.chkpt", "--min-length", "20", "--fit-top", "50"):
        assert kept in out, kept


def test_equals_form_is_stripped_too():
    out = H.rebuild_command(ARGV + ["--hpc-preset=linker-cpu", "--cpus=16", "--submit"])
    assert not [t for t in out if t.startswith("--hpc-preset") or t.startswith("--cpus")]
    assert "--num" in out


def test_run_dry_run_is_not_confused_with_submit_dry_run():
    out = H.rebuild_command(ARGV + ["--dry-run", "--dry-run-submit", "--submit"])
    assert "--dry-run" in out                          # a real run flag: survives
    assert "--dry-run-submit" not in out               # about submitting: stripped


# ----------------------------------------------------------------- script


def test_script_has_directives_env_and_the_command():
    res = presets.resources("linker", "linker-cpu")
    text = H.render_submit_script(ARGV, res, job_name="rapa", workdir="/tmp")
    assert text.startswith("#!/bin/bash")
    assert "#SBATCH --job-name=rapa" in text
    assert "#SBATCH --cpus-per-task=8" in text
    assert "#SBATCH --partition=norm" in text
    assert "conda activate chemflow" in text
    assert "set -euo pipefail" in text
    assert "cd /tmp" in text
    # The command the job runs: the header comment mentions --submit on purpose, so check
    # the invocation line itself rather than the whole file.
    invocation = [l for l in text.splitlines() if l.startswith("chemflow ")]
    assert len(invocation) == 1
    assert invocation[0].startswith("chemflow generate reinvent linker")
    assert "--submit" not in invocation[0]


def test_no_array_and_so_no_concurrency_cap():
    res = presets.resources("linker", "linker-gpu")
    text = H.render_submit_script(ARGV, res, job_name="j", workdir="/tmp")
    assert "--array" not in text and "%" not in text.split("set -euo")[0].replace("%x_%j.out", "")


def test_gpu_preset_requests_a_gres():
    res = presets.resources("linker", "linker-gpu")
    assert "#SBATCH --gres=gpu:" in H.render_submit_script(ARGV, res, workdir="/tmp")


def test_script_is_written_executable(tmp_path):
    res = presets.resources("linker", "linker-cpu")
    path = H.write_submit_script(ARGV, res, job_name="rapa", workdir=tmp_path)
    assert path.name == "rapa.sh" and path.is_file()
    assert path.stat().st_mode & 0o111                 # chmod +x, so sbatch/./ both work


# ----------------------------------------------------------------- warnings


def test_steering_without_a_gpu_is_flagged():
    res = presets.resources("linker", "linker-cpu")
    notes = H.warnings(res, steering=True, fit_top=50)
    assert any("no GPU" in n for n in notes)


def test_idle_gpu_is_flagged_when_not_steering():
    res = presets.resources("linker", "linker-gpu")
    notes = H.warnings(res, steering=False, fit_top=50)
    assert any("idle" in n for n in notes)


def test_big_fit_on_few_cores_is_flagged():
    res = H.resolve("linker-cpu", {"cpus_per_task": 4})
    assert any("fit-top" in n for n in H.warnings(res, steering=False, fit_top=500))


def test_short_walltime_for_steering_is_flagged():
    res = H.resolve("linker-gpu", {"time": "01:00:00"})
    assert any("short for a steering run" in n for n in H.warnings(res, steering=True))


def test_fit_threads_reaches_the_cli():
    argv = H.build_linker_command(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                                  out_dir="o", prior="p.prior", fit_threads=16)
    assert _parse(argv).fit_workers == 16        # allocated cores -> one fit process each
    bare = H.build_linker_command(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                                  out_dir="o", prior="p.prior", fit_threads=0)
    assert "--fit-workers" not in bare and _parse(bare).fit_workers == 0


def test_form_overrides_beat_the_preset_but_keep_what_it_does_not_cover():
    # The desktop sends the form as an override so preset-only fields survive.
    res = H.resolve("linker-gpu", {"cpus_per_task": 32, "mem": "200G", "gpus": 0,
                                   "gpu_type": "", "partition": "norm"})
    assert (res.cpus_per_task, res.mem, res.gpus, res.partition) == (32, "200G", 0, "norm")
    assert res.conda_env == presets.resources("linker", "linker-gpu").conda_env


def test_a_sane_pairing_is_quiet():
    res = presets.resources("linker", "linker-gpu")
    assert H.warnings(res, steering=True, fit_top=50, rounds=1) == []


def test_walltime_parsing():
    assert H._hours("12:00:00") == 12
    assert H._hours("2-00:00:00") == 48
    assert H._hours("00:30:00") == 0.5
    assert H._hours("") == 0
    assert H._hours("nonsense") == 0


# ----------------------------------------------------------------- desktop -> CLI


def _parse(argv):
    """Parse a built command with the real CLI parser.

    ``add_reinvent_parser`` is what ``chemflow generate`` mounts, so the stand-in parser
    starts at the "reinvent" level: drop the leading "chemflow generate".
    """
    import argparse

    from chemflow.cli.reinvent import add_reinvent_parser

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    add_reinvent_parser(sub)
    assert argv[:2] == ["chemflow", "generate"], argv[:2]
    return parser.parse_args(argv[2:])


class _Steer:
    steps, batch_size, sigma, rate, stop_score = 80, 64, 128.0, 0.0001, 0.7


def test_desktop_command_is_a_valid_cli_invocation():
    argv = H.build_linker_command(
        head1_file="hpc_inputs/head1.sdf", atom1=2,
        head2_file="hpc_inputs/head2.sdf", atom2=13,
        out_dir="linker_design", prior="rapa.chkpt",
        reinvent_command="/envs/reinvent/bin/reinvent",
        protein_files=["hpc_inputs/protein1.pdb"], num=500, fit_top=50, device="cpu",
        seed=7, min_length=20, max_length=30, min_rings=1, max_rings=1,
        want_in_window=50, max_rounds=12, steer=_Steer(), pose_reward=True)
    args = _parse(argv)
    assert args.head1_file.endswith("head1.sdf") and args.atom1 == 2
    assert args.head2_file.endswith("head2.sdf") and args.atom2 == 13
    assert args.protein == ["hpc_inputs/protein1.pdb"]
    assert args.prior == "rapa.chkpt" and args.num == 500 and args.seed == 7
    assert (args.min_length, args.max_length) == (20, 30)
    assert (args.min_rings, args.max_rings) == (1, 1)
    assert args.want_in_window == 50 and args.max_rounds == 12
    assert args.steer and args.steer_steps == 80 and args.pose_reward is True
    assert args.fit_top == 50


def test_no_steering_means_no_steer_flags():
    argv = H.build_linker_command(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                                  out_dir="o", prior="p.prior", steer=None)
    assert "--steer" not in argv
    assert _parse(argv).steer is False


def test_pose_reward_can_be_switched_off():
    argv = H.build_linker_command(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                                  out_dir="o", prior="p.prior", steer=_Steer(),
                                  pose_reward=False)
    assert _parse(argv).pose_reward is False


def test_library_mode_omits_the_prior_and_the_generator_flags():
    argv = H.build_linker_command(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                                  out_dir="o", library="enamine.sdf", steer=_Steer())
    args = _parse(argv)
    assert args.library == "enamine.sdf" and args.prior is None
    assert "--steer" not in argv            # steering is meaningless for a library search


def test_a_built_command_survives_the_submit_round_trip():
    argv = H.build_linker_command(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                                  out_dir="o", prior="p.prior", steer=_Steer())
    res = presets.resources("linker", "linker-gpu")
    text = H.render_submit_script(argv, res, job_name="j", workdir="/tmp")
    line = [l for l in text.splitlines() if l.startswith("chemflow ")][0]
    import shlex

    assert _parse(shlex.split(line)).steer is True

# --------------------------------------------------------------- sampling protocol


def _cmd(**kw):
    base = dict(head1_file="a.sdf", atom1=0, head2_file="b.sdf", atom2=0,
                out_dir="o", prior="p.prior")
    base.update(kw)
    return H.build_linker_command(**base)


def test_the_default_protocol_is_left_off_the_command():
    # A generated script should show only what is non-standard, so a reader can
    # see at a glance which knobs were turned.
    argv = _cmd()
    assert "--sampling" not in argv
    assert _parse(argv).sampling == "etkdg"


def test_mcmm_carries_its_step_count():
    argv = _cmd(sampling="mcmm", mc_steps=500)
    args = _parse(argv)
    assert args.sampling == "mcmm" and args.mc_steps == 500
    assert "--conformers" not in argv       # irrelevant to this protocol


def test_presampled_carries_the_conformer_file():
    argv = _cmd(sampling="presampled", conformers="/data/confs.sdf")
    args = _parse(argv)
    assert args.sampling == "presampled" and args.conformers == "/data/confs.sdf"
    assert "--mc-steps" not in argv


def test_the_protocol_is_dropped_when_the_fit_is_off():
    # fit_top 0 disables the fit entirely; naming a sampling protocol would
    # imply conformers are being built when none are.
    assert "--sampling" not in _cmd(sampling="mcmm", fit_top=0)


def test_the_protocol_survives_the_submit_round_trip():
    import shlex

    argv = _cmd(sampling="presampled", conformers="/data/confs.sdf")
    res = presets.resources("linker", "linker-gpu")
    text = H.render_submit_script(argv, res, job_name="j", workdir="/tmp")
    line = [l for l in text.splitlines() if l.startswith("chemflow ")][0]
    assert _parse(shlex.split(line)).conformers == "/data/confs.sdf"


def test_ccd_probe_is_only_emitted_when_it_differs_from_the_default():
    assert "--ccd-probe" not in _cmd(sampling="ccd")
    assert "--ccd-probe" in _cmd(sampling="ccd", ccd_probe=500)
    # Irrelevant to a protocol that has no early stop.
    assert "--ccd-probe" not in _cmd(sampling="mcmm", ccd_probe=500)


def test_the_conformer_count_rides_along_when_set():
    argv = _cmd(sampling="ccd", n_confs=400)
    assert _parse(argv).n_confs == 400
    assert "--n-confs" not in _cmd(sampling="ccd")      # 0 means "use the default"
