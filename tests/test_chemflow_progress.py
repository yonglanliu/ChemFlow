"""Progress reporting that survives a redirected SLURM .out file."""

from __future__ import annotations

from chemflow.generative.reinvent.linker.designer import make_progress


def test_first_and_last_always_report():
    out: list[str] = []
    report = make_progress("3D fit", out.append, interval=9999)   # throttle everything else
    for i in range(1, 51):
        report(i, 50)
    assert out[0] == "[3D fit] 1/50 (2%)"
    assert out[-1] == "[3D fit] 50/50 (100%) done"
    assert len(out) == 2            # the 48 in between were throttled away


def test_a_heartbeat_appears_as_time_passes():
    out: list[str] = []
    report = make_progress("fit", out.append, interval=0)         # never throttle
    for i in range(1, 6):
        report(i, 5)
    assert len(out) == 5
    assert out[2] == "[fit] 3/5 (60%)"


def test_percentages_and_the_done_marker():
    out: list[str] = []
    report = make_progress("x", out.append, interval=0)
    report(1, 4); report(4, 4)
    assert out == ["[x] 1/4 (25%)", "[x] 4/4 (100%) done"]


def test_zero_total_does_not_divide_by_zero():
    out: list[str] = []
    make_progress("x", out.append, interval=0)(0, 0)
    assert "100%" in out[0]


def test_generated_script_unbuffers_python_and_timestamps_the_run():
    from hpc import presets

    from chemflow.generative.reinvent.linker import hpc as H

    text = H.render_submit_script(["chemflow", "generate", "reinvent", "linker"],
                                  presets.resources("linker", "linker-cpu"),
                                  job_name="j", workdir="/tmp")
    # Without this the .out file stays empty until the job ends.
    assert "export PYTHONUNBUFFERED=1" in text
    assert text.count("date '+%Y-%m-%d %H:%M:%S'") == 2        # started / finished
