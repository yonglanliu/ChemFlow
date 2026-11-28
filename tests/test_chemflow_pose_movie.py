"""Viewing fitted poses the way a ternary complex is normally shown.

The warheads are identical in every pose, so the right picture is one object
with many states: receptors still, linker moving. These tests cover the SDF
record parsing and the generated .pml, neither of which needs PyMOL or RDKit.
"""

from __future__ import annotations

from pathlib import Path

from chemflow.viz.pose_movie import (
    PoseRecord, filter_records, read_records, view_script, write_records, write_view_script,
)


def _sdf(*records: str) -> str:
    return "".join(records)


def _record(name: str, **props) -> str:
    body = "\n".join(f">  <{k}>\n{v}\n" for k, v in props.items())
    return f"{name}\n  fake\n\n  0  0  0  0\nM  END\n{body}$$$$\n"


# ----------------------------------------------------------------- parsing

def test_records_split_and_keep_their_fields():
    text = _sdf(_record("lk_1", id="lk_1", fit_status="ok", fit_pose_rmsd="0.42"),
                _record("lk_2", id="lk_2", fit_status="tolerance", fit_pose_rmsd="2.10"))
    recs = read_records(text)
    assert [r.name for r in recs] == ["lk_1", "lk_2"]
    assert recs[0].props["fit_status"] == "ok"
    assert recs[1].rmsd() == 2.10
    assert "M  END" in recs[0].block and ">  <" not in recs[0].block


def test_a_record_without_an_id_falls_back_to_the_title_line():
    assert read_records(_record("titled"))[0].name == "titled"


def test_an_unparseable_rmsd_is_none_rather_than_an_error():
    rec = read_records(_record("x", fit_pose_rmsd="n/a"))[0]
    assert rec.rmsd() is None


def test_a_truncated_final_record_does_not_break_the_rest():
    # An interrupted run leaves a dangling record; the complete ones must survive.
    text = _sdf(_record("good", id="good")) + "half\n  fake\n"
    assert [r.name for r in read_records(text)] == ["good", "half"]


def test_round_trip_through_write_records():
    text = _sdf(_record("lk_1", id="lk_1", fit_pose_rmsd="0.4"))
    again = read_records("".join(r.text() for r in read_records(text)))
    assert again[0].name == "lk_1" and again[0].rmsd() == 0.4


# ----------------------------------------------------------------- filtering

def _three():
    return read_records(_sdf(
        _record("a", id="a", fit_status="ok", fit_pose_rmsd="1.80"),
        _record("b", id="b", fit_status="ok", fit_pose_rmsd="0.30"),
        _record("c", id="c", fit_status="tolerance", fit_pose_rmsd="4.00"),
    ))


def test_filtering_sorts_best_first():
    assert [r.name for r in filter_records(_three())] == ["b", "a", "c"]


def test_rmsd_and_status_cuts():
    assert [r.name for r in filter_records(_three(), max_rmsd=2.0)] == ["b", "a"]
    assert [r.name for r in filter_records(_three(), status="ok")] == ["b", "a"]
    assert [r.name for r in filter_records(_three(), limit=1)] == ["b"]


def test_an_unmeasured_pose_cannot_pass_an_rmsd_cut():
    recs = read_records(_sdf(_record("unknown", id="unknown")))
    assert filter_records(recs) == recs            # no cut: kept
    assert filter_records(recs, max_rmsd=99.0) == []   # cut asked for: cannot claim it passes


def test_write_records_is_readable_again(tmp_path):
    path = write_records(tmp_path / "subset.sdf", filter_records(_three(), max_rmsd=2.0))
    assert [r.name for r in read_records(Path(path).read_text())] == ["b", "a"]


# ----------------------------------------------------------------- the script

def test_states_not_separate_objects():
    # The whole point: one object loaded with many states drives the frame slider.
    text = view_script(sdf="poses.sdf")
    assert "load poses.sdf, poses" in text
    assert "cmd.mset" in text and "count_states" in text
    assert "set all_states, off" in text
    assert "split_states" not in text


def test_paths_are_relative_so_the_folder_can_be_copied(tmp_path):
    sdf = tmp_path / "results" / "protac_poses.sdf"
    prot = tmp_path / "results" / "rec.pdb"
    text = view_script(sdf=sdf, proteins=[prot])
    assert "load protac_poses.sdf" in text and "load rec.pdb" in text
    assert str(tmp_path) not in text


def test_a_path_outside_the_script_folder_stays_absolute(tmp_path):
    text = view_script(sdf=tmp_path / "results" / "p.sdf", proteins=["/elsewhere/rec.pdb"])
    assert "load /elsewhere/rec.pdb" in text


def test_chains_are_coloured_separately():
    text = view_script(sdf="p.sdf", proteins=["rec.pdb"])
    assert "get_chains" in text and "palegreen" in text


def test_one_protein_is_named_plainly_and_several_are_numbered():
    assert "load rec.pdb, receptor\n" in view_script(sdf="p.sdf", proteins=["rec.pdb"])
    two = view_script(sdf="p.sdf", proteins=["a.pdb", "b.pdb"])
    assert "receptor_1" in two and "receptor_2" in two


def test_no_protein_means_no_colouring_block():
    text = view_script(sdf="p.sdf")
    assert "get_chains" not in text and "load p.sdf, poses" in text


def test_warheads_are_drawn_thinner_than_the_poses_and_hidden_by_default():
    # Each pose already contains both warheads, so showing these too would just
    # double every stick; they are there to judge a near-miss offset on demand.
    text = view_script(sdf="p.sdf", heads=["h1.sdf", "h2.sdf"])
    assert "set stick_radius, 0.12, warhead_1" in text
    assert "set stick_radius, 0.18, poses" in text
    assert "disable warhead_1" in text and "disable warhead_2" in text


def test_the_view_frames_the_whole_complex_not_just_the_ligand():
    with_protein = view_script(sdf="p.sdf", proteins=["rec.pdb"])
    assert "orient receptor* or poses" in with_protein
    assert "orient poses" in view_script(sdf="p.sdf")      # nothing else to frame


def test_the_script_is_written_where_asked(tmp_path):
    path = write_view_script(tmp_path / "out" / "view_poses.pml", sdf=tmp_path / "out" / "p.sdf")
    assert Path(path).is_file() and "bg_color white" in Path(path).read_text()


def test_the_header_says_how_to_open_it():
    text = view_script(sdf="p.sdf")
    assert "pymol view_poses.pml" in text
    assert "only the linker moves" in text.lower()


# ----------------------------------------------------------------- state captions

def test_each_state_is_captioned_with_its_linker_and_fit():
    from chemflow.viz.pose_movie import state_titles

    recs = read_records(_sdf(
        _record("a", id="lk_a", fit_status="ok", fit_pose_rmsd="0.42"),
        _record("b", id="lk_b", fit_status="tolerance", fit_pose_rmsd="2.10"),
        _record("c", id="lk_c"),
    ))
    titles = state_titles(recs)
    assert titles[0] == "lk_a  |  warhead RMSD 0.42 A"
    assert "tolerance" in titles[1]          # a near miss says so
    assert "ok" not in titles[0]             # a clean fit does not need saying
    assert titles[2] == "lk_c"               # nothing measured, nothing claimed


def test_captions_are_read_from_the_sdf_when_it_exists(tmp_path):
    sdf = tmp_path / "protac_poses.sdf"
    sdf.write_text(_sdf(_record("a", id="lk_a", fit_pose_rmsd="0.5")))
    text = view_script(sdf=sdf)
    assert "set_title" in text and "lk_a  |  warhead RMSD 0.50 A" in text


def test_a_missing_sdf_still_produces_a_usable_script(tmp_path):
    # The script is written before anyone opens it; a run on a cluster may write
    # the two in either order, and a missing file must not be fatal.
    text = view_script(sdf=tmp_path / "not_written_yet.sdf")
    assert "titles = []" in text and "load not_written_yet.sdf, poses" in text


def test_captions_can_be_overridden_or_switched_off(tmp_path):
    sdf = tmp_path / "p.sdf"
    sdf.write_text(_sdf(_record("a", id="lk_a", fit_pose_rmsd="0.5")))
    assert "'mine'" in view_script(sdf=sdf, titles=["mine"])
    assert "titles = []" in view_script(sdf=sdf, titles=())


def test_extra_captions_cannot_outrun_the_states():
    # Guards against a stale SDF: set_title on a state that does not exist errors.
    text = view_script(sdf="p.sdf", titles=["a", "b", "c"])
    assert "if i <= n:" in text
