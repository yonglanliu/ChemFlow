"""3D-fit status labelling for the linker designer (no RDKit needed)."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import fit3d
from chemflow.generative.reinvent.linker.designer import summarize_fit
from chemflow.generative.reinvent.linker.results import LinkerCandidate
from chemflow.generative.reinvent.linker.scores import FIT_COLUMNS, format_value


def _cand(i, **scores):
    c = LinkerCandidate(index=i, protac_smiles="C", linker_smiles="*C*")
    c.scores.update(scores)
    return c


def test_fit_status_tells_clash_from_no_pose():
    R = fit3d.FitResult
    assert fit3d.fit_status(R(True, n_embedded=5, clashes=0)) == "clash-free"
    assert fit3d.fit_status(R(False, "3 contacts", n_embedded=5, clashes=3)) == "clashes"
    assert fit3d.fit_status(R(False, "no conformer", n_embedded=0)) == "no pose"
    assert fit3d.fit_status(R(None, "bad frame")) == "not evaluated"


def test_mark_not_fitted_does_not_overwrite_real_results():
    fitted = _cand(1, fit_status="clash-free", fit_note="")
    rest = _cand(2)
    fit3d.mark_not_fitted([fitted, rest], "outside the best 50 fitted")
    assert fitted.scores["fit_status"] == "clash-free"
    assert rest.scores["fit_status"] == "not fitted"
    assert rest.scores["fit_note"] == "outside the best 50 fitted"


def test_table_shows_status_and_note_not_bare_false():
    keys = [k for k, _l, _f in FIT_COLUMNS]
    assert keys[0] == "fit_status" and "fit_note" in keys
    assert format_value(None, "{:d}") == "n/a"              # missing numbers stay n/a


def test_reach_precheck_proves_too_short():
    # 3 bonds between linker anchors -> 5 bonds -> at most 5*1.6+1 = 9.0 A
    assert fit3d.max_reach(3) == 9.0
    res = fit3d.reach_failure(14.2, 3)
    assert res.ok is False and res.n_embedded == 0
    assert "too short" in res.reason and "14.2" in res.reason and "9.0" in res.reason
    assert fit3d.fit_status(res) == "no pose"


def test_summarize_fit_blames_the_linkers_when_all_are_too_short():
    sub = [_cand(i, fit_status="no pose",
                 fit_note="linker too short: 7 bonds reach at most 12.2 A but your attachment "
                          "atoms are 22.7 A apart")
           for i in range(5)]
    out: list[str] = []
    summarize_fit(sub, out.append)
    text = "\n".join(out)
    assert "5 nothing built" in text
    assert "property of the linkers, not of your poses" in text
    assert "library search" in text


def test_too_short_is_not_mistaken_for_an_embedding_failure():
    # Both are "no pose" with no coordinates, but one means the linkers are wrong
    # and the other means the embedder gave up. Confusing them sends you to change
    # the length window when the lengths were fine.
    sub = [_cand(i, fit_status="no pose",
                 fit_note="linker too short: 7 bonds reach at most 12.2 A but your attachment "
                          "atoms are 22.7 A apart")
           for i in range(4)]
    text = "\n".join(_summary(sub))
    assert "too short to span" in text
    assert "EMBEDDING step" not in text


def test_an_embedder_failure_is_named_as_one():
    from chemflow.generative.reinvent.linker import fit3d

    sub = [_cand(i, fit_status="unconstrained",
                 fit_note=f"RDKit {fit3d.EMBED_FAILURE_NOTE} with both warheads pinned")
           for i in range(4)]
    text = "\n".join(_summary(sub))
    assert "EMBEDDING step" in text
    assert "says nothing about whether" in text


def test_salvaged_poses_are_announced_as_not_being_fits():
    sub = [_cand(1, fit_status="near miss", fit_note="best 1.8 A"),
           _cand(2, fit_status="unconstrained", fit_note="free conformer")]
    text = "\n".join(_summary(sub))
    assert "2 molecule(s) have coordinates in the protein frame that are NOT fits" in text
    assert "protac_poses.sdf" in text


def _summary(sub) -> list[str]:
    out: list[str] = []
    summarize_fit(sub, out.append)
    return out


def test_summarize_fit_blames_the_atoms_only_for_mixed_failures():
    sub = [_cand(1, fit_status="no pose", fit_note="no conformer reproduces both poses"),
           _cand(2, fit_status="no pose", fit_note="geometry too strained")]
    out: list[str] = []
    summarize_fit(sub, out.append)
    assert "mixed reasons" in "\n".join(out)
