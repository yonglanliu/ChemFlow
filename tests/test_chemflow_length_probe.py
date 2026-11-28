"""Pre-flight length probe and the post-run reward diagnostic (no REINVENT4 needed)."""

from __future__ import annotations

import csv

from chemflow.generative.reinvent.linker.designer import check_window_reachable, diagnose_reward


# --------------------------------------------------------------------- length probe


def test_silent_when_the_window_overlaps_what_the_prior_produces():
    out: list[str] = []
    check_window_reachable([4, 6, 7, 9, 12], 6, 14, log=out.append)
    assert "Length probe" in "\n".join(out)


def test_rare_but_possible_window_warns_with_the_expected_yield():
    # the real case: 20-30 bonds happens, but in well under 1% of samples
    lengths = sorted([2] * 900 + [25] * 2)
    out: list[str] = []
    check_window_reachable(lengths, 20, 30, log=out.append)       # must NOT raise
    text = "\n".join(out)
    assert "2 of 902" in text and "rare" in text
    assert "Linkers to sample" in text


def test_raises_only_when_nothing_comes_close():
    try:
        check_window_reachable([3, 5, 6, 7, 11], 20, 30, log=lambda _l: None)
    except RuntimeError as exc:
        text = str(exc)
        assert "11 bonds" in text and "Library search" in text and "curriculum" in text
    else:
        raise AssertionError("expected RuntimeError before the expensive RL")


def test_degenerate_linkers_are_called_out():
    out: list[str] = []
    check_window_reachable([0] * 70 + [5] * 30, 4, 8, log=out.append)
    assert "length 0" in "\n".join(out) and "same atom" in "\n".join(out)


def test_boundary_and_noop_cases():
    check_window_reachable([3, 20], 20, 30, log=lambda _l: None)   # exactly reaches lo
    check_window_reachable([], 20, 30, log=lambda _l: None)
    check_window_reachable([3, 4], None, None, log=lambda _l: None)
    check_window_reachable([3, 4, 5], None, 8, log=lambda _l: None)


# --------------------------------------------------------------------- reward diagnostic


def _write_csv(path, rows, cols):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


COLS = ["Agent", "Prior", "Target", "Score", "SMILES", "SMILES_state", "Warheads", "Linker",
        "QED", "QED (raw)", "Pose geometry", "Pose geometry (raw)", "step"]


def test_diagnostic_names_the_dead_terms(tmp_path):
    path = tmp_path / "staged_learning_1.csv"
    rows = [{"Agent": 6, "Prior": 6, "Target": 6, "Score": 0.0, "SMILES": "C",
             "SMILES_state": 1, "Warheads": "a|b", "Linker": "*C*", "QED": 0.005,
             "QED (raw)": 0.005, "Pose geometry": 0.0, "Pose geometry (raw)": 0.0, "step": 1}
            for _ in range(20)]
    _write_csv(path, rows, COLS)
    out: list[str] = []
    means = diagnose_reward(path, log=out.append)
    assert set(means) == {"QED", "Pose geometry", "Score"}
    text = "\n".join(out)
    assert text.count("DEAD") == 2                      # both terms flagged, Score never flagged
    assert "this run did not train" in text


def test_diagnostic_is_quiet_when_terms_are_alive(tmp_path):
    path = tmp_path / "staged_learning_1.csv"
    rows = [{"Agent": 6, "Prior": 6, "Target": 6, "Score": 0.6, "SMILES": "C",
             "SMILES_state": 1, "Warheads": "a|b", "Linker": "*C*", "QED": 0.5,
             "QED (raw)": 0.5, "Pose geometry": 0.7, "Pose geometry (raw)": 0.7, "step": 1}
            for _ in range(10)]
    _write_csv(path, rows, COLS)
    out: list[str] = []
    means = diagnose_reward(path, log=out.append)
    assert abs(means["Score"] - 0.6) < 1e-9
    assert "DEAD" not in "\n".join(out)


def test_diagnostic_survives_a_missing_file(tmp_path):
    assert diagnose_reward(tmp_path / "nope.csv", log=lambda _l: None) == {}
