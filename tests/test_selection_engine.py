"""Tests for the compound-selection engine (no RDKit / Qt needed)."""

import math

import numpy as np
import pandas as pd

from chemflow.selection.engine import (
    Constraint,
    Objective,
    apply_constraints,
    diversity_pick,
    load_table,
    numeric_columns,
    score_mpo,
)


def _frame():
    return pd.DataFrame({
        "ID": ["a", "b", "c", "d", "e"],
        "SMILES": ["C", "CC", "CCC", "CCCC", "CCCCC"],
        "MW": [200.0, 350.0, 450.0, 600.0, np.nan],
        "LogD": [1.0, 2.5, 3.5, 5.5, 2.0],
        "Cluster": [0, 0, 1, 1, 2],
    })


def test_constraints_inclusive_and_missing_fail():
    passed, report = apply_constraints(_frame(), [Constraint("MW", 200, 450)])
    assert passed["ID"].tolist() == ["a", "b", "c"]          # 200/450 inclusive, NaN fails
    assert report.loc[0, "fails_alone"] == 2


def test_constraints_open_sides_and_disabled():
    passed, _ = apply_constraints(_frame(), [Constraint("LogD", maximum=3.0),
                                             Constraint("MW", 9999, enabled=False)])
    assert passed["ID"].tolist() == ["a", "b", "e"]


def test_constraint_report_order_dependent_remaining():
    _, report = apply_constraints(_frame(), [Constraint("MW", 0, 400), Constraint("LogD", 2, 9)])
    assert report["remaining"].tolist() == [2, 1]


def test_desirability_higher_lower_range():
    x = [0, 5, 10, 15, np.nan]
    assert Objective.higher("p", 0, 10).desirability(x).tolist() == [0, 0.5, 1, 1, 0]
    assert Objective.lower("p", 5, 15).desirability(x).tolist() == [1, 1, 0.5, 0, 0]
    win = Objective.window("p", 0, 5, 10, 20).desirability([-1, 0, 2.5, 7, 10, 15, 20, 25])
    assert win.tolist() == [0, 0, 0.5, 1, 1, 0.5, 0, 0]


def test_desirability_step_when_points_coincide():
    assert Objective.higher("p", 5, 5).desirability([4, 5, 6]).tolist() == [0, 1, 1]


def test_objective_validation():
    for bad in (Objective("p", "range", 5, 1, 2, 3), Objective("p", "bogus"),
                Objective.higher("p", 0, 1, weight=-1)):
        try:
            bad.validate()
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_mpo_weights_and_ranking():
    objs = [Objective.window("LogD", 0, 1, 3, 5, weight=3.0),
            Objective.lower("MW", 300, 500, weight=1.0)]
    scored = score_mpo(_frame(), objs)
    row = scored.set_index("ID")
    # b: LogD 2.5 -> 1, MW 350 -> 0.75 ; MPO = (3*1 + 0.75)/4
    assert math.isclose(row.loc["b", "MPO"], 3.75 / 4)
    assert scored["Rank"].tolist() == list(range(1, 6))
    assert scored["MPO"].is_monotonic_decreasing
    assert scored.iloc[0]["ID"] == "a" and math.isclose(row.loc["a", "MPO"], 1.0)
    assert row.loc["d", "MPO"] < row.loc["b", "MPO"]
    assert row.loc["e", "d_MW"] == 0                       # missing value scores 0


def test_mpo_ignores_zero_weight_and_needs_objective():
    scored = score_mpo(_frame(), [Objective.higher("LogD", 0, 5, weight=0.0),
                                  Objective.higher("MW", 0, 1000, weight=1.0)])
    assert "d_LogD" not in scored.columns
    try:
        score_mpo(_frame(), [])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_two_stage_flow_keeps_attrs():
    frame = _frame()
    frame.attrs["molblocks"] = {"a": "x"}
    passed, _ = apply_constraints(frame, [Constraint("MW", 0, 1000)])
    scored = score_mpo(passed, [Objective.higher("LogD", 0, 5)])
    assert scored.attrs["molblocks"] == {"a": "x"}


def test_diversity_pick_one_per_cluster_then_relax():
    ranked = score_mpo(_frame(), [Objective.higher("LogD", 0, 6)])
    top2 = diversity_pick(ranked, 2)
    assert len(set(top2["Cluster"])) == 2                   # two different clusters
    all5 = diversity_pick(ranked, 5)
    assert sorted(all5["ID"]) == ["a", "b", "c", "d", "e"]  # relaxed until filled
    assert diversity_pick(ranked, 99).shape[0] == 5


def test_diversity_pick_takes_best_of_each_cluster():
    ranked = score_mpo(_frame(), [Objective.higher("LogD", 0, 6)])
    picked = diversity_pick(ranked, 3)
    best_in_cluster = ranked.groupby("Cluster").head(1)["ID"].tolist()
    assert sorted(picked["ID"]) == sorted(best_in_cluster)


def test_parse_value_numbers_and_text():
    from chemflow.selection.engine import parse_value

    assert parse_value("12") == 12 and isinstance(parse_value("12"), int)
    assert parse_value(" -8.25 ") == -8.25
    assert parse_value("1e-3") == 0.001
    assert parse_value("qikprop-out") == "qikprop-out"
    assert parse_value("") is None and parse_value(None) is None


def test_rdkit_properties_if_available():
    try:
        import rdkit  # noqa: F401
    except ImportError:
        return                                   # RDKit not installed here
    from chemflow.selection.engine import RDKIT_COLUMNS, rdkit_properties

    out = rdkit_properties(["CCO", "not a smiles", "c1ccccc1"])
    assert list(out.columns) == list(RDKIT_COLUMNS) and len(out) == 3
    assert abs(out.loc[0, "MW"] - 46.07) < 0.05
    assert out.loc[1].isna().all()
    assert out.loc[2, "AromRings"] == 1


def test_load_csv_detects_columns_and_numbers(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("Name,canonical_smiles,docking,note\nz1,CCO,-8.1,hi\nz2,CCN,-7.0,yo\n")
    frame = load_table(path)
    assert frame.columns[:2].tolist() == ["ID", "SMILES"]
    assert frame["ID"].tolist() == ["z1", "z2"]
    assert numeric_columns(frame) == ["docking"]


def test_load_smi_and_duplicate_ids(tmp_path):
    path = tmp_path / "x.smi"
    path.write_text("CCO a\nCCN a\nCCC b\n")
    frame = load_table(path)
    assert frame["ID"].tolist() == ["a", "a_2", "b"]


def test_load_csv_without_smiles_is_clear_error(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("a,b\n1,2\n")
    try:
        load_table(path)
    except ValueError as exc:
        assert "SMILES" in str(exc)
    else:
        raise AssertionError("expected ValueError")
