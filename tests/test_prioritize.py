"""Compound prioritisation: the decisions that must not drift.

The chemistry needs RDKit, which is not in every environment these run in, so
the parts tested here are the ones that decide what gets bought: how a config
is merged and validated, which pose of a compound survives, what each gate
removes, how the budget is filled, and what the writers emit.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from chemflow.selection.prioritize import config as C
from chemflow.selection.prioritize import pool as P
from chemflow.selection.prioritize import report as R
from chemflow.selection.prioritize import tiers as T


# ------------------------------------------------------------------ config
def test_presets_differ_in_numbers_not_machinery():
    hit, lead = C.preset("hit"), C.preset("lead")
    assert set(hit) == set(lead)
    assert set(hit["selection"]["shares"]) == set(C.TIERS)
    # lead is the stricter of the two, everywhere it matters
    assert lead["gates"]["max_mw"] < hit["gates"]["max_mw"]
    assert lead["gates"]["max_clogp"] < hit["gates"]["max_clogp"]
    assert lead["selection"]["max_similarity"] < hit["selection"]["max_similarity"]
    assert lead["selection"]["max_per_scaffold"] < hit["selection"]["max_per_scaffold"]
    assert lead["selection"]["efficiency_min_heavy"] > hit["selection"]["efficiency_min_heavy"]
    # and it leans on agreement rather than raw score
    assert lead["selection"]["shares"]["consensus"] > hit["selection"]["shares"]["consensus"]


def test_unknown_preset_is_an_error_not_a_guess():
    with pytest.raises(C.ConfigError):
        C.preset("leed")


def test_file_overrides_preset_and_mode_overrides_file(tmp_path):
    path = tmp_path / "w.yaml"
    path.write_text("mode: hit\ngates:\n  max_mw: 321\n", encoding="utf-8")
    cfg = C.load(path)
    assert cfg["mode"] == "hit" and cfg["gates"]["max_mw"] == 321
    # the preset's other keys survive a partial file
    assert cfg["gates"]["drop_reactive"] is True
    lead = C.load(path, mode="lead")
    assert lead["mode"] == "lead" and lead["gates"]["max_mw"] == 321
    assert lead["selection"]["max_per_scaffold"] == 2       # from the lead preset


def test_command_line_overrides_win_over_the_file(tmp_path):
    path = tmp_path / "w.yaml"
    path.write_text("selection:\n  n: 200\n", encoding="utf-8")
    cfg = C.load(path, overrides={"selection": {"n": 42}})
    assert cfg["selection"]["n"] == 42


@pytest.mark.parametrize("broken", [
    {"selection": {"shares": {"potency": 0.5, "consensus": 0.2,
                              "efficiency": 0.1, "series": 0.1}}},   # sums to 0.9
    {"selection": {"n": 0}},
    {"selection": {"max_similarity": 1.5}},
    {"selection": {"max_per_scaffold": 0}},
    {"figures": {"cluster_cutoff": 1.4}},
    {"gates": {"min_cnnscore": 1.5}},
    {"gates": {"max_docking_score": 9.0}},        # a ceiling should be negative
    {"nonsense": {"x": 1}},
])
def test_validation_rejects_configs_that_would_mislead(broken):
    with pytest.raises(C.ConfigError):
        C.load(None, overrides=broken)


def test_yaml_round_trip(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = C.write_template(tmp_path / "t.yaml", "lead")
    text = path.read_text()
    assert text.startswith("# ChemFlow compound prioritisation")
    again = C.load(path)
    assert again["mode"] == "lead"
    assert yaml.safe_load(C.to_yaml(again))["selection"]["n"] == 50


# -------------------------------------------------------------------- pool
def _compound(ident, **kw):
    props = {"CNN_VS": kw.get("cnn_vs"), "CNNscore": kw.get("cnnscore"),
             "CNNaffinity": kw.get("cnnaffinity"),
             "r_i_docking_score": kw.get("docking_score"),
             "MW": kw.get("mw"), "cLogP": kw.get("clogp"), "TPSA": kw.get("tpsa"),
             "strain_local_kcal": kw.get("strain"), "PAINS": kw.get("pains", ""),
             "Brenk_class": kw.get("brenk_class", ""),
             "murcko_smiles": kw.get("scaffold", f"S-{ident}")}
    return P.normalise({k: v for k, v in props.items() if v is not None},
                       ident=ident, record=kw.get("record", 0),
                       heavy=kw.get("heavy"), scaffold=kw.get("scaffold"),
                       fp=kw.get("fp"))


def test_aliases_and_derived_values():
    row = _compound("A", cnnscore=0.9, cnnaffinity=8.0, heavy=20,
                    docking_score=-10.5)
    assert row["cnnscore"] == 0.9 and row["cnnaffinity"] == 8.0
    assert row["docking_score"] == -10.5
    assert row["cnn_vs"] == pytest.approx(7.2)              # derived
    assert row["ligand_efficiency"] == pytest.approx(0.4)   # derived


def test_sdf_heavy_atom_count_is_used_when_the_toolkit_gives_none():
    row = P.normalise({"HeavyAtoms": "26"}, ident="A", record=0, heavy=None,
                      scaffold=None, fp=None)
    assert row["heavy_atoms"] == 26


def test_best_pose_per_compound_respects_the_metric_direction():
    poses = [_compound("A", cnn_vs=3.0, docking_score=-8.0, record=0),
             _compound("A", cnn_vs=6.0, docking_score=-7.0, record=1),
             _compound("B", cnn_vs=1.0, docking_score=-12.0, record=2)]
    by_vs = {r["id"]: r["record"] for r in P.best_pose_per_compound(poses, "cnn_vs")}
    assert by_vs["A"] == 1                      # higher CNN_VS wins
    by_dock = {r["id"]: r["record"]
               for r in P.best_pose_per_compound(poses, "docking_score")}
    assert by_dock["A"] == 0                    # more negative docking wins


def test_gates_count_every_reason_and_keep_rows_missing_the_field():
    rows = [_compound("keep", cnnscore=0.9, mw=400),
            _compound("fat", cnnscore=0.9, mw=700),
            _compound("both", cnnscore=0.2, mw=700),
            _compound("blind", mw=400)]            # no CNNscore at all
    kept, census = P.apply_gates(rows, {"min_cnnscore": 0.8, "max_mw": 500.0})
    assert {r["id"] for r in kept} == {"keep", "blind"}
    assert census == {"CNNscore": 1, "MW": 2}
    assert next(r for r in rows if r["id"] == "both")["gate_fails"] == "CNNscore; MW"


def test_reactive_and_pains_switches_are_independent():
    rows = [_compound("p", pains="quinone_A(370)"),
            _compound("r", brenk_class="reactive"),
            _compound("f", brenk_class="flag")]
    kept, _ = P.apply_gates(rows, {})
    assert len(kept) == 3
    kept, _ = P.apply_gates(rows, {"drop_reactive": True})
    assert {r["id"] for r in kept} == {"p", "f"}        # a flag is not reactive
    kept, _ = P.apply_gates(rows, {"drop_pains": True, "drop_reactive": True})
    assert {r["id"] for r in kept} == {"f"}
    kept, _ = P.apply_gates(rows, {"drop_brenk": True})
    assert {r["id"] for r in kept} == {"p"}            # strict: flags go too


# ------------------------------------------------------------------- tiers
def test_rank_sum_prefers_agreement_over_one_extreme():
    rows = [_compound("extreme", docking_score=-13.0, cnnaffinity=5.0),
            _compound("agreed", docking_score=-10.0, cnnaffinity=8.0),
            _compound("weak", docking_score=-9.0, cnnaffinity=5.5)]
    order = [r["id"] for r in T.rank_sum(rows, ["docking_score", "cnnaffinity"])]
    assert order[0] == "agreed"


def test_series_ordering_only_sees_populated_scaffolds():
    rows = [_compound(f"big{i}", cnn_vs=i, scaffold="CORE") for i in range(5)]
    rows += [_compound("lonely", cnn_vs=99, scaffold="ONE")]
    series = T.orderings(rows, {**C.DEFAULTS["selection"], "series_min_members": 5})["series"]
    assert [r["scaffold"] for r in series] == ["CORE"]
    assert series[0]["id"] == "big4"            # the best member of the family


def _selection(**kw):
    sel = dict(C.DEFAULTS["selection"])
    sel.update(kw)
    return sel


def test_quotas_are_filled_from_four_different_orderings():
    rows = [_compound(f"c{i}", cnn_vs=i, cnnaffinity=i / 2, heavy=25,
                      docking_score=-i, scaffold=f"S{i}") for i in range(40)]
    picked, source = T.pick(rows, _selection(n=20, shares={
        "potency": 0.5, "consensus": 0.5, "efficiency": 0.0, "series": 0.0}),
        log=lambda *a: None)
    assert len(picked) == 20
    assert sorted(set(source.values())) == ["consensus", "potency"]


def test_scaffold_cap_is_enforced_while_filling():
    rows = [_compound(f"c{i}", cnn_vs=100 - i, heavy=25, scaffold="SAME")
            for i in range(10)]
    picked, _ = T.pick(rows, _selection(n=10, max_per_scaffold=3, top_up=False,
                                        shares={"potency": 1.0, "consensus": 0.0,
                                                "efficiency": 0.0, "series": 0.0}),
                       log=lambda *a: None)
    assert len(picked) == 3


def test_top_up_fills_a_tier_that_ran_dry():
    rows = [_compound(f"c{i}", cnn_vs=i, heavy=25, scaffold=f"S{i}") for i in range(30)]
    sel = _selection(n=10, shares={"potency": 0.5, "consensus": 0.0,
                                   "efficiency": 0.0, "series": 0.5})
    picked, source = T.pick(rows, sel, log=lambda *a: None)
    assert len(picked) == 10                       # no series exists, yet full
    assert any(tier.endswith("+") for tier in source.values())
    short, _ = T.pick(rows, {**sel, "top_up": False}, log=lambda *a: None)
    assert len(short) == 5                         # and the switch really switches


def test_efficiency_floor_keeps_fragments_out_of_that_tier():
    rows = [_compound("small", cnn_vs=1, cnnaffinity=7.0, heavy=14, scaffold="A"),
            _compound("large", cnn_vs=1, cnnaffinity=7.0, heavy=30, scaffold="B")]
    sel = _selection(n=1, efficiency_min_heavy=18, top_up=False,
                     shares={"potency": 0.0, "consensus": 0.0,
                             "efficiency": 1.0, "series": 0.0})
    picked, _ = T.pick(rows, sel, log=lambda *a: None)
    assert [r["id"] for r in picked] == ["large"]


# ------------------------------------------------------------------ output
RECORD = "{name}\n  x\n\n  0  0\nM  END\n>  <CNN_VS>\n{i}\n\n$$$$\n"


def test_csv_is_written_in_the_documented_order(tmp_path):
    rows = [_compound("A", cnn_vs=5.0), _compound("B", cnn_vs=9.0)]
    path = R.write_csv(rows, {"A": "potency", "B": "consensus"}, tmp_path / "s.csv")
    table = list(csv.reader(path.read_text().splitlines()))
    assert table[0] == R.COLUMNS
    assert table[1][1] == "B"            # sorted by cnn_vs, best first
    assert table[1][2] == "consensus"


def test_sdf_is_written_by_record_not_by_title(tmp_path):
    src = tmp_path / "in.sdf"
    src.write_text("".join(RECORD.format(name="LIG", i=i) for i in range(3)),
                   encoding="utf-8")
    picked = [_compound("LIG", record=1)]
    written = R.write_sdf(src, picked, {"LIG": "potency"}, tmp_path / "out.sdf")
    text = (tmp_path / "out.sdf").read_text()
    assert written == 1                      # one pose, not all three
    assert "<CNN_VS>\n1" in text and "<selected_for>\npotency" in text


def test_all_compounds_table_keeps_the_rejected(tmp_path):
    rows = [_compound("in"), _compound("out")]
    rows[1]["gate_fails"] = "MW 700"
    path = R.write_all_compounds(rows, tmp_path / "all.csv", picked_ids={"in"})
    body = path.read_text().splitlines()
    assert len(body) == 3
    assert body[1].startswith("in,1,") and body[2].startswith("out,0,MW 700")


def test_summary_says_what_was_removed_and_what_was_chosen():
    cfg = C.preset("hit")
    cfg["input"]["poses"] = "poses.sdf"
    text = R.summarise(cfg, read=1000, compounds=800, gated=120,
                       census={"CNNscore": 600},
                       picked=[_compound("A", cnn_vs=7.0, mw=400.0)],
                       source={"A": "potency"})
    assert "600  CNNscore" in text
    assert "selected     1 compounds" in text
    assert "not values to quote" in text        # the caveat survives
