"""Properties, alerts and the window: the parts that must not drift.

RDKit is not available in every environment these tests run in, so the pure
bookkeeping — which Brenk alerts count as reactive, how the window phrases a
failure, how the SDF is split — is tested without it, and the chemistry is
tested behind a skip.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from chemflow.selection import properties as P

rdkit = pytest.importorskip  # used below, per test


# ------------------------------------------------------------ classification
def test_reactive_and_flag_are_different_verdicts():
    assert P.classify_brenk([]) == ""
    assert P.classify_brenk(["aniline"]) == "flag"
    assert P.classify_brenk(["nitro group", "catechol"]) == "flag"
    assert P.classify_brenk(["Michael acceptor 1"]) == "reactive"
    # one reactive among developability flags still condemns the compound
    assert P.classify_brenk(["aniline", "aldehyde"]) == "reactive"


def test_first_reactive_names_the_offender():
    assert P.first_reactive(["aniline", "thiol"]) == "thiol"
    assert P.first_reactive(["aniline"]) == ""


def test_reactive_list_has_no_developability_groups():
    """Guards the distinction the whole module exists for."""
    for benign in ("aniline", "nitro group", "catechol", "halogenated ring",
                   "long aliphatic chain"):
        assert P.classify_brenk([benign]) == "flag", benign


# -------------------------------------------------------------- the window
def _row(**kw):
    base = {"MW": 300.0, "cLogP": 2.0, "TPSA": 60.0, "RotB": 3, "HBD": 1,
            "QED": 0.7, "Brenk_class": ""}
    base.update(kw)
    return base


def test_no_limits_means_no_failures():
    assert P._verdict(_row(), P.window(), [], []) == ""


def test_each_limit_reports_its_own_value():
    fails = P._verdict(_row(MW=600.0, cLogP=6.5),
                       P.window(max_mw=500, max_clogp=5), [], [])
    assert "MW 600" in fails and "cLogP 6.5" in fails


def test_pains_and_brenk_are_separate_switches():
    row = _row(Brenk_class="flag")
    assert P._verdict(row, P.window(), ["quinone_A(370)"], ["aniline"]) == ""
    assert "PAINS" in P._verdict(row, P.window(drop_pains=True), ["quinone_A(370)"], [])
    assert "Brenk" in P._verdict(row, P.window(drop_brenk=True), [], ["aniline"])
    # drop_reactive must NOT remove a developability flag
    assert P._verdict(row, P.window(drop_reactive=True), [], ["aniline"]) == ""


def test_drop_reactive_removes_only_the_reactive_class():
    row = _row(Brenk_class="reactive")
    fails = P._verdict(row, P.window(drop_reactive=True), [], ["aniline", "aldehyde"])
    assert fails.startswith("reactive:aldehyde")


def test_min_qed_is_a_floor_not_a_ceiling():
    assert P._verdict(_row(QED=0.2), P.window(min_qed=0.5), [], []).startswith("QED")
    assert P._verdict(_row(QED=0.9), P.window(min_qed=0.5), [], []) == ""


# ------------------------------------------------------------- SDF splitting
RECORD = """{name}
     RDKit          3D

  0  0  0  0  0  0  0  0  0  0999 V3000
M  END
>  <CNN_VS>  (1)
{score}

$$$$
"""


def _write_sdf(path: Path, names):
    path.write_text("".join(RECORD.format(name=n, score=i)
                            for i, n in enumerate(names)), encoding="utf-8")
    return path


def test_split_keeps_original_fields_and_adds_the_new_ones(tmp_path):
    src = _write_sdf(tmp_path / "in.sdf", ["LIG-1", "LIG-2"])
    verdict = {
        "LIG-1": {c: "" for c in P.COLUMNS} | {"ligand_id": "LIG-1", "MW": 301.2,
                                               "Brenk_class": "flag", "fails": ""},
        "LIG-2": {c: "" for c in P.COLUMNS} | {"ligand_id": "LIG-2", "MW": 702.0,
                                               "fails": "MW 702"},
    }
    kept, dropped = P.split_sdf(src, verdict, out=tmp_path / "ok.sdf",
                                out_rejected=tmp_path / "bad.sdf")
    assert (kept, dropped) == (1, 1)
    ok = (tmp_path / "ok.sdf").read_text()
    bad = (tmp_path / "bad.sdf").read_text()
    assert "LIG-1" in ok and "LIG-2" not in ok
    assert "<CNN_VS>" in ok                      # the docking field survives
    assert "<MW>\n301.2" in ok and "<Brenk_class>\nflag" in ok
    assert "<fails>\nMW 702" in bad
    assert "<Brenk_class>" not in bad            # empty values are not written


def test_a_record_rdkit_could_not_read_goes_to_rejected(tmp_path):
    src = _write_sdf(tmp_path / "in.sdf", ["GOOD", "UNKNOWN"])
    verdict = {"GOOD": {c: "" for c in P.COLUMNS} | {"ligand_id": "GOOD", "fails": ""}}
    kept, dropped = P.split_sdf(src, verdict, out=tmp_path / "ok.sdf",
                                out_rejected=tmp_path / "bad.sdf")
    assert (kept, dropped) == (1, 1)
    assert "UNKNOWN" in (tmp_path / "bad.sdf").read_text()


def test_csv_header_is_the_documented_column_order(tmp_path):
    path = P.write_csv([{c: "" for c in P.COLUMNS}], tmp_path / "p.csv")
    assert path.read_text().splitlines()[0] == ",".join(P.COLUMNS)


def test_summary_reports_without_recounting():
    s = P.Summary(total=10, passed=7, failed=3, pains=1, reactive=2, flagged=4,
                  reasons={"MW": 3}, reactive_alerts={"aldehyde": 2})
    text = "\n".join(s.lines())
    assert "pass 7" in text and "fail 3" in text
    assert "Brenk reactive 2" in text and "aldehyde" in text


# ------------------------------------------------------------------- RDKit
def test_describe_smiles_matches_known_values():
    pytest.importorskip("rdkit")
    rows = P.describe_smiles(["c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O"],
                             names=["benzene", "aspirin"])
    benzene, aspirin = rows
    assert benzene["ligand_id"] == "benzene"
    assert 77 < benzene["MW"] < 79 and benzene["AromRings"] == 1
    assert benzene["HBD"] == 0 and benzene["Fsp3"] == 0.0
    assert 179 < aspirin["MW"] < 181 and aspirin["HBD"] == 1
    assert aspirin["murcko_smiles"] == "c1ccccc1"
    assert all(r["fails"] == "" for r in rows)


def test_aldehyde_is_reactive_and_aniline_is_only_a_flag():
    pytest.importorskip("rdkit")
    rows = P.describe_smiles(["O=Cc1ccccc1", "Nc1ccccc1"])
    classes = [r["Brenk_class"] for r in rows]
    assert classes[0] == "reactive"
    assert classes[1] == "flag"
    # and the default window removes neither
    assert all(r["fails"] == "" for r in rows)
    strict = P.describe_smiles(["O=Cc1ccccc1", "Nc1ccccc1"],
                               limits=P.window(drop_reactive=True))
    assert strict[0]["fails"].startswith("reactive:")
    assert strict[1]["fails"] == ""


def test_unparsable_smiles_is_recorded_not_dropped():
    pytest.importorskip("rdkit")
    rows = P.describe_smiles(["not a molecule"])
    assert len(rows) == 1 and rows[0]["fails"] == "unparsable"
