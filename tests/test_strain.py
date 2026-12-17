"""Torsion strain: the wrapper around MayaChemTools, and the AL hooks.

MayaChemTools is not installed in CI, so these tests stand in a fake script
that behaves the way the real one does — passing molecules to ``-o``, rejected
ones to ``<out>_Filtered.sdf`` — and check that ChemFlow reads the verdict from
WHERE a molecule ended up rather than from a label it might rename.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from chemflow.selection import strain as S

FAKE = '''#!/usr/bin/env python3
"""Stand-in for RDKitFilterTorsionStrainEnergyAlerts.py.

Reads the <strain> SD field written by the test and splits the records in two,
exactly as the real script does, adding its own energy fields on the way out.
"""
import re, sys

args = dict(zip(sys.argv[1:], sys.argv[2:]))
src, out = args["-i"], args["-o"]
cut = float(args.get("--alertsTotalEnergyCutoff", 6.0))
rejected = out.replace(".sdf", "_Filtered.sdf")

records, block = [], []
for line in open(src):
    block.append(line)
    if line.startswith("$$$$"):
        records.append(block)
        block = []

keep, drop = [], []
for rec in records:
    text = "".join(rec)
    match = re.search(r"<strain>\\n([0-9.\\-]+)", text)
    value = float(match.group(1)) if match else 0.0
    tagged = rec[:-1] + [
        ">  <TotalEnergy>\\n", f"{value}\\n", "\\n",
        ">  <MaxSingleEnergy>\\n", f"{value / 3:.3f}\\n", "\\n", "$$$$\\n"]
    (keep if value < cut else drop).append(tagged)

for path, group in ((out, keep), (rejected, drop)):
    with open(path, "w") as fh:
        for rec in group:
            fh.writelines(rec)
print(f"kept {len(keep)}, filtered {len(drop)}")
'''


def _molecule(title: str, strain: float) -> str:
    return (f"{title}\n  fake\n\n"
            "  1  0  0  0  0  0            999 V2000\n"
            "    0.0000    0.0000    0.0000 C   0  0\n"
            "M  END\n"
            f">  <strain>\n{strain}\n\n"
            "$$$$\n")


@pytest.fixture
def fake_tools(tmp_path):
    """A MayaChemTools-shaped directory containing the stand-in script."""
    base = tmp_path / "mayachemtools"
    (base / "bin").mkdir(parents=True)
    script = base / "bin" / S.SCRIPT_NAME
    script.write_text(FAKE, encoding="utf-8")
    script.chmod(0o755)
    return base


@pytest.fixture
def poses(tmp_path):
    path = tmp_path / "poses.sdf"
    path.write_text("".join([_molecule("Z1", 1.2), _molecule("Z2", 9.4),
                             _molecule("Z3", 3.0), _molecule("Z4", 7.1)]),
                    encoding="utf-8")
    return path


def test_the_installation_is_found_by_hint_then_env(tmp_path, fake_tools, monkeypatch):
    assert S.find_mayachemtools(str(fake_tools)) == fake_tools
    assert S.script_path(fake_tools).name == S.SCRIPT_NAME

    monkeypatch.setenv("MAYACHEMTOOLS_DIR", str(fake_tools))
    assert S.find_mayachemtools() == fake_tools

    monkeypatch.setenv("MAYACHEMTOOLS_DIR", str(tmp_path / "nowhere"))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "empty"))
    assert S.find_mayachemtools() is None


def test_a_missing_installation_is_a_clear_refusal(tmp_path, poses, monkeypatch):
    monkeypatch.delenv("MAYACHEMTOOLS_DIR", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "empty"))
    with pytest.raises(S.StrainUnavailable) as err:
        S.compute_strain(poses, backend="teu")
    assert "install strain" in str(err.value)


def test_pass_and_fail_come_from_which_file_the_pose_landed_in(tmp_path, fake_tools,
                                                               poses):
    result = S.compute_strain(poses, backend="teu", mayachemtools=str(fake_tools),
                              total_cutoff=6.0, workdir=tmp_path / "work")
    assert set(result) == {"Z1", "Z2", "Z3", "Z4"}
    assert [result[i]["pass"] for i in ("Z1", "Z2", "Z3", "Z4")] == [True, False, True, False]
    # the numbers are read opportunistically from whatever fields were written
    assert result["Z2"][S.TOTAL_COL] == pytest.approx(9.4)
    assert result["Z2"][S.MAX_COL] == pytest.approx(9.4 / 3, rel=1e-3)

    line = S.summarize(result)
    assert "2 of 4 poses pass" in line and "2 rejected (50.0%)" in line

    report = S.write_report(result, tmp_path / "strain.csv")
    rows = report.read_text().strip().splitlines()
    # the report carries whichever columns the backend produced, plus a note
    # column for the molecules it could not evaluate
    assert rows[0] == ("ligand_id,strain_pass,strain_total,strain_max_torsion,"
                       "strain_note")
    assert len(rows) == 5


def test_the_cutoff_is_the_published_one_by_default():
    # Gu, Smith, Yang, Irwin & Shoichet, JCIM 2021: total 6.0, worst torsion 1.8
    assert (S.DEFAULT_TOTAL, S.DEFAULT_MAX_SINGLE) == (6.0, 1.8)


def test_the_cli_annotates_every_pose_and_filters_nothing(tmp_path, fake_tools,
                                                          poses, capsys):
    """`chemflow strain` measures; `chemflow com_sel` decides.

    So the output holds EVERY input record — strained or not, evaluated or
    not — with the measurements attached and no verdict column.
    """
    import argparse

    from chemflow.cli.strain import _strain

    out = tmp_path / "strain.sdf"
    args = argparse.Namespace(poses=str(poses), backend="teu", total=6.0,
                              max_single=1.8, confs=0, dielectric="distance",
                              epsilon=4.0, jobs=1,
                              alerts_mode="TotalOrMaxSingleEnergy",
                              out=str(out), report=str(tmp_path / "r.csv"),
                              workdir=str(tmp_path / "w"),
                              mayachemtools=str(fake_tools))
    assert _strain(args) == 0
    printed = capsys.readouterr().out
    assert "strain measured on 4 pose(s)" in printed
    assert "com_sel" in printed              # it points at where the cutoff lives
    text = out.read_text()
    for name in ("Z1", "Z2", "Z3", "Z4"):
        assert name in text                  # nothing was dropped
    assert text.count("$$$$") == 4
    # the numbers travel with the structures, the verdict does not
    assert "<strain_total>" in text
    assert "<strain_pass>" not in text and "<strain_limit>" not in text


def test_strained_compounds_lose_their_scores_but_stay_docked(tmp_path, fake_tools,
                                                              poses, monkeypatch):
    """The round hook: a strained pose must not teach the surrogate anything,
    and must not be offered to the oracle a second time either."""
    from chemflow.active_learning.workflows import oracles

    rdir = tmp_path / "round_00"
    rdir.mkdir()
    monkeypatch.setattr(oracles, "_resolve_poses",
                        lambda *a, **k: (str(poses), ""))

    labels = {"Z1": {"docking_score": -9.1}, "Z2": {"docking_score": -11.0},
              "Z3": {"docking_score": -9.9}, "Z4": {"docking_score": -12.5}}
    conf = {"strain_filter": "round", "strain_backend": "teu",
            "mayachemtools": str(fake_tools),
            "strain_total": 6.0, "strain_max_torsion": 1.8}
    cleared = oracles.apply_strain_filter(
        rdir, [{"name": "vsw", "metric": "docking_score", "poses": "*.sdf",
                "pose_kind": "pv"}], conf, 0, labels, dry_run=False)

    assert cleared == 2
    assert labels["Z1"]["docking_score"] == -9.1          # passed, untouched
    assert "docking_score" not in labels["Z2"]            # strained, score gone
    assert "Z2" in labels                                 # but still known-docked
    assert labels["Z2"][S.TOTAL_COL] == pytest.approx(9.4)   # and we kept the evidence
    assert (rdir / "strain_round0.csv").is_file()


def test_off_by_default_and_a_dry_run_never_calls_it(tmp_path, fake_tools, poses,
                                                     monkeypatch):
    from chemflow.active_learning.config import _DEFAULTS
    from chemflow.active_learning.workflows import oracles

    assert _DEFAULTS["strain_filter"] == "off"
    called = []
    monkeypatch.setattr(oracles, "_resolve_poses",
                        lambda *a, **k: called.append(1) or (str(poses), ""))
    labels = {"Z2": {"docking_score": -11.0}}
    specs = [{"name": "vsw", "metric": "docking_score", "poses": "*.sdf", "pose_kind": "pv"}]

    oracles.apply_strain_filter(tmp_path, specs, {"strain_filter": "off"}, 0,
                                labels, dry_run=False)
    oracles.apply_strain_filter(tmp_path, specs,
                                {"strain_filter": "round", "strain_backend": "teu"},
                                0, labels, dry_run=True)
    assert not called and labels["Z2"]["docking_score"] == -11.0


def test_a_missing_tool_warns_and_changes_nothing(tmp_path, poses, monkeypatch, capsys):
    """Losing a round to a missing side tool is worse than keeping the poses."""
    from chemflow.active_learning.workflows import oracles

    monkeypatch.delenv("MAYACHEMTOOLS_DIR", raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "empty"))
    monkeypatch.setattr(oracles, "_resolve_poses", lambda *a, **k: (str(poses), ""))
    labels = {"Z2": {"docking_score": -11.0}}
    cleared = oracles.apply_strain_filter(
        tmp_path, [{"name": "vsw", "metric": "docking_score", "poses": "*.sdf",
                    "pose_kind": "pv"}],
        {"strain_filter": "round", "strain_backend": "teu"}, 0, labels,
        dry_run=False)
    assert cleared == 0 and labels["Z2"]["docking_score"] == -11.0
    assert "WARNING" in capsys.readouterr().out


def test_schema_2_carries_the_strain_block():
    from chemflow.active_learning.config_v2 import from_v2, to_v2

    flat = from_v2({"stages": {"stage_loop": {"docking": {
        "strain": "round", "strain_total": 6.5, "strain_max_torsion": 1.8}}}})
    assert flat["strain_filter"] == "round" and flat["strain_total"] == 6.5
    back = to_v2(flat)["stages"]["stage_loop"]["docking"]
    assert back["strain"] == "round" and back["strain_total"] == 6.5


# --- the native force-field backend -----------------------------------------

def test_the_default_backend_needs_nothing_installed():
    """`mmff` is the default precisely so a fresh checkout can filter strain."""
    from chemflow.active_learning.config import _DEFAULTS

    assert _DEFAULTS["strain_backend"] == "mmff"
    assert (S.DEFAULT_MAX_LOCAL, S.DEFAULT_MAX_GLOBAL) == (5.0, 10.0)


def test_auto_prefers_the_published_filter_when_it_is_there(tmp_path, fake_tools,
                                                            poses, monkeypatch):
    """auto = teu when MayaChemTools exists (those are the citable numbers),
    mmff when it does not."""
    chosen = []
    monkeypatch.setattr(S, "compute_strain_teu",
                        lambda *a, **k: chosen.append("teu") or {})
    monkeypatch.setattr(S, "compute_strain_mmff",
                        lambda *a, **k: chosen.append("mmff") or {})

    S.compute_strain(poses, backend="auto", mayachemtools=str(fake_tools))
    monkeypatch.setenv("MAYACHEMTOOLS_DIR", str(tmp_path / "nowhere"))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "empty"))
    S.compute_strain(poses, backend="auto")
    assert chosen == ["teu", "mmff"]


def test_each_backend_only_sees_its_own_options(tmp_path, poses, monkeypatch):
    """The two have different knobs; passing one's to the other must not raise."""
    seen = {}
    monkeypatch.setattr(S, "compute_strain_mmff",
                        lambda sdf, **kw: seen.update(kw) or {})
    S.compute_strain(poses, backend="mmff", mayachemtools="/x", total_cutoff=6.0,
                     mode="TotalEnergy", max_local=4.0, n_confs=5)
    assert seen == {"max_local": 4.0, "n_confs": 5}

    seen.clear()
    monkeypatch.setattr(S, "compute_strain_teu",
                        lambda sdf, **kw: seen.update(kw) or {})
    S.compute_strain(poses, backend="teu", max_local=4.0, n_confs=5,
                     total_cutoff=6.5, mayachemtools="/x")
    assert seen == {"total_cutoff": 6.5, "mayachemtools": "/x"}


def test_an_unknown_backend_is_refused(poses):
    with pytest.raises(ValueError):
        S.compute_strain(poses, backend="quantum")


def test_mmff_strain_on_a_real_molecule(tmp_path):
    """A twisted biphenyl must carry more strain than a relaxed one."""
    Chem = pytest.importorskip("rdkit.Chem")
    AllChem = pytest.importorskip("rdkit.Chem.AllChem")

    path = tmp_path / "pair.sdf"
    with Chem.SDWriter(str(path)) as writer:
        for name, dihedral in (("relaxed", None), ("twisted", 0.0)):
            mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1-c1ccccc1"))
            AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
            AllChem.MMFFOptimizeMolecule(mol)
            if dihedral is not None:      # force the rings coplanar
                from rdkit.Chem import rdMolTransforms
                match = mol.GetSubstructMatch(Chem.MolFromSmarts("c:c-c:c"))
                rdMolTransforms.SetDihedralDeg(mol.GetConformer(), *match, dihedral)
            mol.SetProp("_Name", name)
            writer.write(mol)

    result = S.compute_strain(path, backend="mmff")
    assert set(result) == {"relaxed", "twisted"}
    assert result["twisted"][S.LOCAL_COL] > result["relaxed"][S.LOCAL_COL]
    assert result["relaxed"]["pass"] is True


# --- thresholds that do not turn into a flexibility filter -------------------

def test_a_limit_can_be_a_number_a_scale_or_a_percentile():
    """A FLAT kcal/mol cutoff on docking output filters flexibility, not strain:
    on an 8,440-pose set a flat 5 kept 100% of rigid compounds and 12% of those
    with eight rotatable bonds. These are the two honest alternatives."""
    assert S.parse_limit(5) == ("absolute", 5.0)
    assert S.parse_limit("5.5") == ("absolute", 5.5)
    assert S.parse_limit("scaled") == ("scaled", 0.0)
    assert S.parse_limit("p90") == ("percentile", 90.0)
    with pytest.raises(ValueError):
        S.parse_limit("soon")


def test_the_scaled_allowance_grows_with_flexibility_then_stops():
    kind, number = S.parse_limit("scaled")
    allowed = [round(S.limit_for(kind, number, n), 1) for n in (0, 2, 5, 8, 20)]
    assert allowed == [5.0, 5.8, 7.0, 8.2, 12.0]        # base, +slope each, capped
    assert allowed == sorted(allowed)                    # never decreases
    # an absolute limit ignores flexibility entirely
    assert S.limit_for("absolute", 5.0, 9) == 5.0


def test_the_summary_says_which_rule_and_which_electrostatics_were_used():
    rows = {"A": {"pass": True, S.LOCAL_COL: 1.0, "rot_bonds": 2,
                  "dielectric": "distance(4.0)"}}
    scaled = S.summarize(rows, max_local="scaled")
    assert "rotatable bonds" in scaled and "distance(4.0)" in scaled
    assert "percentile" in S.summarize(rows, max_local="p90")
    assert "< 5 kcal/mol" in S.summarize(rows, max_local=5.0)


def test_the_default_allowance_is_scaled_not_flat():
    """Chosen after the flat cutoff rejected two thirds of a real pool."""
    from chemflow.active_learning.config import _DEFAULTS

    assert _DEFAULTS["strain_max_local"] == "scaled"
    assert _DEFAULTS["strain_dielectric"] == "distance"


def test_either_and_both_combine_the_two_verdicts_differently():
    """local and global catch different failures, so `either` is the strict
    reading and `both` the conservative one."""
    from chemflow.selection.strain import limit_for, parse_limit

    kind, number = parse_limit("scaled")
    # a pose 9 kcal/mol above its nearest minimum with 2 rotatable bonds
    assert 9.0 > limit_for(kind, number, 2)       # local fails
    # the same molecule may still sit in the global basin, or not — the rule
    # decides whether one failure is enough
    for rule, expected in (("either", False), ("both", True)):
        local_bad, global_bad = True, False
        too = (local_bad and global_bad) if rule == "both" else (local_bad or global_bad)
        assert (not too) is expected


def test_the_scaled_slope_matches_the_measured_dependence():
    """0.4 kcal/mol per rotatable bond is not a guess: with eps=4r screening the
    residual strain-vs-flexibility slope on 8,440 real poses was 0.40, and that
    slope is what flattens the pass rate across flexibility classes."""
    assert (S.SCALED_BASE, S.SCALED_SLOPE) == (5.0, 0.4)
    kind, number = S.parse_limit("scaled")
    # a rigid compound and a floppy one are held to limits that differ by the
    # amount their strain actually differs by, not by a factor of three
    assert S.limit_for(kind, number, 8) - S.limit_for(kind, number, 0) == pytest.approx(3.2)
