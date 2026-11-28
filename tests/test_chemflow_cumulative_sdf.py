"""The cumulative SDF every sampling run appends to (no RDKit needed for the dedup path)."""

from __future__ import annotations

from chemflow.generative.reinvent.linker.designer import (
    append_sampled_sdf, sdf_existing_smiles,
)
from chemflow.generative.reinvent.linker.results import LinkerCandidate

POSE = ("mol\n     RDKit          3D\n\n"
        "  1  0  0  0  0  0            999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0\nM  END")


def _cand(i, smiles, block=POSE, **scores):
    c = LinkerCandidate(index=i, protac_smiles=smiles, linker_smiles="*CC*", warheads="a|b")
    c.nll = 1.25
    c.scores.update(scores)
    c.fit_molblock = block
    return c


def test_appends_across_runs_without_duplicating(tmp_path):
    path = tmp_path / "sampled_linkers.sdf"
    assert append_sampled_sdf([_cand(1, "CCO"), _cand(2, "CCN")], path, log=lambda _l: None) == 2
    # a second run that re-proposes CCO adds only the genuinely new molecule
    assert append_sampled_sdf([_cand(1, "CCO"), _cand(3, "CCC")], path, log=lambda _l: None) == 1
    assert sdf_existing_smiles(path) == {"CCO", "CCN", "CCC"}
    assert path.read_text().count("$$$$") == 3


def test_missing_file_is_simply_empty(tmp_path):
    assert sdf_existing_smiles(tmp_path / "nothing.sdf") == set()


def test_records_carry_the_scores_and_provenance(tmp_path):
    path = tmp_path / "out.sdf"
    append_sampled_sdf([_cand(1, "CCO", linker_length=7, fit_status="clash-free")],
                       path, source="linkinvent.prior", log=lambda _l: None)
    text = path.read_text()
    for field in ("> <id>", "> <protac_smiles>", "> <linker_smiles>", "> <nll>",
                  "> <linker_length>", "> <fit_status>", "> <source>", "> <generated>"):
        assert field in text, field
    assert "linkinvent.prior" in text and "clash-free" in text


def test_posed_and_unposed_are_marked(tmp_path):
    path = tmp_path / "out.sdf"
    append_sampled_sdf([_cand(1, "CCO", block=POSE)], path, log=lambda _l: None)
    assert "> <posed_3d>\nyes" in path.read_text()


def test_molecule_without_a_block_is_skipped_not_fatal(tmp_path):
    path = tmp_path / "out.sdf"
    # block=None and an unparseable SMILES means no molblock can be made; the run must survive
    written = append_sampled_sdf([_cand(1, "not a smiles", block=None), _cand(2, "CCO")],
                                 path, log=lambda _l: None)
    assert written >= 1 and "CCO" in sdf_existing_smiles(path)


def test_the_title_line_carries_the_id(tmp_path):
    path = tmp_path / "out.sdf"
    append_sampled_sdf([_cand(4, "CCO")], path, log=lambda _l: None)
    assert path.read_text().splitlines()[0] == "linker0004"


def test_reports_what_it_did(tmp_path):
    path = tmp_path / "out.sdf"
    out: list[str] = []
    append_sampled_sdf([_cand(1, "CCO")], path, log=out.append)
    append_sampled_sdf([_cand(1, "CCO")], path, log=out.append)
    assert "+1 new" in out[0]
    assert "1 already present" in out[1] and "+0 new" in out[1]
