"""Enamine linker conversion: rule coverage (pure Python) and, where RDKit exists, chemistry."""

from __future__ import annotations

from chemflow.generative.reinvent.linker import enamine

# Every token that occurs in FunctionClass in Enamine_Comprehensive_Linkers_38319cmpds.
ENAMINE_TOKENS = {
    "Acid", "Acethylene", "Acetal", "Alcohol", "Aldehyde", "Amine", "Azide", "BocAmine",
    "Boronics", "CovLinker", "Ester", "Halide", "Isocyanate", "Isonitrile", "Ketal", "Ketone",
    "Phenol", "ProtectedAmine", "SO2Hal",
}


def test_every_enamine_group_is_supported_or_explicitly_skipped():
    covered = set(enamine.RULES) | enamine.UNSUPPORTED
    assert ENAMINE_TOKENS <= covered, sorted(ENAMINE_TOKENS - covered)
    assert not (set(enamine.RULES) & enamine.UNSUPPORTED)


def test_split_class():
    assert enamine.split_class("Amine_Acid") == ["Amine", "Acid"]
    assert enamine.split_class("ProtectedAmine_Ester") == ["ProtectedAmine", "Ester"]
    assert enamine.split_class("") == []


def test_every_rule_is_a_reaction_with_one_new_star():
    for group, smarts_list in enamine.RULES.items():
        for smarts in smarts_list:
            reactant, product = smarts.split(">>")
            assert product.count("*") == 1, (group, smarts)
            assert "*" not in reactant, (group, smarts)


def test_cache_lives_next_to_the_source_not_in_home(tmp_path, monkeypatch=None):
    import os
    from pathlib import Path

    os.environ.pop("CHEMFLOW_LINKER_CACHE", None)
    f = tmp_path / "lib.sdf"
    f.write_text("a")
    cache = enamine.cache_path(f)
    assert cache.parent == f.resolve().parent and cache.name == "lib.chemflow_linkers.smi"
    # override goes to the chosen folder
    other = tmp_path / "elsewhere"
    os.environ["CHEMFLOW_LINKER_CACHE"] = str(other)
    try:
        assert enamine.cache_path(f).parent == other
    finally:
        os.environ.pop("CHEMFLOW_LINKER_CACHE", None)


def test_cache_freshness_tracks_the_source_file(tmp_path):
    f = tmp_path / "lib.sdf"
    f.write_text("a")
    cache = enamine.cache_path(f)
    assert not enamine.cache_is_fresh(cache, f)                 # nothing written yet
    enamine.write_cache(cache, f, [("*CC*", "L1"), ("*CCO*", "L2")])
    assert enamine.cache_is_fresh(cache, f)
    assert cache.read_text().splitlines()[1] == "*CC* L1"
    f.write_text("the source file changed")
    assert not enamine.cache_is_fresh(cache, f)                 # stale -> reconvert


def test_cache_file_reads_back_through_the_library_loader(tmp_path):
    from chemflow.generative.reinvent.linker import library

    f = tmp_path / "lib.sdf"
    f.write_text("a")
    cache = enamine.cache_path(f)
    enamine.write_cache(cache, f, [("*CC*", "L1"), ("*CCO*", "L2")])
    assert library._read_smiles_lines(cache, None) == [("*CC*", "L1"), ("*CCO*", "L2")]   # header skipped


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


def test_chemistry_when_rdkit_is_available():
    if not _rdkit():
        return                                            # needs RDKit; runs in the chemflow env
    from rdkit import Chem

    def two_stars(smiles, groups):
        res, reason = enamine.convert_linker(Chem.MolFromSmiles(smiles), groups)
        assert res, reason
        for s in res:
            assert s.count("*") == 2 and "." not in s
        return res

    # amino acid -> NH-* ... C(=O)-*
    assert any("N*" in s.replace("(*)", "*") or "*N" in s for s in two_stars("NCCCC(=O)O", ["Amine", "Acid"]))
    # Fmoc-protected amine keeps the LINKER (not the 13-atom Fmoc) and ends up with two stars
    res = two_stars("O=C(OCC1c2ccccc2-c2ccccc12)NCCCC#C", ["ProtectedAmine", "Acethylene"])
    assert all("c2ccccc2" not in s for s in res)
    # isonitrile / azide / covalent classes are skipped, not guessed
    for cls in (["Azide", "Acid"], ["Isonitrile", "Acid"], ["Acid", "CovLinker"]):
        res, reason = enamine.convert_linker(Chem.MolFromSmiles("CCC"), cls)
        assert res is None and "unsupported" in reason
