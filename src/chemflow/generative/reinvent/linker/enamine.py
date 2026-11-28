"""Turn Enamine "Comprehensive Linkers" (real bifunctional molecules) into linker fragments.

An Enamine linker such as 4-isocyanobutanoic acid is an ordinary molecule with two reactive
groups; the designer needs a fragment with two attachment points (``*``), each standing for
the bond to a warhead atom. Each reactive group is therefore replaced by the bond it would
form in the coupling reaction ("mimic the coupling" convention):

    acid / ester      R-C(=O)OH            ->  R-C(=O)-*       (amide / ester to the warhead)
    amine, Boc-amine  R-NH2, R2NH, R-NHBoc ->  R-NH-*, R2N-*
    alcohol, phenol   R-OH, Ar-OH          ->  R-O-*, Ar-O-*
    halide            R-Br, Ar-Cl ...      ->  R-*             (alkylation / cross-coupling)
    aldehyde, ketone  R-CHO, R2C=O         ->  R-CH2-*, R2CH-* (reductive amination)
    acetal, ketal     protected C=O        ->  as aldehyde / ketone
    alkyne            R-C#CH               ->  R-C#C-*         (Sonogashira)
    boronic acid/ester  Ar-B(OR)2          ->  Ar-*            (Suzuki)
    sulfonyl halide   R-SO2-Hal            ->  R-SO2-*         (sulfonamide)
    isocyanate        R-NCO                ->  R-NH-C(=O)-*    (urea)

Azides, isonitriles and the covalent-linker class have no single-bond equivalent on a warhead
C-H/N-H, so linkers that need them are skipped and counted, not guessed.

Which two groups to convert comes from the file's ``FunctionClass`` property (``Amine_Acid``);
without it every supported group is tried. The chemistry is RDKit reactions; RDKit is imported
lazily so importing this module (and the pure-Python rule table) needs nothing.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Callable

# group name (as used in Enamine's FunctionClass) -> reaction SMARTS (reactant>>product)
RULES: dict[str, list[str]] = {
    "Acid": ["[CX3:1](=[O:2])[OX2H1]>>[C:1](=[O:2])*"],
    "Ester": ["[CX3:1](=[O:2])[OX2;!R][CX4;!R]>>[C:1](=[O:2])*"],
    "Amine": ["[NX3;H2,H1;!$(NC=[O,S,N]);!$(N[S,P]=O):1]>>[N:1]*"],
    "BocAmine": ["[NX3;H1:1]C(=O)O[CX4]([CH3])([CH3])[CH3]>>[N:1]*"],
    # "ProtectedAmine" in the Enamine file = Fmoc / Cbz / other carbamates, N-acetyl /
    # trifluoroacetyl amides and N-benzyl amines. Removing the protecting group exposes the
    # N-H that then couples, so the N becomes the attachment point.
    "ProtectedAmine": [
        "[NX3:1][CX3](=O)[OX2][CH2][c,$([CH]1c2ccccc2-c2ccccc12)]>>[N:1]*",      # Cbz / Fmoc
        "[NX3:1][CX3](=O)[OX2][CX4;!$(C([CH3])([CH3])[CH3])]>>[N:1]*",            # other alkyl carbamates
        "[NX3:1][CX3](=O)[CH3]>>[N:1]*",                                          # acetamide
        "[NX3:1][CX3](=O)C(F)(F)F>>[N:1]*",                                       # trifluoroacetamide
        "[NX3;!$(NC=O):1][CH2;!R]c1ccccc1>>[N:1]*",                               # N-benzyl
    ],
    "Alcohol": ["[OX2H1:1][CX4]>>[O:1]*"],
    "Phenol": ["[OX2H1:1]c>>[O:1]*"],
    "Halide": ["[#6;!$(C=O):1][Cl,Br,I]>>[#6:1]*"],
    "Aldehyde": ["[CX3H1:1](=O)[#6:2]>>[C:1]([#6:2])*"],
    "Ketone": ["[#6:2][CX3;!$(C(=O)[O,N]):1](=O)[#6:3]>>[C:1]([#6:2])([#6:3])*"],
    "Acetal": ["[#6:2][CX4;H1:1]([OX2][CX4])[OX2][CX4]>>[C:1]([#6:2])*"],
    "Ketal": ["[#6:2][CX4;H0:1]([OX2][CX4])([OX2][CX4])[#6:3]>>[C:1]([#6:2])([#6:3])*"],
    "Acethylene": ["[CX2H1:1]#[CX2:2]>>[C:1](*)#[C:2]"],
    "Boronics": ["[#6:1][BX3]([OX2])[OX2]>>[#6:1]*"],
    "SO2Hal": ["[#6:1][SX4:2](=[O:3])(=[O:4])[F,Cl,Br]>>[#6:1][S:2](=[O:3])(=[O:4])*"],
    "Isocyanate": ["[#6:1][N:2]=[C:3]=[O:4]>>[#6:1][N:2][C:3](=[O:4])*"],
}
# Recognised but not convertible without guessing -> skipped with a counted reason.
UNSUPPORTED = {"Azide", "Isonitrile", "CovLinker"}


def split_class(function_class: str) -> list[str]:
    """``'Amine_Acid'`` -> ``['Amine', 'Acid']`` (always two tokens for Enamine classes)."""
    parts = [p for p in (function_class or "").split("_") if p]
    return parts


def looks_like_enamine(properties: dict) -> bool:
    return "FunctionClass" in properties or "Catalog_ID" in properties


def _main_fragment(mol):
    """The fragment that holds the new attachment point ``*``.

    Removing a protecting group or leaving group can leave pieces behind; the biggest piece
    is *not* always the linker (an Fmoc group has 13 heavy atoms), so keep the fragment that
    contains the dummy atom.
    """
    from rdkit import Chem

    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) == 1:
        return mol
    for frag in frags:
        if any(a.GetAtomicNum() == 0 for a in frag.GetAtoms()):
            return frag
    return max(frags, key=lambda f: f.GetNumHeavyAtoms())


def _apply(rxn, mol):
    """All distinct single-conversion products of ``rxn`` on ``mol`` as sanitised mols."""
    from rdkit import Chem

    out, seen = [], set()
    for products in rxn.RunReactants((mol,)):
        for prod in products:
            try:
                prod = _main_fragment(prod)
                Chem.SanitizeMol(prod)
                smi = Chem.MolToSmiles(prod)
            except Exception:
                continue
            if smi not in seen:
                seen.add(smi)
                out.append(Chem.MolFromSmiles(smi))
    return [m for m in out if m is not None]


_RXN_CACHE: dict[str, object] = {}


def _reactions(group: str):
    from rdkit.Chem import AllChem

    result = []
    for smarts in RULES[group]:
        if smarts not in _RXN_CACHE:
            _RXN_CACHE[smarts] = AllChem.ReactionFromSmarts(smarts)
        result.append(_RXN_CACHE[smarts])
    return result


def convert_linker(mol, groups: list[str] | None = None, *, max_outcomes: int = 4):
    """Linker SMILES with two ``*`` for a bifunctional molecule, or ``(None, reason)``.

    ``groups`` is the ordered pair of group names (from ``FunctionClass``); ``None`` tries
    every supported group. At most ``max_outcomes`` distinct results are returned so a
    molecule with many eligible groups does not flood the library.
    """
    from rdkit import Chem

    if groups:
        unsupported = [g for g in groups if g in UNSUPPORTED]
        if unsupported:
            return None, f"unsupported group: {unsupported[0]}"
        unknown = [g for g in groups if g not in RULES]
        if unknown:
            return None, f"unknown group: {unknown[0]}"
        stages = [groups[0], groups[1]] if len(groups) >= 2 else None
        if stages is None:
            return None, "class does not name two groups"
    else:
        stages = None

    def step(mols, candidate_groups):
        nxt, seen = [], set()
        for m in mols:
            for g in candidate_groups:
                for rxn in _reactions(g):
                    for prod in _apply(rxn, m):
                        smi = Chem.MolToSmiles(prod)
                        if smi not in seen:
                            seen.add(smi)
                            nxt.append(prod)
        return nxt

    pool = [mol]
    if stages:
        for g in stages:
            pool = step(pool, [g])
            if not pool:
                return None, f"no {g} group found"
    else:
        for _ in range(2):
            pool = step(pool, list(RULES))
            if not pool:
                return None, "fewer than two supported reactive groups"

    results = []
    for m in pool:
        smi = Chem.MolToSmiles(m)
        if smi.count("*") == 2 and "." not in smi and smi not in results:
            results.append(smi)
    if not results:
        return None, "conversion did not give a connected two-point fragment"
    return results[:max_outcomes], ""


def clean_molecule(mol):
    """Strip counter-ions (hydrochlorides ...) and neutralise: keep the biggest fragment."""
    from rdkit import Chem

    mol = Chem.RemoveHs(mol)
    frags = Chem.GetMolFrags(mol, asMols=True)
    if len(frags) > 1:
        mol = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    try:
        from rdkit.Chem.MolStandardize import rdMolStandardize

        mol = rdMolStandardize.Uncharger().uncharge(mol)
    except Exception:
        pass                                   # keep the charged form rather than lose the entry
    return mol


def convert_sdf(path: str | Path, *, log: Callable[[str], None] = print,
                limit: int | None = None) -> list[tuple[str, str]]:
    """Convert an Enamine-style SDF to ``[(linker_smiles_with_two_stars, name), ...]``."""
    from rdkit import Chem

    path = Path(path).expanduser()
    converted: list[tuple[str, str]] = []
    skipped: Counter = Counter()
    seen: set[str] = set()
    total = 0
    for mol in Chem.SDMolSupplier(str(path), removeHs=False):
        if mol is None:
            continue
        total += 1
        fclass = mol.GetProp("FunctionClass") if mol.HasProp("FunctionClass") else ""
        groups = split_class(fclass) if fclass else None
        smiles_list, reason = (None, "unsupported group") if (
            groups and any(g in UNSUPPORTED for g in groups)) else convert_linker(
                clean_molecule(mol), groups)
        if smiles_list is None:
            skipped[reason] += 1
            continue
        cid = mol.GetProp("Catalog_ID") if mol.HasProp("Catalog_ID") else f"linker{total:05d}"
        for i, smi in enumerate(smiles_list):
            if smi in seen:
                continue
            seen.add(smi)
            converted.append((smi, cid if i == 0 else f"{cid}-{i + 1}"))
        if limit and len(converted) >= limit:
            break
    log(f"Enamine conversion: {len(converted)} linkers from {total} molecules in {path.name}.")
    for reason, n in skipped.most_common(6):
        log(f"  skipped {n}: {reason}")
    return converted


def source_signature(source: str | Path) -> str:
    """Size + mtime of the library file; stored in the cache header to detect a changed file."""
    st = Path(source).expanduser().stat()
    return f"size={st.st_size} mtime={int(st.st_mtime)}"


def cache_path(source: str | Path) -> Path:
    """Where the converted library is cached -- never the home directory (small HPC quota).

    Default: next to the library file (``<name>.chemflow_linkers.smi``). Set
    ``$CHEMFLOW_LINKER_CACHE`` to a folder to put it there instead.
    """
    import os

    p = Path(source).expanduser().resolve()
    override = os.environ.get("CHEMFLOW_LINKER_CACHE", "").strip()
    folder = Path(override).expanduser() if override else p.parent
    return folder / f"{p.stem}.chemflow_linkers.smi"


def cache_is_fresh(cache: Path, source: str | Path) -> bool:
    """True when ``cache`` exists and was written from this exact version of ``source``."""
    try:
        with cache.open("r", encoding="utf-8") as handle:
            header = handle.readline().strip()
    except OSError:
        return False
    return header == f"# source: {source_signature(source)}"


def write_cache(cache: Path, source: str | Path, entries: list[tuple[str, str]]) -> None:
    cache.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"{s} {n}\n" for s, n in entries)
    cache.write_text(f"# source: {source_signature(source)}\n{body}", encoding="utf-8")


def preview(path: str | Path, per_class: int = 2, max_classes: int = 40,
            out=print) -> None:
    """Print original -> converted examples per FunctionClass so the chemistry can be checked.

    ``python -m chemflow.generative.reinvent.linker.enamine <file.sdf> [--per-class N]``
    """
    from rdkit import Chem

    shown: Counter = Counter()
    classes: set[str] = set()
    for mol in Chem.SDMolSupplier(str(Path(path).expanduser()), removeHs=False):
        if mol is None or not mol.HasProp("FunctionClass"):
            continue
        fclass = mol.GetProp("FunctionClass")
        if shown[fclass] >= per_class or (fclass not in classes and len(classes) >= max_classes):
            continue
        classes.add(fclass)
        shown[fclass] += 1
        groups = split_class(fclass)
        if any(g in UNSUPPORTED for g in groups):
            out(f"{fclass:28s} {Chem.MolToSmiles(Chem.RemoveHs(mol))}  ->  (skipped: unsupported)")
            continue
        result, reason = convert_linker(clean_molecule(mol), groups)
        shown_result = ", ".join(result) if result else f"(skipped: {reason})"
        out(f"{fclass:28s} {Chem.MolToSmiles(Chem.RemoveHs(mol))}  ->  {shown_result}")


if __name__ == "__main__":                      # pragma: no cover - manual preview tool
    import argparse

    ap = argparse.ArgumentParser(description="Preview Enamine linker conversion.")
    ap.add_argument("sdf")
    ap.add_argument("--per-class", type=int, default=2)
    ap.add_argument("--convert-all", metavar="OUT.smi",
                    help="convert the whole file and write a .smi (also fills the cache)")
    args = ap.parse_args()
    if args.convert_all:
        entries = convert_sdf(args.sdf)
        write_cache(Path(args.convert_all), args.sdf, entries)
        print(f"wrote {len(entries)} linkers to {args.convert_all}")
    else:
        preview(args.sdf, args.per_class)
