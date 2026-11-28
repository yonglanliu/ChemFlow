"""Library-based linker design: search a curated set of real linkers.

Instead of inventing linkers with LinkInvent, this mode takes a library of
*bifunctional* linkers — each a SMILES with exactly two attachment points
(``*``), e.g. Enamine's PROTAC linker catalogue — assembles each one between the
two clicked warheads, and feeds the assembled PROTACs into the same scoring +
3D-fit pipeline used for the generated linkers.

The library file is supplied by the user (Enamine catalogues are proprietary and
cannot be bundled or fetched here). Supported inputs: ``.smi``/``.txt``/``.csv``
(one SMILES per line, optional name in the second column/field) and ``.sdf``.

RDKit is imported lazily, so the library can be *loaded* and textually filtered
without it; assembly needs RDKit.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Sequence

from chemflow.generative.reinvent.linker.heads import HeadSpec
from chemflow.generative.reinvent.linker.results import LinkerCandidate


# ---------------------------------------------------------------------------
# Loading a linker library (textual: keeps entries with two attachment points)
# ---------------------------------------------------------------------------

def _looks_bifunctional(smiles: str) -> bool:
    """A linker needs exactly two attachment points (``*``/``[*]``/``[*:n]``)."""
    return smiles.count("*") == 2


def _sdf_needs_conversion(path: Path, probe: int = 20) -> bool:
    """True for Enamine-style SDFs: real molecules with reactive groups, no ``*`` points."""
    from rdkit import Chem

    seen = 0
    for mol in Chem.SDMolSupplier(str(path), removeHs=False):
        if mol is None:
            continue
        seen += 1
        if any(a.GetAtomicNum() == 0 for a in mol.GetAtoms()):
            return False                     # already has attachment points
        if seen >= probe:
            break
    return seen > 0


def _read_smiles_lines(path: Path, limit: int | None) -> list[tuple[str, str]]:
    entries: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 1 and _looks_bifunctional(parts[0]):
                entries.append((parts[0], parts[1] if len(parts) > 1 else f"linker{len(entries) + 1:05d}"))
                if limit and len(entries) >= limit:
                    break
    return entries


def load_linker_library(path: str | Path, *, limit: int | None = None,
                        log: Callable[[str], None] = print) -> list[tuple[str, str]]:
    """Return ``[(smiles, name), ...]`` for linkers with two attachment points.

    ``.sdf`` files are parsed with RDKit (lazy); line formats (``.smi``/``.csv``/
    ``.txt``) are read textually: the first whitespace/comma field is the SMILES,
    an optional second field is the name.

    An SDF of ordinary bifunctional molecules (Enamine "Comprehensive Linkers": amino acids,
    amino alcohols, ...) has no ``*`` points. Those are converted by
    :mod:`chemflow.generative.reinvent.linker.enamine` (each reactive group becomes the bond
    it would form) and the result is cached on disk, so only the first load is slow.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"linker library not found: {path}")

    entries: list[tuple[str, str]] = []
    suffix = path.suffix.lower()
    if suffix in (".sdf", ".sd"):
        from rdkit import Chem

        if _sdf_needs_conversion(path):
            from chemflow.generative.reinvent.linker import enamine

            cache = enamine.cache_path(path)
            if enamine.cache_is_fresh(cache, path):
                log(f"Using the converted linker library cache: {cache}")
                return _read_smiles_lines(cache, limit)
            log(f"{path.name} has no attachment points; converting its reactive groups "
                "(first time only — this can take a few minutes for a large file)...")
            converted = enamine.convert_sdf(path, log=log)
            try:
                enamine.write_cache(cache, path, converted)
                log(f"Cached the converted library next to the source: {cache}")
            except OSError as exc:
                log(f"(could not write the conversion cache at {cache}: {exc}; it will be "
                    "converted again next time. Set CHEMFLOW_LINKER_CACHE to a writable folder.)")
            return converted[:limit] if limit else converted

        supplier = Chem.SDMolSupplier(str(path))
        for i, mol in enumerate(supplier, start=1):
            if mol is None:
                continue
            smiles = Chem.MolToSmiles(mol)
            if not _looks_bifunctional(smiles):
                continue
            name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"linker{i:05d}"
            entries.append((smiles, name or f"linker{i:05d}"))
            if limit and len(entries) >= limit:
                break
        return entries

    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        delimiter = "," if suffix == ".csv" else None
        reader = csv.reader(handle, delimiter=delimiter) if delimiter else (
            (line.split() for line in handle))
        for i, row in enumerate(reader, start=1):
            if not row:
                continue
            smiles = str(row[0]).strip()
            if not smiles or smiles.startswith("#") or smiles.lower() in ("smiles", "smi"):
                continue
            if not _looks_bifunctional(smiles):
                continue
            name = str(row[1]).strip() if len(row) > 1 and str(row[1]).strip() else f"linker{i:05d}"
            entries.append((smiles, name))
            if limit and len(entries) >= limit:
                break
    return entries


# ---------------------------------------------------------------------------
# Assembly: warhead + bifunctional linker + warhead  ->  whole PROTAC
# ---------------------------------------------------------------------------

def _attach_head(fragment, head):
    """Join ``head`` (one dummy) onto the first dummy of ``fragment``.

    Any further dummies on ``fragment`` are preserved, so calling this twice on a
    two-dummy linker (once per warhead) yields the complete molecule.
    """
    from rdkit import Chem

    n_frag = fragment.GetNumAtoms()
    combo = Chem.CombineMols(fragment, head)
    rw = Chem.RWMol(combo)

    frag_dummy = next(a.GetIdx() for a in rw.GetAtoms()
                      if a.GetAtomicNum() == 0 and a.GetIdx() < n_frag)
    head_dummy = next(a.GetIdx() for a in rw.GetAtoms()
                      if a.GetAtomicNum() == 0 and a.GetIdx() >= n_frag)
    frag_nbr = rw.GetAtomWithIdx(frag_dummy).GetNeighbors()[0].GetIdx()
    head_nbr = rw.GetAtomWithIdx(head_dummy).GetNeighbors()[0].GetIdx()

    rw.AddBond(frag_nbr, head_nbr, Chem.BondType.SINGLE)
    for idx in sorted((frag_dummy, head_dummy), reverse=True):
        rw.RemoveAtom(idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def assemble_protac(head1_smiles: str, head2_smiles: str, linker_smiles: str) -> str:
    """Connect two warheads (one ``*`` each) through a linker (two ``*``)."""
    from rdkit import Chem

    linker = Chem.MolFromSmiles(linker_smiles)
    head1 = Chem.MolFromSmiles(head1_smiles)
    head2 = Chem.MolFromSmiles(head2_smiles)
    if linker is None:
        raise ValueError(f"invalid linker SMILES: {linker_smiles}")
    if head1 is None or head2 is None:
        raise ValueError("invalid warhead SMILES")
    if sum(1 for a in linker.GetAtoms() if a.GetAtomicNum() == 0) != 2:
        raise ValueError(f"linker needs exactly two attachment points: {linker_smiles}")

    intermediate = _attach_head(linker, head1)      # one attachment point left
    full = _attach_head(intermediate, head2)        # fully assembled
    return Chem.MolToSmiles(full, isomericSmiles=False)


# ---------------------------------------------------------------------------
# Search + orchestration
# ---------------------------------------------------------------------------

def search_library(
    head1: HeadSpec,
    head2: HeadSpec,
    linkers: Sequence[tuple[str, str]],
    *,
    min_length: int | None = None,
    max_length: int | None = None,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> list[LinkerCandidate]:
    """Assemble each library linker with the two warheads into a candidate.

    Optional ``min_length``/``max_length`` filter on the linker's effective bond
    length (shortest path between attachment points) keep only linkers that can
    plausibly span the warhead geometry.
    """
    from chemflow.generative.reinvent.linker.scores import linker_metrics

    candidates: list[LinkerCandidate] = []
    seen: set[str] = set()
    skipped = 0
    for smiles, name in linkers:
        if min_length is not None or max_length is not None:
            try:
                length = linker_metrics(smiles).get("linker_length")
            except Exception:
                length = None
            if length is not None:
                if min_length is not None and length < min_length:
                    continue
                if max_length is not None and length > max_length:
                    continue
        # Both orientations: warhead 1 on the first attachment point or on the second. An
        # asymmetric linker (e.g. amine at one end, acid at the other) can only couple one
        # way round to a given warhead handle, and we do not know which, so offer both;
        # duplicates (symmetric linkers) collapse through `seen`.
        for first, second in ((head1, head2), (head2, head1)):
            try:
                protac = assemble_protac(first.smiles, second.smiles, smiles)
            except Exception:
                skipped += 1
                continue
            if protac in seen:
                continue
            seen.add(protac)
            cand = LinkerCandidate(
                index=len(candidates) + 1,
                protac_smiles=protac,
                linker_smiles=smiles,
                warheads=f"{head1.smiles}|{head2.smiles}",
            )
            cand.scores["library_name"] = name
            candidates.append(cand)
        if limit and len(candidates) >= limit:
            log(f"stopped at {limit} assembled PROTACs (library order); raise the limit or "
                "narrow the linker length / ring filters to cover the rest")
            break
    if skipped:
        log(f"{skipped} library linker(s) could not be assembled and were skipped")
    return candidates


def design_from_library(
    head1: HeadSpec,
    head2: HeadSpec,
    library_path: str | Path,
    *,
    models=None,
    fit=None,
    fit_top: int = 50,
    min_length: int | None = None,
    max_length: int | None = None,
    limit: int | None = 2000,
    log: Callable[[str], None] = print,
    progress=None,
    min_rings: int | None = None,
    max_rings: int | None = None,
    sdf_path: str | None = None,
    fit_workers: int | None = None,
) -> list[LinkerCandidate]:
    """Library counterpart to ``design_linkers``: search, score, optional 3D fit."""
    from chemflow.generative.reinvent.linker.designer import fit_candidates, score_candidates

    linkers = load_linker_library(library_path, log=log)
    log(f"{len(linkers)} bifunctional linkers in {Path(library_path).name}")
    candidates = search_library(head1, head2, linkers, min_length=min_length,
                                max_length=max_length, limit=limit, log=log)
    log(f"{len(candidates)} PROTACs assembled from the library")
    if not candidates:
        return candidates
    log("scoring...")
    score_candidates(candidates, models=models)
    if min_rings is not None or max_rings is not None:
        from chemflow.generative.reinvent.linker.modes import apply_linker_filters

        candidates = apply_linker_filters(candidates, min_rings=min_rings, max_rings=max_rings, log=log)
    if fit is not None and fit_top > 0:
        subset = candidates[:fit_top]
        log(f"3D pocket fit for the top {len(subset)} library PROTACs...")
        from chemflow.generative.reinvent.linker.designer import make_progress

        fit_candidates(subset, fit, progress=progress or make_progress("3D fit", log),
                       n_workers=fit_workers)
        from chemflow.generative.reinvent.linker.designer import summarize_fit
        from chemflow.generative.reinvent.linker.fit3d import mark_not_fitted

        mark_not_fitted(candidates[fit_top:], f"outside the best {fit_top} fitted")
        summarize_fit(subset, log)
    if sdf_path != "":
        from chemflow.generative.reinvent.linker.designer import append_sampled_sdf

        target = sdf_path or (Path(library_path).parent / "sampled_linkers.sdf")
        try:
            append_sampled_sdf(candidates, target,
                               source=Path(library_path).name, log=log)
        except Exception as exc:                 # never lose a finished search over bookkeeping
            log(f"warning: could not append to the cumulative SDF ({exc})")
    return candidates
