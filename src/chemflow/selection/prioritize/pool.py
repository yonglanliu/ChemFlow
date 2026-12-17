"""Reading the pool: one row per compound, with the gates applied.

Takes whatever the docking and annotation steps produced — an SDF of poses, or
a table with SMILES — and returns a list of plain dicts with normalised keys,
so the tier logic never has to know whether a score was called ``CNN_VS``,
``cnn_vs`` or ``r_i_glide_gscore``.

Two jobs beyond reading:

**One row per compound.** Docking output routinely holds several poses of the
same ligand. Left alone, the top of a ranking fills with one molecule wearing
different hats, and the "list" is shorter than it looks.

**Gates, with a census.** A gate is for the irreparable: a pose you cannot
believe, impossible strain, a reactive group, a property far outside what the
project can carry. Potency, size and lipophilicity are optimisable, so they
belong in the ranking instead. Every rejection is counted by reason, because
a gate that removes 95% of the pool is a decision, not a detail.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

#: SD / column names that mean the same thing, best first.
ALIASES: dict[str, tuple[str, ...]] = {
    "cnn_vs": ("CNN_VS", "cnn_vs", "CNNvs"),
    "cnnscore": ("CNNscore", "cnn_score", "CNNScore"),
    "cnnaffinity": ("CNNaffinity", "CNNaffinity_pK", "cnn_affinity"),
    "cnnvariance": ("CNNvariance", "CNNaffinity_variance", "cnn_variance"),
    "docking_score": ("r_i_docking_score", "r_i_glide_gscore", "docking_score",
                      "glide_gscore", "Chemgauss4", "minimizedAffinity"),
    "ligand_efficiency": ("ligand_efficiency", "LE"),
    "mw": ("MW", "molecular_weight"),
    "clogp": ("cLogP", "clogp", "LogP", "SlogP"),
    "tpsa": ("TPSA", "tpsa"),
    "hbd": ("HBD", "NumHDonors"),
    "hba": ("HBA", "NumHAcceptors"),
    "qed": ("QED", "qed"),
    "lle": ("LLE", "lle", "LipE"),
    "strain": ("strain_local_kcal", "strain_total", "strain"),
    "heavy_atoms": ("HeavyAtoms", "heavy_atoms"),
    "rotb": ("RotB", "RotBonds", "rot_bonds"),
    "smiles": ("SMILES", "smiles", "canonical_smiles"),
    "scaffold": ("murcko_smiles", "scaffold", "Murcko"),
    "pains": ("PAINS",),
    "brenk_class": ("Brenk_class",),
}

NUMERIC = ("cnn_vs", "cnnscore", "cnnaffinity", "cnnvariance", "docking_score",
           "ligand_efficiency", "mw", "clogp", "tpsa", "hbd", "hba", "qed",
           "lle", "strain", "heavy_atoms", "rotb")

#: gate key -> (compound field, comparison, label in the census)
GATES: tuple[tuple[str, str, str, str], ...] = (
    ("min_cnnscore", "cnnscore", "ge", "CNNscore"),
    ("max_cnnvariance", "cnnvariance", "le", "CNNvariance"),
    ("max_docking_score", "docking_score", "le", "docking"),
    ("max_strain", "strain", "le", "strain"),
    ("max_mw", "mw", "le", "MW"),
    ("max_clogp", "clogp", "le", "cLogP"),
    ("max_tpsa", "tpsa", "le", "TPSA"),
    ("max_hbd", "hbd", "le", "HBD"),
    ("min_qed", "qed", "ge", "QED"),
)


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(props: dict, names: Sequence[str]):
    for name in names:
        if props.get(name) not in (None, ""):
            return props[name]
    return None


def normalise(props: dict, *, ident: str, record: int, heavy: int | None,
              scaffold: str | None, fp: Any) -> dict:
    """One compound as the rest of the module expects it."""
    row: dict[str, Any] = {"id": ident, "record": record, "props": props, "fp": fp}
    for key, names in ALIASES.items():
        row[key] = _first(props, names)
    for key in NUMERIC:
        row[key] = _number(row.get(key))
    if heavy:
        row["heavy_atoms"] = heavy
    if row.get("cnn_vs") is None and row.get("cnnscore") is not None \
            and row.get("cnnaffinity") is not None:
        row["cnn_vs"] = row["cnnscore"] * row["cnnaffinity"]
    if row.get("ligand_efficiency") is None and row.get("cnnaffinity") and row.get("heavy_atoms"):
        row["ligand_efficiency"] = row["cnnaffinity"] / row["heavy_atoms"]
    row["scaffold"] = str(scaffold or row.get("scaffold") or f"<none-{ident}>")
    row["pains"] = row.get("pains") or ""
    row["brenk_class"] = row.get("brenk_class") or ""
    return row


# ------------------------------------------------------------------ reading
def read_sdf(path: str | Path, *, fingerprints: bool = True) -> list[dict]:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) \
        if fingerprints else None
    rows = []
    for index, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=False)):
        if mol is None:
            continue
        props = mol.GetPropsAsDict()
        ident = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            scaffold = None
        if not props.get("SMILES"):
            try:
                props["SMILES"] = Chem.MolToSmiles(Chem.RemoveHs(mol))
            except Exception:
                pass
        rows.append(normalise(props, ident=ident or f"mol{index + 1}", record=index,
                              heavy=mol.GetNumHeavyAtoms(), scaffold=scaffold,
                              fp=gen.GetFingerprint(mol) if gen else None))
    return rows


def read_table(path: str | Path, *, smiles_column: str | None = None,
               fingerprints: bool = True) -> list[dict]:
    import csv as _csv

    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    delimiter = "\t" if Path(path).suffix.lower() == ".tsv" else ","
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    records = list(_csv.DictReader(text, delimiter=delimiter))
    if not records:
        return []
    header = list(records[0])
    column = smiles_column or next((c for c in ALIASES["smiles"] if c in header), None)
    if column is None:
        raise ValueError(f"no SMILES column in {Path(path).name} "
                         f"(have: {', '.join(header)})")
    ident_col = next((c for c in ("ligand_id", "ID", "id", "Name", "name", "Title")
                      if c in header), None)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048) \
        if fingerprints else None
    rows = []
    for index, record in enumerate(records):
        mol = Chem.MolFromSmiles(str(record.get(column, "")))
        if mol is None:
            continue
        try:
            scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        except Exception:
            scaffold = None
        ident = (record.get(ident_col) if ident_col else "") or f"mol{index + 1}"
        rows.append(normalise(dict(record), ident=ident, record=index,
                              heavy=mol.GetNumHeavyAtoms(), scaffold=scaffold,
                              fp=gen.GetFingerprint(mol) if gen else None))
    return rows


def read(path: str | Path, *, smiles_column: str | None = None,
         fingerprints: bool = True) -> list[dict]:
    suffix = Path(path).suffix.lower()
    if suffix in {".sdf", ".sd", ".mol"}:
        return read_sdf(path, fingerprints=fingerprints)
    return read_table(path, smiles_column=smiles_column, fingerprints=fingerprints)


# ------------------------------------------------------------------- tidying
def best_pose_per_compound(rows: Iterable[dict], metric: str = "cnn_vs") -> list[dict]:
    """Keep the pose of each compound that is best on ``metric``.

    ``docking_score`` is better when lower; everything else when higher.
    """
    lower_is_better = metric in {"docking_score", "strain"}
    best: dict[str, dict] = {}
    for row in rows:
        value = row.get(metric)
        if value is None:
            value = float("inf") if lower_is_better else float("-inf")
        current = best.get(row["id"])
        if current is None:
            best[row["id"]] = row
            continue
        other = current.get(metric)
        if other is None:
            other = float("inf") if lower_is_better else float("-inf")
        if (value < other) if lower_is_better else (value > other):
            best[row["id"]] = row
    return list(best.values())


def apply_gates(rows: Iterable[dict], gates: dict) -> tuple[list[dict], dict[str, int]]:
    """Returns the survivors and ``{reason: how many it removed}``.

    A compound missing the field a gate needs is kept, not silently dropped —
    an absent column must not masquerade as a failed test.
    """
    census: dict[str, int] = {}
    kept = []
    for row in rows:
        failed: list[str] = []
        for key, field, how, label in GATES:
            limit = gates.get(key)
            if limit is None:
                continue
            value = row.get(field)
            if value is None:
                continue
            if (how == "ge" and value < float(limit)) or \
               (how == "le" and value > float(limit)):
                failed.append(label)
        if gates.get("drop_pains") and row.get("pains"):
            failed.append("PAINS")
        if gates.get("drop_brenk") and row.get("brenk_class"):
            failed.append("Brenk")
        elif gates.get("drop_reactive") and row.get("brenk_class") == "reactive":
            failed.append("Brenk_reactive")
        if failed:
            for name in failed:
                census[name] = census.get(name, 0) + 1
            row["gate_fails"] = "; ".join(failed)
        else:
            row["gate_fails"] = ""
            kept.append(row)
    return kept, census
