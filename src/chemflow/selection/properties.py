"""Physicochemical properties, substructure alerts and the property window.

One pass over an SDF of docked poses (or a list of SMILES) gives, per compound:
MW, Crippen cLogP, TPSA, HBD, HBA, rotatable bonds, rings, aromatic rings,
Fsp3, heavy atoms, QED, the Bemis-Murcko scaffold, canonical SMILES, and the
PAINS / Brenk substructure alerts — then, optionally, a verdict against a
property window.

Two design decisions worth knowing about.

**PAINS and Brenk are kept apart.** PAINS (Baell & Holloway) is empirical:
substructures that come up active in assay after assay, often by interference.
A PAINS match is a reason to design a counter-screen, not proof the compound is
useless. Brenk et al. (ChemMedChem 2008) is prospective medicinal chemistry:
groups you would have to engineer away later. Reporting them in one column
loses that distinction.

**Brenk matches are split again by :data:`REACTIVE`.** An acid halide, an
aldehyde, a Michael acceptor or an epoxide threatens the *measurement* — a hit
is likely covalent or a redox artefact — and is worth removing from a purchase
list. An aniline, a nitro group or a catechol threatens the *project*, months
later, in metabolism and tox. At the hit stage the second kind is a note, not a
veto: in catalogue space, blanket Brenk removal deletes a large share of the
library over anilines alone. So ``Brenk_class`` reads ``reactive`` or ``flag``,
and only ``reactive`` is removed, and only when you ask.

Nothing is dropped silently: every compound carries a ``fails`` string naming
the limits it broke, and with no limits at all the module simply annotates.

See also :mod:`chemflow.selection.strain` (pose strain, run before this) and
:mod:`chemflow.selection.engine` (constraints, MPO and diversity, run after).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

COLUMNS = ["ligand_id", "SMILES", "MW", "cLogP", "TPSA", "HBD", "HBA", "RotB",
           "Rings", "AromRings", "Fsp3", "HeavyAtoms", "QED", "LLE",
           "murcko_smiles", "PAINS", "Brenk", "Brenk_class", "fails"]

#: Brenk alerts worth REMOVING a purchase candidate over — groups that react
#: with the protein or the assay buffer. Matched case-insensitively as
#: substrings of RDKit's alert descriptions, which differ slightly by version.
REACTIVE = (
    "acid halide", "acyl cyanide", "acyl hydrazine", "aldehyde", "azide",
    "azo group", "beta-keto/anhydride", "carbo cation", "cyanate",
    "cyanamide", "cyanohydrin", "diazo", "disulphide", "disulfide",
    "ester of hobt", "four member lactone", "isocyanate", "ketene",
    "michael acceptor", "n-halo", "n-nitroso", "peroxide", "phosphor",
    "silicon halogen", "sulfonyl cyanide", "thioester", "thiol",
    "three-membered heterocycle", "triflate", "chinone", "quinone",
    "heavy metal",
)

#: The field a pose may carry with a PREDICTED affinity, used for LLE.
AFFINITY_FIELDS = ("CNNaffinity", "CNNaffinity_pK", "pKd", "pIC50")


@dataclass
class Summary:
    """What one annotation run did, so callers can report without re-counting."""

    total: int = 0
    passed: int = 0
    failed: int = 0
    unreadable: int = 0
    pains: int = 0
    reactive: int = 0
    flagged: int = 0
    reasons: dict = field(default_factory=dict)
    reactive_alerts: dict = field(default_factory=dict)

    def lines(self) -> list[str]:
        out = [f"{self.total:,} compounds   pass {self.passed:,}   fail {self.failed:,}"]
        if self.unreadable:
            out.append(f"  {self.unreadable:,} record(s) RDKit could not parse")
        if self.pains:
            out.append(f"  PAINS {self.pains:,}")
        if self.reactive:
            out.append(f"  Brenk reactive {self.reactive:,}  (remove candidates)")
        if self.flagged:
            out.append(f"  Brenk flag     {self.flagged:,}  (developability note)")
        for name, n in sorted(self.reactive_alerts.items(), key=lambda kv: -kv[1])[:10]:
            out.append(f"      {n:>6,}  {name}")
        for name, n in sorted(self.reasons.items(), key=lambda kv: -kv[1]):
            out.append(f"    {n:>6,}  {name}")
        return out


# --------------------------------------------------------------------- alerts
def classify_brenk(alerts: Sequence[str]) -> str:
    """``reactive`` if any alert is on :data:`REACTIVE`, else ``flag``, else ``""``."""
    if not alerts:
        return ""
    low = [a.lower() for a in alerts]
    return "reactive" if any(k in a for a in low for k in REACTIVE) else "flag"


def first_reactive(alerts: Sequence[str]) -> str:
    """The alert that made :func:`classify_brenk` say ``reactive``, for the message."""
    for alert in alerts:
        if any(k in alert.lower() for k in REACTIVE):
            return alert
    return ""


def alert_catalog() -> dict:
    """PAINS and Brenk as two SEPARATE RDKit catalogues, so matches stay labelled."""
    from rdkit.Chem import FilterCatalog

    def build(*names):
        params = FilterCatalog.FilterCatalogParams()
        for name in names:
            params.AddCatalog(getattr(params.FilterCatalogs, name))
        return FilterCatalog.FilterCatalog(params)

    return {"PAINS": build("PAINS_A", "PAINS_B", "PAINS_C"),
            "BRENK": build("BRENK")}


# ---------------------------------------------------------------- the window
def window(*, max_mw=None, max_tpsa=None, max_clogp=None, max_rotb=None,
           max_hbd=None, min_qed=None, drop_pains=False, drop_brenk=False,
           drop_reactive=False) -> dict:
    """Build the limits mapping. A limit you do not pass is not checked.

    Deliberately not opinionated about defaults: a lead-like window is wrong
    for some targets — a vanilloid-site ligand that fails cLogP < 4 may be
    exactly the chemotype you want, since capsaicin itself sits near 3.8.
    """
    return {"mw": max_mw, "tpsa": max_tpsa, "clogp": max_clogp, "rotb": max_rotb,
            "hbd": max_hbd, "qed": min_qed, "pains": drop_pains,
            "brenk": drop_brenk, "reactive": drop_reactive}


def _verdict(row: dict, limits: dict, pains: Sequence[str], brenk: Sequence[str]) -> str:
    fails = []
    if limits.get("mw") and row["MW"] > limits["mw"]:
        fails.append(f"MW {row['MW']:.0f}")
    if limits.get("tpsa") and row["TPSA"] > limits["tpsa"]:
        fails.append(f"TPSA {row['TPSA']:.0f}")
    if limits.get("clogp") is not None and row["cLogP"] > limits["clogp"]:
        fails.append(f"cLogP {row['cLogP']:.1f}")
    if limits.get("rotb") and row["RotB"] > limits["rotb"]:
        fails.append(f"RotB {row['RotB']}")
    if limits.get("hbd") and row["HBD"] > limits["hbd"]:
        fails.append(f"HBD {row['HBD']}")
    if limits.get("qed") and row["QED"] < limits["qed"]:
        fails.append(f"QED {row['QED']:.2f}")
    if pains and limits.get("pains"):
        fails.append("PAINS:" + pains[0])
    if brenk and limits.get("brenk"):
        fails.append("Brenk:" + brenk[0])
    elif row["Brenk_class"] == "reactive" and limits.get("reactive"):
        fails.append("reactive:" + first_reactive(brenk))
    return "; ".join(fails)


# ------------------------------------------------------------- one molecule
def describe(mol, catalog: dict | None = None, limits: dict | None = None,
             affinity=None) -> dict:
    """Every column in :data:`COLUMNS` for one RDKit molecule.

    ``affinity`` overrides the SD field used for LLE. That value is normally a
    PREDICTED pK (GNINA's CNNaffinity, say), so LLE here orders compounds
    within one run and is not a number to quote.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors as rd
    from rdkit.Chem.Scaffolds import MurckoScaffold

    props = mol.GetPropsAsDict()
    if affinity is None:
        for key in AFFINITY_FIELDS:
            if props.get(key) not in (None, ""):
                affinity = props[key]
                break
    clogp = Crippen.MolLogP(mol)
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        scaffold = ""

    pains, brenk = [], []
    for label, catalogue in (catalog or {}).items():
        hits = [entry.GetDescription() for entry in catalogue.GetMatches(mol)]
        (pains if label == "PAINS" else brenk).extend(hits)

    row = {
        "ligand_id": mol.GetProp("_Name").strip() if mol.HasProp("_Name") else "",
        "SMILES": Chem.MolToSmiles(Chem.RemoveHs(mol)),
        "MW": round(Descriptors.MolWt(mol), 1),
        "cLogP": round(clogp, 2),
        "TPSA": round(rd.CalcTPSA(mol), 1),
        "HBD": rd.CalcNumHBD(mol),
        "HBA": rd.CalcNumHBA(mol),
        "RotB": rd.CalcNumRotatableBonds(mol),
        "Rings": rd.CalcNumRings(mol),
        "AromRings": rd.CalcNumAromaticRings(mol),
        "Fsp3": round(rd.CalcFractionCSP3(mol), 3),
        "HeavyAtoms": mol.GetNumHeavyAtoms(),
        "QED": round(QED.qed(mol), 3),
        "murcko_smiles": scaffold,
        "PAINS": "|".join(pains),
        "Brenk": "|".join(brenk),
        "Brenk_class": classify_brenk(brenk),
    }
    try:
        row["LLE"] = round(float(affinity) - clogp, 2) if affinity not in (None, "") else ""
    except (TypeError, ValueError):
        row["LLE"] = ""
    row["fails"] = _verdict(row, limits or {}, pains, brenk)
    return row


def describe_smiles(smiles: Iterable[str], *, limits: dict | None = None,
                    alerts: bool = True, names: Sequence[str] | None = None) -> list[dict]:
    """The same columns from SMILES rather than poses — no LLE, no 3D needed."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    catalog = alert_catalog() if alerts else None
    rows = []
    for index, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text) if text else None
        if mol is None:
            rows.append({c: "" for c in COLUMNS} | {"ligand_id": _name(names, index),
                                                    "SMILES": text or "",
                                                    "fails": "unparsable"})
            continue
        row = describe(mol, catalog, limits)
        row["ligand_id"] = _name(names, index) or row["ligand_id"] or f"mol{index + 1}"
        rows.append(row)
    return rows


def _name(names, index):
    try:
        return str(names[index])
    except (TypeError, IndexError):
        return ""


# ---------------------------------------------------------------- one SDF
def annotate_sdf(poses: str | Path, *, csv_path: str | Path | None = None,
                 out: str | Path | None = None,
                 out_rejected: str | Path | None = None,
                 limits: dict | None = None, alerts: bool = True,
                 progress=None) -> tuple[list[dict], Summary]:
    """Annotate every record of ``poses``; optionally split it by the window.

    Returns ``(rows, summary)``. The output SDFs are produced by copying the
    input text and appending SD fields, so the original coordinates, charges
    and any fields the docking program wrote survive untouched.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    catalog = alert_catalog() if alerts else None
    limits = limits or {}

    rows, verdict, summary = [], {}, Summary()
    for index, mol in enumerate(Chem.SDMolSupplier(str(poses), removeHs=False)):
        if mol is None:
            summary.unreadable += 1
            continue
        row = describe(mol, catalog, limits)
        if not row["ligand_id"]:
            row["ligand_id"] = f"mol{index + 1}"
        rows.append(row)
        verdict[row["ligand_id"]] = row
        if progress and (index + 1) % 2000 == 0:
            progress(index + 1)

    summary.total = len(rows)
    summary.pains = sum(1 for r in rows if r["PAINS"])
    summary.reactive = sum(1 for r in rows if r["Brenk_class"] == "reactive")
    summary.flagged = sum(1 for r in rows if r["Brenk_class"] == "flag")
    summary.failed = sum(1 for r in rows if r["fails"])
    summary.passed = summary.total - summary.failed
    for row in rows:
        for part in row["fails"].split("; "):
            if part:
                key = part.split()[0].split(":")[0]
                summary.reasons[key] = summary.reasons.get(key, 0) + 1
        if row["Brenk_class"] == "reactive":
            for alert in row["Brenk"].split("|"):
                if any(k in alert.lower() for k in REACTIVE):
                    summary.reactive_alerts[alert] = summary.reactive_alerts.get(alert, 0) + 1

    if csv_path:
        write_csv(rows, csv_path)
    if out or out_rejected:
        split_sdf(poses, verdict, out=out, out_rejected=out_rejected)
    return rows, summary


def write_csv(rows: Sequence[dict], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return path


def split_sdf(src: str | Path, verdict: dict, *, out=None, out_rejected=None) -> tuple[int, int]:
    """Copy records to ``out`` / ``out_rejected``, appending the property fields.

    A record whose title is not in ``verdict`` (RDKit could not read it) goes to
    the rejected file — never silently to the keep file.
    """
    extra = [c for c in COLUMNS if c != "ligand_id"]
    keep = open(out, "w", encoding="utf-8") if out else None
    drop = open(out_rejected, "w", encoding="utf-8") if out_rejected else None
    kept = dropped = 0
    try:
        with open(src, encoding="utf-8", errors="replace") as fh:
            block, title = [], None
            for line in fh:
                if title is None and line.strip():
                    title = line.strip()
                block.append(line)
                if not line.startswith("$$$$"):
                    continue
                row = verdict.get(title)
                rejected = row is None or bool(row["fails"])
                target = drop if rejected else keep
                if target is not None:
                    target.writelines(block[:-1])
                    for name in extra:
                        value = (row or {}).get(name, "")
                        if value not in (None, ""):
                            target.write(f">  <{name}>\n{value}\n\n")
                    target.write("$$$$\n")
                    if rejected:
                        dropped += 1
                    else:
                        kept += 1
                block, title = [], None
    finally:
        for handle in (keep, drop):
            if handle:
                handle.close()
    return kept, dropped
