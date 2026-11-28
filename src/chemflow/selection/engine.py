"""Compound selection engine (no GUI): load, hard constraints, MPO, clustering, diversity.

The workflow behind the desktop "Compound Selection" page, kept free of Qt so it is easy to
test and to script:

1. :func:`load_table`          — SDF / CSV / TSV / SMI / Parquet -> DataFrame with ALL properties
2. :func:`apply_constraints`   — stage 1: hard "sweet spot" ranges; failures are removed
3. :func:`score_mpo`           — stage 2: weighted multi-parameter optimisation (desirability)
4. :func:`cluster_and_embed`   — Butina clusters + t-SNE map (RDKit / scikit-learn, optional)
5. :func:`diversity_pick`      — best-scoring compound(s) per cluster for a diverse final list

Desirability: each property is mapped to 0..1 by a trapezoid ``(a, b, c, d)``. The score is 0
at or beyond the outer points ``a`` / ``d`` and 1 between the inner points ``b`` / ``c``,
linear in between. "Higher is better" is ``(a, b, inf, inf)``; "lower is better" is
``(-inf, -inf, c, d)``; a target window uses all four. A missing value scores 0 (it cannot
be shown to meet the goal). The MPO is the weight-averaged desirability, 0..1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

ID_COL = "ID"
SMILES_COL = "SMILES"
MOLBLOCK_ATTR = "molblocks"          # DataFrame.attrs key: {id: molblock} from an SDF

_SMILES_NAMES = ("smiles", "smi", "canonical_smiles", "isomeric_smiles", "cxsmiles")
_ID_NAMES = ("id", "name", "title", "compound_id", "compound", "mol_id", "molid", "zinc_id",
             "ligand_id", "ligand")

SHAPES = ("higher", "lower", "range")


# --------------------------------------------------------------------------- loading


def _pick_column(columns: Sequence[str], names: Iterable[str]) -> str | None:
    lowered = {str(c).lower(): c for c in columns}
    for name in names:
        if name in lowered:
            return lowered[name]
    return None


def _unique_ids(ids: Sequence[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for raw in ids:
        base = str(raw).strip() or "lig"
        if base in seen:
            seen[base] += 1
            out.append(f"{base}_{seen[base]}")
        else:
            seen[base] = 1
            out.append(base)
    return out


def parse_value(text):
    """SDF data values are text; turn numbers into int/float, keep everything else as str."""
    if text is None:
        return None
    s = str(text).strip()
    if s == "":
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def load_sdf(path: Path) -> pd.DataFrame:
    """SDF -> one row per molecule with every data field. 3D blocks go in ``attrs``.

    Fields are read by name straight from the SD tags (not via RDKit's type guessing), so
    nothing is dropped; a field that is a number in some records becomes a numeric column.
    """
    from rdkit import Chem

    rows, ids, blocks = [], [], {}
    supplier = Chem.SDMolSupplier(str(path), removeHs=False)
    skipped = 0
    for i, mol in enumerate(supplier, start=1):
        if mol is None:
            skipped += 1
            continue
        title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
        ids.append(title or f"lig{i}")
        props = {name: parse_value(mol.GetProp(name))
                 for name in mol.GetPropNames(includePrivate=False, includeComputed=False)}
        stripped = Chem.RemoveHs(mol)
        props[SMILES_COL] = Chem.MolToSmiles(stripped)
        rows.append((props, Chem.MolToMolBlock(mol)))
    ids = _unique_ids(ids)
    frame = pd.DataFrame([r[0] for r in rows])
    frame.insert(0, ID_COL, ids)
    frame.attrs[MOLBLOCK_ATTR] = {ids[i]: rows[i][1] for i in range(len(rows))}
    frame.attrs["skipped_records"] = skipped
    return _move_front(frame)


def load_table(path: str | Path) -> pd.DataFrame:
    """Load a compound file. Always returns ``ID`` and ``SMILES`` columns plus all others.

    Numeric-looking columns are converted to numbers so they can be filtered and scored.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".gz":
        suffix = Path(path.stem).suffix.lower()

    if suffix == ".sdf":
        frame = load_sdf(path)
    else:
        if suffix in (".csv",):
            frame = pd.read_csv(path)
        elif suffix in (".tsv", ".tab"):
            frame = pd.read_csv(path, sep="\t")
        elif suffix in (".parquet", ".pq"):
            frame = pd.read_parquet(path)
        elif suffix in (".smi", ".txt", ".cxsmiles"):
            frame = pd.read_csv(path, sep=None, engine="python", header=None,
                                names=[SMILES_COL, ID_COL], usecols=[0, 1]) \
                if _smi_two_columns(path) else \
                pd.read_csv(path, sep=None, engine="python", header=None, names=[SMILES_COL])
        elif suffix in (".xlsx", ".xls"):
            frame = pd.read_excel(path)
        else:
            raise ValueError(f"unsupported file type {suffix!r}: use .sdf .csv .tsv .smi .parquet")
        smiles_col = _pick_column(frame.columns, _SMILES_NAMES)
        if smiles_col is None:
            raise ValueError(f"no SMILES column found (looked for {list(_SMILES_NAMES)}); "
                             f"columns are: {list(frame.columns)[:15]}")
        if smiles_col != SMILES_COL:
            frame = frame.rename(columns={smiles_col: SMILES_COL})
        id_col = _pick_column([c for c in frame.columns if c != SMILES_COL], _ID_NAMES)
        if id_col is None:
            frame.insert(0, ID_COL, [f"lig{i}" for i in range(1, len(frame) + 1)])
        elif id_col != ID_COL:
            frame = frame.rename(columns={id_col: ID_COL})
        frame[ID_COL] = _unique_ids(frame[ID_COL].astype(str).tolist())
        frame = frame.dropna(subset=[SMILES_COL]).reset_index(drop=True)
        frame = _move_front(frame)

    for col in frame.columns:
        if col in (ID_COL, SMILES_COL) or frame[col].dtype != object:
            continue
        converted = pd.to_numeric(frame[col], errors="coerce")
        if converted.notna().sum() >= max(1, int(0.9 * frame[col].notna().sum())):
            frame[col] = converted
    return frame.reset_index(drop=True)


def _smi_two_columns(path: Path) -> bool:
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip() and not line.startswith("#"):
                return len(line.replace("\t", " ").split()) >= 2
    return False


def _move_front(frame: pd.DataFrame) -> pd.DataFrame:
    front = [c for c in (ID_COL, SMILES_COL) if c in frame.columns]
    attrs = dict(frame.attrs)
    out = frame[front + [c for c in frame.columns if c not in front]]
    out.attrs.update(attrs)
    return out


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    """Columns usable as constraints / objectives (numeric with at least one value)."""
    return [c for c in frame.columns
            if c not in (ID_COL, SMILES_COL)
            and pd.api.types.is_numeric_dtype(frame[c])
            and not pd.api.types.is_bool_dtype(frame[c])
            and frame[c].notna().any()]


# --------------------------------------------------------------------------- stage 1


@dataclass
class Constraint:
    """Hard range on one property. ``None`` leaves that side open. Bounds are inclusive."""

    column: str
    minimum: float | None = None
    maximum: float | None = None
    enabled: bool = True

    def mask(self, frame: pd.DataFrame) -> pd.Series:
        if self.column not in frame.columns:
            raise KeyError(f"constraint column not found: {self.column}")
        values = pd.to_numeric(frame[self.column], errors="coerce")
        ok = values.notna()                      # a missing value cannot satisfy a range
        if self.minimum is not None:
            ok &= values >= self.minimum
        if self.maximum is not None:
            ok &= values <= self.maximum
        return ok


def apply_constraints(frame: pd.DataFrame, constraints: Sequence[Constraint]):
    """Stage 1. Returns ``(passed_frame, report)``.

    ``report`` has one row per active constraint: how many compounds it rejects on its own
    and how many are left after applying it in order, so you can see which limit bites.
    """
    keep = pd.Series(True, index=frame.index)
    report = []
    for con in constraints:
        if not con.enabled:
            continue
        ok = con.mask(frame)
        report.append({"property": con.column, "minimum": con.minimum, "maximum": con.maximum,
                       "fails_alone": int((~ok).sum()),
                       "remaining": int((keep & ok).sum())})
        keep &= ok
    passed = frame[keep].copy()
    passed.attrs.update(frame.attrs)
    return passed, pd.DataFrame(report, columns=["property", "minimum", "maximum",
                                                 "fails_alone", "remaining"])


# --------------------------------------------------------------------------- stage 2


@dataclass
class Objective:
    """One MPO term: trapezoid desirability on ``column`` times ``weight``."""

    column: str
    shape: str = "higher"            # higher | lower | range
    a: float = -math.inf             # score 0 at/below a
    b: float = -math.inf             # score 1 from b
    c: float = math.inf              # score 1 up to c
    d: float = math.inf              # score 0 at/above d
    weight: float = 1.0
    enabled: bool = True

    @classmethod
    def higher(cls, column, low, high, weight=1.0):
        """0 at <= low, 1 at >= high."""
        return cls(column, "higher", a=low, b=high, weight=weight)

    @classmethod
    def lower(cls, column, low, high, weight=1.0):
        """1 at <= low, 0 at >= high."""
        return cls(column, "lower", c=low, d=high, weight=weight)

    @classmethod
    def window(cls, column, a, b, c, d, weight=1.0):
        """0 below a, ramps to 1 at b, 1 until c, ramps to 0 at d."""
        return cls(column, "range", a=a, b=b, c=c, d=d, weight=weight)

    def validate(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"{self.column}: shape must be one of {SHAPES}")
        if self.weight < 0:
            raise ValueError(f"{self.column}: weight must be >= 0")
        pts = [self.a, self.b, self.c, self.d]
        if any(math.isnan(p) for p in pts):
            raise ValueError(f"{self.column}: a/b/c/d must be numbers")
        if not (self.a <= self.b <= self.c <= self.d):
            raise ValueError(f"{self.column}: need a <= b <= c <= d "
                             f"(got {self.a}, {self.b}, {self.c}, {self.d})")

    def desirability(self, values) -> np.ndarray:
        """Vectorised 0..1 desirability; NaN input gives 0."""
        self.validate()
        x = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
        out = np.zeros_like(x, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            rise = np.where(self.b > self.a, (x - self.a) / (self.b - self.a),
                            (x >= self.b).astype(float))
            fall = np.where(self.d > self.c, (self.d - x) / (self.d - self.c),
                            (x <= self.c).astype(float))
        up = np.clip(np.where(np.isfinite(self.a), rise, 1.0), 0.0, 1.0)
        down = np.clip(np.where(np.isfinite(self.d), fall, 1.0), 0.0, 1.0)
        out = np.minimum(up, down)
        out[np.isnan(x)] = 0.0
        return out


def score_mpo(frame: pd.DataFrame, objectives: Sequence[Objective],
              score_col: str = "MPO") -> pd.DataFrame:
    """Stage 2. Adds ``d_<property>`` (0..1) per objective and the weighted ``MPO`` (0..1),
    sorted best first with a 1-based ``Rank``. The input frame is not modified."""
    active = [o for o in objectives if o.enabled and o.weight > 0]
    if not active:
        raise ValueError("add at least one objective with a weight above 0")
    out = frame.copy()
    out.attrs.update(frame.attrs)
    total = sum(o.weight for o in active)
    mpo = np.zeros(len(out), dtype=float)
    for obj in active:
        if obj.column not in out.columns:
            raise KeyError(f"objective column not found: {obj.column}")
        d = obj.desirability(out[obj.column])
        out[f"d_{obj.column}"] = d
        mpo += obj.weight * d
    out[score_col] = mpo / total
    out = out.sort_values(score_col, ascending=False, kind="mergesort")
    out.insert(0, "Rank", np.arange(1, len(out) + 1))
    out.attrs.update(frame.attrs)
    return out


# --------------------------------------------------------------------------- clustering


def cluster_and_embed(smiles: Sequence[str], *, cutoff: float = 0.6, radius: int = 2,
                      n_bits: int = 2048, perplexity: float = 30.0, seed: int = 42):
    """Butina clusters (Tanimoto distance ``cutoff``) and a 2D t-SNE map.

    Returns ``(labels, xy)``; labels are 0-based, cluster 0 is the largest. Needs RDKit and
    scikit-learn. Invalid SMILES get their own singleton cluster and the map centre.
    """
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.ML.Cluster import Butina
    from sklearn.manifold import TSNE

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps, valid = [], []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fps.append(gen.GetFingerprint(mol))
            valid.append(i)
    n_all, n = len(smiles), len(fps)
    labels = np.full(n_all, -1, dtype=int)
    xy = np.zeros((n_all, 2), dtype=float)
    if n == 0:
        raise ValueError("no valid SMILES to cluster")
    if n == 1:
        labels[valid[0]] = 0
    else:
        sim = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            sim[i] = DataStructs.BulkTanimotoSimilarity(fps[i], fps)
        dist = 1.0 - sim
        flat = dist[np.tril_indices(n, k=-1)].tolist()
        clusters = Butina.ClusterData(flat, n, cutoff, isDistData=True)
        for cid, members in enumerate(sorted(clusters, key=len, reverse=True)):
            for m in members:
                labels[valid[m]] = cid
        if n >= 5:
            perp = max(2.0, min(perplexity, (n - 1) / 3.0))
            coords = TSNE(n_components=2, metric="precomputed", perplexity=perp, init="random",
                          random_state=seed, learning_rate="auto").fit_transform(dist)
        else:
            coords = np.column_stack([np.arange(n, dtype=float), np.zeros(n)])
        for k, i in enumerate(valid):
            xy[i] = coords[k]
    next_label = int(labels.max()) + 1
    for i in range(n_all):                       # invalid SMILES -> singleton clusters
        if labels[i] < 0:
            labels[i] = next_label
            next_label += 1
    return labels, xy


# --------------------------------------------------------------------------- diversity


def diversity_pick(ranked: pd.DataFrame, n: int, *, cluster_col: str = "Cluster",
                   per_cluster: int = 1) -> pd.DataFrame:
    """Pick up to ``n`` compounds, at most ``per_cluster`` from any one cluster.

    ``ranked`` must already be best-first (as :func:`score_mpo` returns). Compounds are taken
    in rank order, so each cluster contributes its best members; if there are fewer clusters
    than ``n`` allows, the limit is relaxed in extra rounds so the list is still filled.
    """
    if cluster_col not in ranked.columns:
        raise KeyError(f"{cluster_col!r} column missing - run clustering first")
    if n <= 0 or per_cluster <= 0:
        raise ValueError("n and per_cluster must be positive")
    chosen: list[int] = []
    counts: dict[object, int] = {}
    limit = per_cluster
    positions = list(range(len(ranked)))
    taken = set()
    while len(chosen) < min(n, len(ranked)):
        progressed = False
        for pos in positions:
            if len(chosen) >= n:
                break
            if pos in taken:
                continue
            cl = ranked.iloc[pos][cluster_col]
            if counts.get(cl, 0) < limit:
                chosen.append(pos)
                taken.add(pos)
                counts[cl] = counts.get(cl, 0) + 1
                progressed = True
        if not progressed:
            limit += per_cluster               # relax: every cluster is at its cap
    out = ranked.iloc[chosen].copy()
    out.attrs.update(ranked.attrs)
    return out


# --------------------------------------------------------------------------- ADMET


def predict_admet(smiles: Sequence[str], properties: Sequence[str] = ("LOGD", "SOLUBILITY",
                  "THERMODYNAMIC_SOLUBILITY"), *, device: str = "auto", domain: bool = False,
                  mc_samples: int = 0, batch_size: int = 256) -> pd.DataFrame:
    """LogD / kinetic LogS / thermodynamic LogS from ChemFlow's bundled physchem models.

    Same models as the ADMET page. Returns a frame aligned with ``smiles`` (no SMILES column).
    """
    from chemflow.desktop.physchem_model import PhysChemModel, bundled_physchem_checkpoints

    paths = bundled_physchem_checkpoints()
    wanted = {k: v for k, v in paths.items() if k in {p.upper() for p in properties}}
    if not wanted:
        raise ValueError(f"unknown ADMET properties: {list(properties)}")
    missing = [str(p) for p in wanted.values() if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"bundled physchem checkpoint(s) missing: {missing}")
    model = PhysChemModel(wanted, device=None if device == "auto" else device,
                          applicability_domain=domain)
    frame = model.predict_frame(list(smiles), properties=list(wanted), batch_size=batch_size,
                                mc_dropout_samples=mc_samples)
    return frame.drop(columns=["SMILES"])


RDKIT_COLUMNS = ("MW", "cLogP", "TPSA", "HBD", "HBA", "RotBonds", "Rings", "AromRings",
                 "HeavyAtoms", "Fsp3", "Charge", "StereoCenters", "QED")


def rdkit_properties(smiles: Sequence[str]) -> pd.DataFrame:
    """Properties calculated with RDKit from the structure: MW, Crippen cLogP, TPSA, H-bond
    donors / acceptors, rotatable bonds, ring counts, heavy atoms, Fsp3, formal charge,
    stereocentres and QED. Aligned with ``smiles``; an unparsable SMILES gives NaN."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, QED, rdMolDescriptors as rd

    rows = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            rows.append([np.nan] * len(RDKIT_COLUMNS))
            continue
        try:
            qed = QED.qed(mol)
        except Exception:
            qed = np.nan
        rows.append([
            Descriptors.MolWt(mol), Crippen.MolLogP(mol), rd.CalcTPSA(mol),
            rd.CalcNumHBD(mol), rd.CalcNumHBA(mol), rd.CalcNumRotatableBonds(mol),
            rd.CalcNumRings(mol), rd.CalcNumAromaticRings(mol), mol.GetNumHeavyAtoms(),
            rd.CalcFractionCSP3(mol), Chem.GetFormalCharge(mol),
            len(Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)),
            qed])
    return pd.DataFrame(rows, columns=list(RDKIT_COLUMNS))


ALERT_COLUMNS = ("PAINS", "Brenk", "Brenk_class", "murcko_smiles")


def substructure_alerts(smiles: Sequence[str]) -> pd.DataFrame:
    """PAINS and Brenk matches, kept apart, plus the Bemis-Murcko scaffold.

    ``Brenk_class`` is ``reactive`` for groups that threaten the measurement
    (acid halides, aldehydes, Michael acceptors, epoxides, quinones, thiols)
    and ``flag`` for developability notes such as aniline or nitro, which are
    worth recording and not worth removing at the hit stage. See
    :mod:`chemflow.selection.properties` for the reasoning and the full list.
    Aligned with ``smiles``; an unparsable SMILES gives empty strings."""
    from chemflow.selection import properties as prop

    rows = prop.describe_smiles(smiles, alerts=True)
    return pd.DataFrame([{c: r.get(c, "") for c in ALERT_COLUMNS} for r in rows],
                        columns=list(ALERT_COLUMNS))


def torsion_strain(frame: pd.DataFrame, *, backend: str = "mmff",
                   mayachemtools: str | None = None,
                   total_cutoff: float | None = None,
                   max_cutoff: float | None = None,
                   n_confs: int = 0,
                   mode: str = "TotalOrMaxSingleEnergy",
                   id_col: str = ID_COL) -> pd.DataFrame:
    """``strain_total`` / ``strain_max_torsion`` / ``strain_pass`` per row.

    Strain is a property of the CONFORMER, so this only means anything when the
    table came from an SDF of docked poses — the molblocks are written back out
    and handed to MayaChemTools. A table loaded from a CSV of SMILES gets a 2D
    depiction instead, and the numbers would describe that depiction, so the
    caller is warned rather than quietly given nonsense.
    """
    import tempfile

    from chemflow.selection import strain as strain_mod

    work = Path(tempfile.mkdtemp(prefix="cf_strain_"))
    poses = work / "poses.sdf"
    write_sdf(frame, poses, id_col=id_col)
    result = strain_mod.compute_strain(
        poses, backend=backend, mayachemtools=mayachemtools,
        total_cutoff=(strain_mod.DEFAULT_TOTAL if total_cutoff is None else total_cutoff),
        max_cutoff=(strain_mod.DEFAULT_MAX_SINGLE if max_cutoff is None else max_cutoff),
        n_confs=n_confs, mode=mode, workdir=work)
    columns = [c for c in (strain_mod.TOTAL_COL, strain_mod.MAX_COL,
                           strain_mod.LOCAL_COL, strain_mod.GLOBAL_COL,
                           "rot_bonds", "strain_limit")
               if any(c in row for row in result.values())]
    rows = []
    for ident in frame[id_col].astype(str):
        hit = result.get(ident, {})
        row = {c: hit.get(c) for c in columns}
        verdict = hit.get("pass")
        row["strain_pass"] = None if verdict is None else int(bool(verdict))
        rows.append(row)
    return pd.DataFrame(rows, index=frame.index)


def has_poses(frame: pd.DataFrame) -> bool:
    """True when the table carries real 3D blocks (it came from an SDF)."""
    return bool(frame.attrs.get(MOLBLOCK_ATTR))


def add_columns(frame: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """Append ``extra`` (aligned by position) to ``frame``, replacing same-named columns."""
    if len(extra) != len(frame):
        raise ValueError("extra columns are not aligned with the table")
    out = frame.copy()
    out.attrs.update(frame.attrs)
    for col in extra.columns:
        out[col] = extra[col].to_numpy()
    return out


# --------------------------------------------------------------------------- export


def write_sdf(frame: pd.DataFrame, path: str | Path, *, id_col: str = ID_COL) -> int:
    """Write the rows to an SDF with all columns as properties. Uses the original 3D block
    when the table came from an SDF, else a 2D depiction from the SMILES. Returns count."""
    from rdkit import Chem

    blocks = frame.attrs.get(MOLBLOCK_ATTR, {})
    n = 0
    with Chem.SDWriter(str(path)) as writer:
        for _, row in frame.iterrows():
            ident = str(row[id_col])
            block = blocks.get(ident)
            mol = Chem.MolFromMolBlock(block, removeHs=False) if block else None
            if mol is None:
                mol = Chem.MolFromSmiles(str(row.get(SMILES_COL, "")))
            if mol is None:
                continue
            mol.SetProp("_Name", ident)
            for col, val in row.items():
                if col == id_col or val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                mol.SetProp(str(col), str(val))
            writer.write(mol)
            n += 1
    return n


def pose_molblock(frame: pd.DataFrame, ident: str) -> str | None:
    """3D mol block for a compound if the table came from an SDF, else ``None``."""
    return frame.attrs.get(MOLBLOCK_ATTR, {}).get(str(ident))
