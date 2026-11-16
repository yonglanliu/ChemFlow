"""Reading docking results off disk (pure Python — no Qt, so it is unit-testable).

Different engines leave different things behind:

* **Boltz-2 / Chai-1** co-fold the protein *with* the ligand -> ONE complex file
  (PDB / mmCIF: protein ATOM + ligand HETATM).
* **DiffDock / GNINA** only place the ligand -> a ligand-only pose (``.sdf``), with the
  receptor staying the separate ``receptor_pdb`` you supplied. DiffDock may also leave a
  multi-frame, ligand-only diffusion trajectory.

This module scans a job folder for whichever of those exist and reads their scores. It used
to also build the scene for an embedded 3Dmol.js canvas; that viewer was replaced by a live
PyMOL session (see :mod:`chemflow.viz.pymol_link`), so only the results/score half remains —
PyMOL opens the files directly and needs no scene description from us.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path


# ------------------------------------------------------------------ job folder
def _read_yaml_value(path: Path, key: str) -> str:
    """Top-level ``key: value`` from a small YAML file (stdlib-only; no nesting needed)."""
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(rf'\s*{re.escape(key)}\s*:\s*"?([^"#\n]+?)"?\s*(#.*)?$', line)
            if m:
                return m.group(1).strip()
    except OSError:
        pass
    return ""


def _job_receptor(job: Path) -> str:
    for name in ("screen.yaml", "docking.yaml"):
        v = _read_yaml_value(job / name, "receptor_pdb")
        if v:
            return v
    return ""


def _fnum(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def scan_results(job_dir: str | Path) -> list[dict]:
    """Find poses in a job folder: ``[{label, pose, receptor, trajectory, scores}]`` (best first).

    Looks (in order) at ``ranking.csv`` / ``results.csv`` / ``results/shard_*.csv`` from screens, then
    at ``predictions/`` of single dockings (Boltz/Chai ``*_model_0.pdb|cif``; DiffDock
    ``rank1*.sdf`` + ``rank1_reverseprocess.pdb``).
    """
    job = Path(job_dir).expanduser()
    receptor = _job_receptor(job)
    out: list[dict] = []

    tables = [job / "ranking.csv", job / "results.csv", *sorted((job / "results").glob("shard_*.csv"))]
    for table in tables:
        if not table.is_file():
            continue
        with table.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pose = row.get("pose") or row.get("structure") or ""
                if not pose or (row.get("status") not in (None, "", "ok")):
                    continue
                scores = {k: _fnum(v) for k, v in row.items()
                          if _fnum(v) is not None and k not in ("rank",)}
                label = str(row.get("ligand_id") or Path(pose).stem)
                if scores.get("rank") is None and row.get("rank"):
                    label = f"#{row['rank']} {label}"
                out.append({"label": label, "pose": pose, "receptor": receptor,
                            "trajectory": row.get("trajectory") or "", "scores": scores})
        if out:
            return out  # the ranking (or the first non-empty table) wins

    pred = job / "predictions"
    if pred.is_dir():
        # Boltz / Chai: one complex per prediction folder
        for cplx in sorted(list(pred.rglob("*_model_0.pdb")) + list(pred.rglob("*_model_0.cif"))
                           + list(pred.rglob("pred.model_idx_0.cif"))):
            out.append({"label": cplx.parent.name or cplx.stem, "pose": str(cplx), "receptor": "",
                        "trajectory": "", "scores": {}})
        # DiffDock: per-complex folder with ranked ligand SDFs
        for d in sorted(p for p in pred.iterdir() if p.is_dir()):
            ranked = sorted(d.glob("rank1_confidence*.sdf")) or sorted(d.glob("rank1.sdf"))
            if ranked:
                m = re.search(r"confidence(-?\d+\.?\d*)", ranked[0].name)
                traj = d / "rank1_reverseprocess.pdb"
                out.append({"label": d.name, "pose": str(ranked[0]), "receptor": receptor,
                            "trajectory": str(traj) if traj.is_file() else "",
                            "scores": {"confidence": float(m.group(1))} if m else {}})
    return out


# ------------------------------------------------------------------ scores
def diffdock_confidence_text(c: float) -> str:
    """DiffDock README guide for the TOP pose's confidence (a raw, unbounded model logit)."""
    level = "high" if c > 0 else ("moderate" if c > -1.5 else "low")
    return (f"DiffDock confidence {c:.2f} -> {level} confidence "
            "(guide: > 0 high, -1.5..0 moderate, < -1.5 low; shift down for large ligands / apo "
            "structures). It scores the POSE, not the binding affinity.")


def confidence_from_name(path: str | Path) -> float | None:
    m = re.search(r"confidence(-?\d+\.?\d*)", Path(path).name)
    return float(m.group(1)) if m else None


def json_scores(structure_path: str | Path, keys: set[str]) -> dict[str, float]:
    """Numeric scores from JSONs beside a Boltz/Chai structure (``keys`` = names to keep)."""
    start = Path(structure_path).expanduser()
    found: dict[str, float] = {}
    for d in (start.parent, start.parent.parent):
        if not d.is_dir():
            continue
        for jf in sorted(d.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                for k, v in data.items():
                    if str(k).lower() in keys and isinstance(v, (int, float)) and str(k).lower() not in found:
                        found[str(k).lower()] = float(v)
    return found
