"""Pose-aware reward for linker generation: does the linker fit the two warhead poses and pocket?

Used as a REINVENT4 ``ExternalProcess`` score during staged learning (see ``geom_scorer``).
Per generated molecule it asks two questions, cheaply enough to run on every RL step:

1. **Geometry** -- can the linker reach from warhead A's attachment atom to warhead B's *with
   the right exit directions*? The linker alone is embedded (a few dozen conformers); each is
   superimposed on four reference points taken from the poses::

       [ H1 , L1 , L2 , H2 ]   ->   [ L1ref - 1.09*u1 , L1ref , L2ref , L2ref - 1.09*u2 ]

   where ``Lk_ref = A_k + 1.5*u_k`` (A_k = attachment atom, u_k = unit vector from A_k toward
   the hydrogen that the linker replaced) and ``H_k`` is a placeholder hydrogen that stands for
   A_k in the linker fragment. The best conformer's RMSD gives ``exp(-0.5 (rmsd/sigma)^2)``;
   a linker with the wrong length OR the wrong exit direction scores low.
2. **Pocket** -- each superimposed conformer is moved into the protein frame and its heavy
   atoms are checked against protein heavy atoms (contacts closer than ``cutoff``). The pocket
   score is the clearance of the conformers that already fit the geometry.

This is a *proxy*: the linker is embedded without the warheads and the protein is rigid. It
ranks linkers; the full constrained 3D fit (``fit3d``) and strain remain the final judge on the
shortlist, and docking / MM-GBSA / FEP belong after that.

numpy only for the geometry; RDKit is imported lazily for the molecule handling.
"""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

BOND_A_L = 1.5          # A--L1 bond length used to place the first linker atom (C-C ~1.5)
BOND_X_H = 1.09         # placeholder-H to anchor distance in the linker fragment


@dataclass
class PoseRewardParams:
    """Numbers of the pose-aware reward (all editable on the page)."""

    n_confs: int = 30            # linker conformers per molecule
    sigma: float = 0.6           # A RMSD at which the geometry score falls to ~0.6
    clash_cutoff: float = 3.0    # A, linker heavy atom to protein heavy atom (same as fit3d)
    clash_scale: float = 3.0     # contacts at which clearance falls to ~0.37
    geometry_min: float = 0.3    # a conformer must fit the geometry this well to count for pocket
    seed: int = 7


# --------------------------------------------------------------------------- pure geometry


def reference_points(origin1, direction1, origin2, direction2):
    """The 4 target points ``[H1ref, L1ref, L2ref, H2ref]`` from the two attachment poses."""
    import numpy as np

    o1, u1 = np.asarray(origin1, float), np.asarray(direction1, float)
    o2, u2 = np.asarray(origin2, float), np.asarray(direction2, float)
    u1, u2 = u1 / (np.linalg.norm(u1) or 1.0), u2 / (np.linalg.norm(u2) or 1.0)
    l1, l2 = o1 + BOND_A_L * u1, o2 + BOND_A_L * u2
    return np.array([l1 - BOND_X_H * u1, l1, l2, l2 - BOND_X_H * u2])


def kabsch(moving, target):
    """Best rigid (proper-rotation) map of ``moving`` onto ``target``: ``(R, t, rmsd)``."""
    import numpy as np

    moving, target = np.asarray(moving, float), np.asarray(target, float)
    mc, tc = moving.mean(axis=0), target.mean(axis=0)
    covariance = (moving - mc).T @ (target - tc)
    u, _s, vt = np.linalg.svd(covariance)
    sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0       # never a mirror image
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    shift = tc - rotation @ mc
    moved = (rotation @ moving.T).T + shift
    rmsd = float(np.sqrt(((moved - target) ** 2).sum(axis=1).mean()))
    return rotation, shift, rmsd


def geometry_score(rmsd: float, sigma: float) -> float:
    """1 for a perfect match, ~0.6 at ``sigma``, ~0.14 at ``2*sigma``."""
    return math.exp(-0.5 * (rmsd / sigma) ** 2)


def count_contacts(points, protein_xyz, cutoff: float) -> int:
    """Number of (point, protein atom) pairs closer than ``cutoff`` Angstrom."""
    import numpy as np

    pts = np.asarray(points, float)
    prot = np.asarray(protein_xyz, float)
    if prot.size == 0 or pts.size == 0:
        return 0
    total = 0
    for start in range(0, len(prot), 4000):                       # bound memory on big proteins
        block = prot[start:start + 4000]
        d2 = ((pts[:, None, :] - block[None, :, :]) ** 2).sum(axis=2)
        total += int((d2 < cutoff * cutoff).sum())
    return total


def clearance_score(contacts: int, scale: float) -> float:
    """1 with no contacts, ~0.37 at ``scale`` contacts, falling smoothly to 0."""
    return math.exp(-max(0, contacts) / scale)


def combine(geometry: Sequence[float], clearance: Sequence[float | None], geometry_min: float) -> dict:
    """Per-molecule metrics from per-conformer scores.

    ``geometry``: best-fit score of each conformer; ``clearance``: its pocket clearance (or
    ``None`` without a protein). ``pocket`` only counts conformers that already fit the
    geometry (>= ``geometry_min``), so an ill-fitting linker cannot score well by sitting in
    empty space; ``pose`` is the best product, the single number to trust.
    """
    if not geometry:
        return {"geometry": 0.0, "pocket": 0.0, "pose": 0.0}
    best_geometry = max(geometry)
    if all(c is None for c in clearance):
        return {"geometry": best_geometry, "pocket": 1.0, "pose": best_geometry}
    fitting = [c for g, c in zip(geometry, clearance) if c is not None and g >= geometry_min]
    pose = max((g * c for g, c in zip(geometry, clearance) if c is not None), default=0.0)
    return {"geometry": best_geometry, "pocket": max(fitting, default=0.0), "pose": pose}


# --------------------------------------------------------------------------- warheads <-> file


def heads_to_file(head1, head2, protein_xyz, directory: str | Path) -> tuple[Path, Path | None]:
    """Write the two attachment poses (and the protein atoms) for the scorer subprocess."""
    from rdkit import Chem

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def pack(head):
        if not head.has_3d or head.exit_origin is None or head.exit_direction is None:
            raise ValueError(f"{head.name} needs a 3D pose for the pose-aware reward")
        props = Chem.GetDefaultPickleProperties()
        Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
        try:
            blob = base64.b64encode(head.mol.ToBinary()).decode("ascii")
        finally:
            Chem.SetDefaultPickleProperties(props)
        return {"name": head.name, "smiles": head.smiles, "attach_atom": int(head.attach_atom),
                "origin": [float(v) for v in head.exit_origin],
                "direction": [float(v) for v in head.exit_direction], "mol": blob}

    heads_path = directory / "heads.json"
    heads_path.write_text(json.dumps({"heads": [pack(head1), pack(head2)]}), encoding="utf-8")
    protein_path = None
    if protein_xyz is not None and len(protein_xyz):
        import numpy as np

        protein_path = directory / "protein_xyz.npy"
        np.save(protein_path, np.asarray(protein_xyz, dtype=float))
    return heads_path, protein_path


def heads_from_file(path: str | Path):
    """Rebuild the two ``HeadSpec`` objects written by :func:`heads_to_file`."""
    from rdkit import Chem

    from chemflow.generative.reinvent.linker.heads import HeadSpec

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    heads = []
    for item in data["heads"]:
        mol = Chem.Mol(base64.b64decode(item["mol"]))
        heads.append(HeadSpec(
            name=item["name"], smiles=item["smiles"], attach_atom=int(item["attach_atom"]),
            mol=mol, exit_origin=tuple(item["origin"]), exit_direction=tuple(item["direction"]),
            has_3d=True))
    return heads[0], heads[1]


# --------------------------------------------------------------------------- the molecule


def linker_fragment(protac, head1, head2):
    """The linker of ``protac`` with each warhead collapsed to one placeholder hydrogen.

    Returns ``(molH, {"h1", "l1", "l2", "h2"}, heavy_indices)`` or ``None`` when the warheads
    cannot be located or are bonded directly (no linker atoms).
    """
    from rdkit import Chem

    from chemflow.generative.reinvent.linker import fit3d

    chosen = fit3d._choose_matches(protac, head1, head2)
    if chosen is None:
        return None
    m1, m2 = chosen
    real1, real2 = fit3d._real_atoms(head1, m1), fit3d._real_atoms(head2, m2)

    def anchors(head, match):
        dummy = next(a.GetIdx() for a in head.mol.GetAtoms() if a.GetAtomicNum() == 0)
        attach = head.mol.GetAtomWithIdx(dummy).GetNeighbors()[0].GetIdx()
        return int(match[dummy]), int(match[attach])        # (first linker atom, attachment atom)

    l1, a1 = anchors(head1, m1)
    l2, a2 = anchors(head2, m2)
    if l1 in real1 | real2 or l2 in real1 | real2:
        return None                                          # warheads bonded directly
    rw = Chem.RWMol(protac)
    for atom in rw.GetAtoms():
        atom.SetIntProp("orig", atom.GetIdx())
    for a_idx in (a1, a2):                                   # attachment atom -> placeholder H
        atom = rw.GetAtomWithIdx(a_idx)
        atom.SetAtomicNum(1)
        atom.SetIsAromatic(False)
        atom.SetFormalCharge(0)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(0)
        for bond in atom.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
    for idx in sorted((real1 - {a1}) | (real2 - {a2}), reverse=True):
        rw.RemoveAtom(idx)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    where = {atom.GetIntProp("orig"): atom.GetIdx() for atom in mol.GetAtoms()}
    molh = Chem.AddHs(mol)                                   # appends Hs; indices preserved
    idx = {"h1": where[a1], "l1": where[l1], "l2": where[l2], "h2": where[a2]}
    heavy = [a.GetIdx() for a in molh.GetAtoms() if a.GetAtomicNum() > 1]
    return molh, idx, heavy


def score_molecule(smiles: str, head1, head2, protein_xyz, params: PoseRewardParams | None = None,
                   threads: int = 0) -> dict | None:
    """``{"geometry", "pocket", "pose"}`` for one full molecule, or ``None`` if not scoreable."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem

    p = params or PoseRewardParams()
    protac = Chem.MolFromSmiles(smiles)
    if protac is None:
        return None
    built = linker_fragment(protac, head1, head2)
    if built is None:
        return None
    molh, idx, heavy = built
    embed = AllChem.ETKDGv3()
    embed.randomSeed = p.seed
    embed.numThreads = threads
    embed.pruneRmsThresh = 0.2
    conf_ids = list(AllChem.EmbedMultipleConfs(molh, p.n_confs, embed))
    if not conf_ids:
        return {"geometry": 0.0, "pocket": 0.0, "pose": 0.0}

    target = reference_points(head1.exit_origin, head1.exit_direction,
                              head2.exit_origin, head2.exit_direction)
    keys = [idx["h1"], idx["l1"], idx["l2"], idx["h2"]]
    use_protein = protein_xyz is not None and len(protein_xyz) > 0
    geometry, clearance = [], []
    for cid in conf_ids:
        positions = np.array(molh.GetConformer(cid).GetPositions())
        rotation, shift, rmsd = kabsch(positions[keys], target)
        geometry.append(geometry_score(rmsd, p.sigma))
        if use_protein:
            moved = (rotation @ positions[heavy].T).T + shift
            clearance.append(clearance_score(
                count_contacts(moved, protein_xyz, p.clash_cutoff), p.clash_scale))
        else:
            clearance.append(None)
    return combine(geometry, clearance, p.geometry_min)


__all__ = ["PoseRewardParams", "reference_points", "kabsch", "geometry_score", "count_contacts",
           "clearance_score", "combine", "heads_to_file", "heads_from_file", "linker_fragment",
           "score_molecule"]
