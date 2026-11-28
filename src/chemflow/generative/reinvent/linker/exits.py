"""Choose where the linker leaves each warhead, conditioned on the protein.

The attachment point is not a property of the ligand alone. A position that
looks open in isolation may point straight into the receptor, and a linker that
has to leave through protein cannot be built at any length -- the 3D fit then
fails for every candidate, which reads like "the linker is too short" when the
real problem is the direction it starts in.

So each candidate atom is scored on two geometric facts, both of which need the
protein and the partner warhead in the same frame:

* **clearance** -- march along the exit ray (attachment atom -> the hydrogen the
  linker replaces) and record the closest protein atom. Below ~3 A the linker
  would have to start inside the receptor.
* **aim** -- the angle between that ray and the direction to the partner
  warhead. An exit vector pointing away from the partner forces the linker to
  wrap back around the ligand, costing bonds that the span then cannot spare.

This module only ranks geometry. It knows nothing about which positions are
synthetically reachable or tolerated by the SAR, so its output is a suggestion
to check, never a decision to accept blindly.

RDKit and numpy are imported lazily so the module can be imported without them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

#: Below this clearance (A) the exit ray runs into the receptor.
CROWDED = 3.0
#: Clearance beyond this is not better in any way that matters.
OPEN_ENOUGH = 5.0
#: How far along the exit ray to look, and how finely.
REACH = 6.0
STEP = 0.5


@dataclass
class ExitCandidate:
    """One possible attachment atom, scored against the protein and partner."""

    atom: int                           # heavy-atom index in the input numbering
    symbol: str
    n_h: int                            # hydrogens available to replace
    clearance: float | None = None      # A to the nearest protein atom along the ray
    cos_aim: float | None = None        # 1 = exit points straight at the partner
    span: float | None = None           # A from this atom to the partner anchor
    score: float = 0.0
    note: str = ""

    @property
    def crowded(self) -> bool:
        return self.clearance is not None and self.clearance < CROWDED

    @property
    def backwards(self) -> bool:
        return self.cos_aim is not None and self.cos_aim < 0.0


@dataclass
class PairSuggestion:
    """A suggested ``(atom1, atom2)`` with the reasoning kept attached."""

    atom1: int
    atom2: int
    head1: ExitCandidate
    head2: ExitCandidate
    span: float | None                  # A between the two attachment atoms
    notes: list[str]


# --------------------------------------------------------------------------
# geometry
# --------------------------------------------------------------------------

def _with_hydrogens(mol):
    """A copy carrying explicit hydrogens, leaving the input indices unchanged."""
    from rdkit import Chem

    if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        return mol
    # AddHs appends, so indices of the original atoms survive.
    return Chem.AddHs(mol, addCoords=bool(mol.GetNumConformers()))


def heavy_xyz(mol):
    """Heavy-atom coordinates as an (N, 3) array, or None without a conformer."""
    if mol is None or not mol.GetNumConformers():
        return None
    import numpy as np

    conf = mol.GetConformer()
    pts = [conf.GetAtomPosition(a.GetIdx()) for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    if not pts:
        return None
    return np.array([[p.x, p.y, p.z] for p in pts])


def _ray_clearance(origin, direction, protein_xyz, *, reach: float = REACH,
                   step: float = STEP) -> float | None:
    """Closest protein atom to any point along the exit ray.

    Mirrors :func:`fit3d.exit_clearance` so a suggestion and the clearance
    printed after the choice cannot disagree.
    """
    if protein_xyz is None or len(protein_xyz) == 0:
        return None
    import numpy as np

    protein = np.asarray(protein_xyz)
    best = float("inf")
    for k in range(1, int(reach / step) + 1):
        point = origin + direction * (k * step)
        best = min(best, float(np.min(np.linalg.norm(protein - point, axis=1))))
    return best


def exit_rays(mol, protein_xyz=None) -> dict[int, tuple[Any, Any]]:
    """``{heavy atom index: (origin, unit direction)}`` for every substitutable atom.

    When an atom carries several hydrogens the most solvent-exposed one is used
    -- the same choice :func:`heads.make_head` will make, so the ranking
    describes the head that would actually be built.
    """
    import numpy as np

    from chemflow.generative.reinvent.linker.heads import _pick_hydrogen

    work = _with_hydrogens(mol)
    if not work.GetNumConformers():
        return {}
    conf = work.GetConformer()
    rays: dict[int, tuple[Any, Any]] = {}
    for atom in work.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        hydrogens = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        if not hydrogens:
            continue
        h_idx = _pick_hydrogen(work, hydrogens, protein_xyz)
        a = conf.GetAtomPosition(atom.GetIdx())
        h = conf.GetAtomPosition(h_idx)
        origin = np.array([a.x, a.y, a.z])
        vec = np.array([h.x - a.x, h.y - a.y, h.z - a.z])
        norm = float(np.linalg.norm(vec)) or 1.0
        rays[atom.GetIdx()] = (origin, vec / norm)
    return rays


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def _score(clearance: float | None, cos_aim: float | None) -> float:
    """Combine openness and aim into one number in [0, 1].

    Multiplicative on purpose: an exit vector that is blocked is useless however
    well it is aimed, and vice versa. An unknown term (no protein, no partner,
    no 3D) is neutral rather than penalised.
    """
    open_term = 1.0 if clearance is None else min(clearance, OPEN_ENOUGH) / OPEN_ENOUGH
    aim_term = 1.0 if cos_aim is None else (cos_aim + 1.0) / 2.0
    return open_term * aim_term


def _note(cand: ExitCandidate) -> str:
    if cand.clearance is None and cand.cos_aim is None:
        return "no 3D pose: geometry unknown"
    bits = []
    if cand.crowded:
        bits.append(f"CROWDED {cand.clearance:.1f} A: the linker would leave into the protein")
    elif cand.clearance is not None:
        bits.append(f"open {cand.clearance:.1f} A")
    if cand.backwards:
        bits.append("points AWAY from the partner")
    elif cand.cos_aim is not None and cand.cos_aim > 0.5:
        bits.append("aimed at the partner")
    return "; ".join(bits)


def rank_exits(mol, *, protein_xyz=None, partner_xyz=None) -> list[ExitCandidate]:
    """Score every substitutable heavy atom, best first.

    ``partner_xyz`` is the other warhead's heavy-atom coordinates; its centroid
    is the direction the linker has to travel. Ties keep the lower atom index so
    the ordering is reproducible.
    """
    import numpy as np

    rays = exit_rays(mol, protein_xyz)
    anchor = None
    if partner_xyz is not None and len(partner_xyz):
        anchor = np.asarray(partner_xyz).mean(axis=0)

    work = _with_hydrogens(mol)
    out: list[ExitCandidate] = []
    for atom in work.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        n_h = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 1)
        if not n_h:
            continue
        cand = ExitCandidate(atom=atom.GetIdx(), symbol=atom.GetSymbol(), n_h=n_h)
        ray = rays.get(atom.GetIdx())
        if ray is not None:
            origin, direction = ray
            cand.clearance = _ray_clearance(origin, direction, protein_xyz)
            if anchor is not None:
                to_partner = anchor - origin
                dist = float(np.linalg.norm(to_partner))
                cand.span = dist
                if dist > 1e-6:
                    cand.cos_aim = float(np.dot(direction, to_partner / dist))
        cand.score = _score(cand.clearance, cand.cos_aim)
        cand.note = _note(cand)
        out.append(cand)
    out.sort(key=lambda c: (-c.score, c.atom))
    return out


def suggest_pair(mol1, mol2, *, protein_xyz=None, top: int = 6,
                 fix1: int | None = None, fix2: int | None = None) -> PairSuggestion | None:
    """Suggest an attachment atom on each head.

    Two passes, because the heads are coupled: the best atom on head 1 depends on
    where the linker is going on head 2. The first pass aims each head at the
    *centroid* of the other, which is cheap and decoupled; the second re-scores
    the ``top`` survivors of each against the other's actual candidate position.

    ``fix1`` / ``fix2`` pin an atom the caller has already chosen, so the other
    head is optimised *against that atom* rather than against a free choice --
    suggesting a partner for an attachment point the user did not pick would be
    answering a different question.

    Returns ``None`` when neither head has a substitutable atom. A suggestion
    with no 3D information is still returned (scores are then all neutral) --
    the caller should say so rather than present it as informed.
    """
    import numpy as np

    xyz1, xyz2 = heavy_xyz(mol1), heavy_xyz(mol2)
    first1 = rank_exits(mol1, protein_xyz=protein_xyz, partner_xyz=xyz2)
    first2 = rank_exits(mol2, protein_xyz=protein_xyz, partner_xyz=xyz1)
    if not first1 or not first2:
        return None

    def shortlist(ranked, fixed):
        if fixed is None:
            return ranked[:top]
        held = [c for c in ranked if c.atom == fixed]
        # A pinned atom with no free hydrogen is the caller's error; make_head
        # reports it far more clearly than we could, so carry it through rather
        # than quietly substituting a choice they did not make.
        return held or [ExitCandidate(atom=fixed, symbol="?", n_h=0,
                                      note="given by the caller; not substitutable")]

    rays1 = exit_rays(mol1, protein_xyz)
    rays2 = exit_rays(mol2, protein_xyz)
    best: tuple[float, ExitCandidate, ExitCandidate, float | None] | None = None
    for c1 in shortlist(first1, fix1):
        for c2 in shortlist(first2, fix2):
            r1, r2 = rays1.get(c1.atom), rays2.get(c2.atom)
            if r1 is None or r2 is None:          # no 3D: fall back to the first pass
                pair_score, span = c1.score * c2.score, None
            else:
                o1, d1 = r1
                o2, d2 = r2
                gap = o2 - o1
                span = float(np.linalg.norm(gap))
                if span > 1e-6:
                    unit = gap / span
                    aim1 = float(np.dot(d1, unit))
                    aim2 = float(np.dot(d2, -unit))
                else:
                    aim1 = aim2 = 1.0
                pair_score = (_score(c1.clearance, aim1) * _score(c2.clearance, aim2))
                # Every extra Angstrom of span is extra linker that has to be
                # found. A mild preference only: a shorter span is not worth a
                # blocked exit vector, so this never overturns the terms above.
                pair_score *= 1.0 / (1.0 + span / 50.0)
            if best is None or pair_score > best[0]:
                best = (pair_score, c1, c2, span)

    _, c1, c2, span = best
    notes: list[str] = []
    if span is not None:
        notes.append(f"attachment atoms are {span:.1f} A apart")
    for cand, label in ((c1, "head1"), (c2, "head2")):
        if cand.crowded:
            notes.append(f"{label} atom {cand.atom} is crowded "
                         f"({cand.clearance:.1f} A): the linker starts into the protein")
        if cand.backwards:
            notes.append(f"{label} atom {cand.atom} points away from the partner")
    if protein_xyz is None or not len(protein_xyz):
        notes.append("no protein given: clearance was not checked, "
                     "so this is ligand geometry only")
    if not (mol1.GetNumConformers() and mol2.GetNumConformers()):
        notes.append("a head has no 3D pose: the suggestion is uninformed")
    notes.append("geometry only -- check the position is synthetically reachable "
                 "and tolerated by the SAR")
    return PairSuggestion(atom1=c1.atom, atom2=c2.atom, head1=c1, head2=c2,
                          span=span, notes=notes)


# --------------------------------------------------------------------------
# presentation
# --------------------------------------------------------------------------

def format_table(candidates: Sequence[ExitCandidate], label: str, *, limit: int = 15) -> str:
    """A ranked table for the CLI; the full list when ``limit`` is 0."""
    shown = candidates if not limit else candidates[:limit]
    scored = any(c.clearance is not None or c.cos_aim is not None for c in candidates)
    head = (f"{label}: {len(candidates)} substitutable atoms, best first"
            if scored else
            f"{label}: {len(candidates)} substitutable atoms (no 3D pose: not ranked)")
    lines = [head,
             f"  {'atom':>5}  {'el':<2}  {'H':>1}  {'clear':>6}  {'aim':>5}  note"]
    for c in shown:
        clear = "   -  " if c.clearance is None else f"{c.clearance:6.2f}"
        aim = "  -  " if c.cos_aim is None else f"{c.cos_aim:5.2f}"
        lines.append(f"  {c.atom:5d}  {c.symbol:<2}  {c.n_h:1d}  {clear}  {aim}  {c.note}")
    if limit and len(candidates) > limit:
        lines.append(f"  ... {len(candidates) - limit} more (--list-atoms-all for every atom)")
    return "\n".join(lines)
