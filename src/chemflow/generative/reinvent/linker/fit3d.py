"""Optional 3D pocket-fit check for generated PROTACs.

Both ligands ("heads") sit at known poses in a common coordinate frame (for
example a ternary-complex model). For each candidate we keep the warhead atoms
fixed at those poses, build conformers of the whole PROTAC around them with
RDKit's constrained distance geometry, relax the linker with the warheads held
in place, and report:

* whether any conformer reproduces both poses at all (a linker that is too short
  or too rigid cannot),
* steric clashes between the linker and the protein heavy atoms,
* an approximate strain energy (MMFF energy of the best constrained conformer
  minus the lowest energy found for the free molecule).

This is a quick filter to remove poor linkers, not a binding or degradation
prediction. If the two heads are NOT in a common frame (two separate crystal
structures) the full check is impossible; :func:`exit_clearance` still tells you
whether each exit vector points into open space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from chemflow.generative.reinvent.linker.heads import HeadSpec
from chemflow.generative.reinvent.linker.results import LinkerCandidate

_WATER = {"HOH", "WAT", "H2O", "TIP", "TIP3", "SOL"}

# How the conformers that get tested against the warhead poses are produced.
# The names mirror Schrodinger's degrader-sampling menu so the choice is familiar:
PROTOCOL_ETKDG = "etkdg"              # ~ CONFGEN_RDKIT: distance geometry, warheads pinned
PROTOCOL_MCMM = "mcmm"                # ~ MCMM: Monte Carlo over linker torsions + minimisation
PROTOCOL_CCD = "ccd"                  # anchored closure: both ligands fixed, linker closes the gap
PROTOCOL_PRESAMPLED = "presampled"    # ~ Presampled: you supply the conformers
PROTOCOLS = (PROTOCOL_ETKDG, PROTOCOL_MCMM, PROTOCOL_CCD, PROTOCOL_PRESAMPLED)

#: Protocols whose conformers are built directly in the protein's frame, with
#: ligand 1 already placed exactly. Re-superimposing them would undo that and
#: report a flattering best-fit RMSD instead of the error that is really there.
IN_FRAME_PROTOCOLS = (PROTOCOL_CCD, PROTOCOL_MCMM)

#: Cyclic coordinate descent: passes over the linker's torsions per closure attempt,
#: and the improvement below which a pass is considered to have converged.


def direct_pose_rmsd(positions, coord_map: dict) -> float:
    """RMSD to the reference positions as they stand -- no superposition.

    For a conformer already built in the protein's frame this is the real error.
    A best-fit RMSD would quietly rotate the molecule to flatter itself, which is
    exactly the behaviour that made both ligands drift off their pockets.
    """
    import numpy as np

    idx = list(coord_map)
    target = np.array([[coord_map[i].x, coord_map[i].y, coord_map[i].z] for i in idx])
    return float(np.sqrt(((np.asarray(positions)[idx] - target) ** 2).sum(axis=1).mean()))


#: Cyclic coordinate descent: passes over the linker's torsions per closure attempt,
#: and the improvement below which a pass is considered to have converged.
CCD_PASSES = 40
CCD_CONVERGED = 1e-3
#: Closure attempts before deciding a molecule is not worth the rest of its budget,
#: and how far outside tolerance the best of them has to be to call it hopeless.
CCD_PROBE_ATTEMPTS = 10
CCD_HOPELESS_FACTOR = 3.0


def give_up_early(attempts: int, closed: int, best_rmsd: float, tolerance: float,
                  probe: int = CCD_PROBE_ATTEMPTS) -> bool:
    """Whether to abandon this molecule and move on to the next one.

    A linker that is simply too short fails every closure by a wide margin, and
    spending the full budget on it only delays the molecules that might work.
    But "no closure yet" alone is not enough: a linker that keeps landing just
    outside tolerance is one lucky start away from succeeding, so the margin has
    to be large before we stop.

    ``probe`` at or above the total budget disables the early stop, which is what
    you want while establishing whether a protocol works at all.
    """
    if closed or attempts < max(1, int(probe)):
        return False
    return best_rmsd > CCD_HOPELESS_FACTOR * max(tolerance, 1e-6)

#: Metropolis temperature for MCMM, in kcal/mol: roughly how much of an energy
#: rise is worth tolerating to get out of a local minimum.
MC_TEMPERATURE = 2.0
#: Two minima count as the same unless they differ by more than one of these:
#: energy in kcal/mol, or linker heavy-atom RMSD in Angstrom.
MC_UNIQUE_ENERGY = 0.5
MC_UNIQUE_RMSD = 0.5
#: Stop hoarding conformers once this many have reached the poses.
MC_MAX_KEPT = 50


@dataclass
class FitContext:
    head1: HeadSpec
    head2: HeadSpec
    protein_xyz: Any = None           # (N, 3) numpy array of protein heavy atoms, or None
    same_frame: bool = True           # False: heads come from separate structures
    n_confs: int = 60                 # conformers per PROTAC (some are rejected, see _align_to_pose)
    n_reference_confs: int = 20
    clash_cutoff: float = 3.0         # Angstrom, linker heavy atom to protein heavy atom
    pose_tolerance: float = 0.75      # Angstrom RMSD allowed when matching the ligand poses
    seed: int = 7
    n_threads: int = 0                # RDKit embedding threads; 0 = every core on the machine
    embed_attempts: int = 0           # EmbedMultipleConfs maxAttempts; 0 = RDKit's own default
    protocol: str = PROTOCOL_ETKDG    # one of PROTOCOLS
    warheads: str = "fixed"           # "fixed": exact input poses; "superimposed": best compromise
    conformers: Any = None            # presampled: {canonical SMILES: [RDKit mols with a conformer]}
    ccd_probe: int = CCD_PROBE_ATTEMPTS  # ccd: closures before abandoning a hopeless molecule
    mc_steps: int = 200               # mcmm: Monte Carlo steps per molecule
    mc_temperature: float = MC_TEMPERATURE   # mcmm: Metropolis temperature, kcal/mol


@dataclass
class FitResult:
    ok: bool | None                   # True fits, False does not, None could not be evaluated
    reason: str = ""
    n_embedded: int = 0
    clashes: int | None = None
    min_dist: float | None = None
    strain: float | None = None
    exit_gap: float | None = None     # distance between the two exit atoms in the pose frame
    pose_rmsd: float | None = None    # how well the warheads landed on their poses, in A
    molblock: str | None = None       # best 3D pose of the whole PROTAC
    status: str | None = None         # overrides the status derived from ok/n_embedded
    attempts: int | None = None       # sampling attempts made (the yield's denominator)


# ---------------------------------------------------------------------------
# Protein coordinates (pure Python + numpy)
# ---------------------------------------------------------------------------

def read_pdb_heavy_atoms(paths: str | Path | Sequence[str | Path], *, include_hetatm: bool = False):
    """Heavy-atom coordinates of the protein(s) as an ``(N, 3)`` numpy array.

    Only ``ATOM`` records are read by default, so ligands stored as ``HETATM``
    do not register as clashes with their own linker. Waters and hydrogens are
    always skipped.
    """
    import numpy as np

    if isinstance(paths, (str, Path)):
        paths = [paths]
    coords: list[tuple[float, float, float]] = []
    for path in paths:
        path = Path(path).expanduser()
        if path.suffix.lower() in (".cif", ".mmcif"):
            from chemflow.generative.reinvent.linker.cif_io import cif_to_pdb_text

            handle_lines = cif_to_pdb_text(path).splitlines()
        else:
            handle_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in handle_lines:
            record = line[:6].strip()
            if record != "ATOM" and not (include_hetatm and record == "HETATM"):
                continue
            if line[17:20].strip().upper() in _WATER:
                continue
            element = line[76:78].strip().upper() if len(line) >= 78 else ""
            if not element:
                element = "".join(ch for ch in line[12:16].strip() if ch.isalpha())[:1].upper()
            if element in ("H", "D"):
                continue
            try:
                coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
            except ValueError:
                continue
    return np.array(coords, dtype=float).reshape(-1, 3)


# ---------------------------------------------------------------------------
# Exit-vector clearance (works even when the heads are in different frames)
# ---------------------------------------------------------------------------

def exit_clearance(head: HeadSpec, protein_xyz, *, reach: float = 6.0, step: float = 0.5) -> float | None:
    """Smallest distance from protein atoms to points along the exit vector.

    Samples the ray leaving the attachment atom out to ``reach`` Angstrom. Small
    values (below ~3 A) mean the linker would have to leave straight into the
    protein.
    """
    if head.exit_origin is None or head.exit_direction is None or protein_xyz is None or len(protein_xyz) == 0:
        return None
    import numpy as np

    origin = np.array(head.exit_origin)
    direction = np.array(head.exit_direction)
    best = float("inf")
    for k in range(1, int(reach / step) + 1):
        point = origin + direction * (k * step)
        best = min(best, float(np.min(np.linalg.norm(np.asarray(protein_xyz) - point, axis=1))))
    return best


# ---------------------------------------------------------------------------
# Constrained 3D fit
# ---------------------------------------------------------------------------

def _head_matches(protac, head: HeadSpec, limit: int = 50):
    # The head molecule keeps its '*' as a wildcard: it must match the first linker
    # atom. Build a query where dummy atoms explicitly match any atom; fall back to
    # the raw molecule if the adjustment is unavailable.
    from rdkit import Chem

    queries = []
    try:
        params = Chem.AdjustQueryParameters.NoAdjustments()
        params.makeDummiesQueries = True
        queries.append(Chem.AdjustQueryProperties(Chem.Mol(head.mol), params))
    except Exception:
        pass
    queries.append(head.mol)
    for query in queries:
        matches = protac.GetSubstructMatches(query, uniquify=False, useChirality=False, maxMatches=limit)
        if matches:
            return matches
    return ()


def _fixed_coordinates(head: HeadSpec, match: Sequence[int]):
    """Map protac atom index -> pose coordinate for every non-dummy head atom."""
    from rdkit.Geometry import Point3D

    conf = head.mol.GetConformer()
    mapping = {}
    for query_idx, protac_idx in enumerate(match):
        if head.mol.GetAtomWithIdx(query_idx).GetAtomicNum() == 0:
            continue                                   # attachment atom is free
        pos = conf.GetAtomPosition(query_idx)
        mapping[int(protac_idx)] = Point3D(pos.x, pos.y, pos.z)
    return mapping


def _real_atoms(head: HeadSpec, match: Sequence[int]) -> set[int]:
    """PROTAC atoms matched to real (non-dummy) head atoms."""
    return {a for q, a in enumerate(match)
            if head.mol.GetAtomWithIdx(q).GetAtomicNum() != 0}


def _choose_matches(protac, head1: HeadSpec, head2: HeadSpec):
    """First pair of head matches that do not share atoms, or ``None``."""
    matches1, matches2 = _head_matches(protac, head1), _head_matches(protac, head2)
    for m1 in matches1:
        real1 = _real_atoms(head1, m1)
        for m2 in matches2:
            if not (real1 & _real_atoms(head2, m2)):
                return m1, m2
    return None


def _kabsch(moving, target):
    """Rotation and shift that best map ``moving`` onto ``target`` (both (N, 3))."""
    import numpy as np

    moving_c, target_c = moving.mean(axis=0), target.mean(axis=0)
    covariance = (moving - moving_c).T @ (target - target_c)
    u, _s, vt = np.linalg.svd(covariance)
    sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0      # proper rotation only
    rotation = vt.T @ np.diag([1.0, 1.0, sign]) @ u.T
    shift = target_c - rotation @ moving_c
    return rotation, shift


def _align_to_pose(molh, conf_ids: Iterable[int], coord_map: dict,
                   tolerance: float) -> tuple[list[int], int | None, float]:
    """Move EVERY conformer into the pose frame; report which ones actually match.

    RDKit's ``coordMap`` only constrains the *distances* between the pinned atoms, so a
    conformer comes out in an arbitrary frame (and possibly as the mirror image). Each is
    rigidly superimposed on its pose coordinates — which is what puts the molecule in the
    protein's frame, so it can be looked at in the pocket.

    The transform is applied to all of them, not only the ones within ``tolerance``: a
    near-miss is still worth seeing in place, and a molecule written out in an arbitrary
    frame looks like a pose while being meaningless. Conformers that pass are additionally
    snapped exactly onto the pose.

    Returns ``(within_tolerance, best_conformer_id, best_rmsd)``.
    """
    import numpy as np
    from rdkit.Geometry import Point3D

    indices = list(coord_map.keys())
    target = np.array([[coord_map[i].x, coord_map[i].y, coord_map[i].z] for i in indices])
    kept: list[int] = []
    best_cid, best_rmsd = None, float("inf")
    for cid in conf_ids:
        conf = molh.GetConformer(cid)
        positions = np.array(conf.GetPositions())
        rotation, shift = _kabsch(positions[indices], target)
        moved = (rotation @ positions.T).T + shift
        rmsd = float(np.sqrt(((moved[indices] - target) ** 2).sum(axis=1).mean()))
        passes = rmsd <= tolerance
        if passes:
            moved[indices] = target            # exact only when it genuinely matches
        for atom_idx in range(moved.shape[0]):
            x, y, z = (float(v) for v in moved[atom_idx])
            conf.SetAtomPosition(atom_idx, Point3D(x, y, z))
        if rmsd < best_rmsd:
            best_cid, best_rmsd = cid, rmsd
        if passes:
            kept.append(cid)
    return kept, best_cid, best_rmsd


def _optimize_confs(molh, conf_ids: Iterable[int], fixed: Sequence[int], *,
                    minimize: bool = True):
    """Energy of each conformer, minimised in place first unless ``minimize`` is off."""
    from rdkit.Chem import AllChem

    props = AllChem.MMFFGetMoleculeProperties(molh)
    energies: dict[int, float] = {}
    for cid in conf_ids:
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(molh, props, confId=cid)
        else:
            ff = AllChem.UFFGetMoleculeForceField(molh, confId=cid)
        if ff is None:
            continue
        for idx in fixed:
            ff.AddFixedPoint(int(idx))
        if minimize:
            # Same convergence standard as the pinned structure: strain is a
            # difference of two energies, so one of them being half-relaxed
            # poisons it.
            for _ in range(MIN_ROUNDS_FULL):
                if ff.Minimize(maxIts=MIN_ITS_FULL) == 0:
                    break
        energies[cid] = float(ff.CalcEnergy())
    return energies


def _free_minimum_energy(protac, n_confs: int, seed: int, n_threads: int = 0) -> float | None:
    """Lowest force-field energy found for the unconstrained molecule."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    ref = Chem.AddHs(protac)
    cids = list(AllChem.EmbedMultipleConfs(ref, numConfs=n_confs, randomSeed=seed,
                                           numThreads=n_threads))
    if not cids:
        return None
    energies = _optimize_confs(ref, cids, [])
    return min(energies.values()) if energies else None


def evaluate_fit(protac_smiles: str, ctx: FitContext, linker_length: int | None = None) -> FitResult:
    """Run the constrained 3D fit for one complete PROTAC.

    ``linker_length`` (bonds, optional) enables a cheap geometric pre-check: a linker whose
    longest possible reach is shorter than the distance between the two attachment atoms
    cannot connect the poses, so it is rejected with that exact reason instead of after 60
    failed embedding attempts.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    head1, head2 = ctx.head1, ctx.head2
    gap = None
    if head1.exit_origin and head2.exit_origin:
        gap = math.dist(head1.exit_origin, head2.exit_origin)

    if not ctx.same_frame:
        return FitResult(None, "heads are in different coordinate frames; a ternary-complex "
                              "model is needed for the 3D fit", exit_gap=None)
    if not (head1.has_3d and head2.has_3d):
        return FitResult(None, "both heads need 3D coordinates for the 3D fit", exit_gap=gap)

    protac = Chem.MolFromSmiles(protac_smiles)
    if protac is None:
        return FitResult(None, "invalid PROTAC SMILES", exit_gap=gap)

    if linker_length is not None and gap is not None and gap > max_reach(linker_length):
        return reach_failure(gap, linker_length)
    chosen = _choose_matches(protac, head1, head2)
    if chosen is None:
        return FitResult(None, "could not locate both heads inside the generated molecule", exit_gap=gap)
    map1 = _fixed_coordinates(head1, chosen[0])
    map2 = _fixed_coordinates(head2, chosen[1])
    coord_map = {**map1, **map2}

    molh = Chem.AddHs(protac)                          # heavy-atom indices are preserved
    protocol = (ctx.protocol or PROTOCOL_ETKDG).lower()
    attempts: int | None = None
    gap_txt = f" Exit-point distance in your poses: {gap:.1f} A." if gap is not None else ""
    if protocol == PROTOCOL_PRESAMPLED:
        conf_ids = _presampled_conformers(molh, protac, ctx)
        if not conf_ids:
            # Not a fit failure: we were asked to use supplied conformers and there
            # are none for this molecule. Saying "no pose" would blame the geometry.
            return FitResult(None, "no supplied conformer matches this molecule "
                                   "(--sampling presampled). Check the conformer file covers "
                                   "every molecule you are fitting.", exit_gap=gap)
    elif protocol == PROTOCOL_MCMM:
        conf_ids = _mcmm_conformers(molh, map1, map2, coord_map, ctx)
    elif protocol == PROTOCOL_CCD:
        conf_ids, attempts = _ccd_conformers(molh, map1, map2, coord_map, ctx)
    else:
        conf_ids, pinned = _embed_constrained(molh, map1, map2, ctx)
    if not conf_ids:
        return _no_conformer_result(molh, coord_map, ctx, gap, gap_txt)

    embedded = len(conf_ids)
    all_ids = list(conf_ids)
    strict = (ctx.warheads or WARHEADS_FIXED) == WARHEADS_FIXED
    if protocol in IN_FRAME_PROTOCOLS:
        # These built the conformer in the protein's frame with ligand 1 placed
        # exactly. Superimposing again would rotate it off its pocket to split
        # the error with ligand 2 -- the very thing the protocol exists to avoid.
        best_cid, best_rmsd = None, float("inf")
        for cid in all_ids:
            rmsd = direct_pose_rmsd(molh.GetConformer(cid).GetPositions(), coord_map)
            if rmsd < best_rmsd:
                best_cid, best_rmsd = cid, rmsd
        conf_ids = [cid for cid in all_ids
                    if direct_pose_rmsd(molh.GetConformer(cid).GetPositions(),
                                        coord_map) <= ctx.pose_tolerance]
    else:
        conf_ids, best_cid, best_rmsd = _align_to_pose(molh, conf_ids, coord_map,
                                                       ctx.pose_tolerance)
    if strict and not conf_ids:
        # In fixed mode the tolerance is a reported number, not a gate: the
        # warheads are going onto their poses regardless, and the strain that
        # produces is a better verdict than discarding the conformer. Carry the
        # whole set forward and let the scoring below decide.
        conf_ids = all_ids
    if not conf_ids:
        # Not a match — but the best conformer has been moved into the protein's frame, so it
        # is still worth writing out and looking at. An arbitrary-frame structure would not be.
        block = Chem.MolToMolBlock(molh, confId=best_cid) if best_cid is not None else None
        return FitResult(
            False,
            f"{embedded} conformer(s) built but none reproduced both warhead poses within "
            f"{ctx.pose_tolerance} A (best {best_rmsd:.2f} A). The pose written is that best "
            f"conformer, placed in the protein frame but NOT a valid fit.{gap_txt}",
            n_embedded=0, exit_gap=gap, molblock=block, pose_rmsd=best_rmsd,
            status=STATUS_NEAR_MISS if block else STATUS_NO_POSE)

    fixed = list(coord_map.keys())
    if (ctx.warheads or WARHEADS_FIXED) == WARHEADS_FIXED:
        # Both warheads land on their input coordinates exactly, and the linker
        # absorbs the difference. `best_rmsd` above is kept as the quality signal:
        # it says how close the sampled conformer got BEFORE being pinned, which
        # is the number that tells you whether the linker really reaches.
        energies = pin_warheads(molh, conf_ids, coord_map)
    else:
        # Presampled geometry is the user's answer, not our starting point:
        # re-minimising it would quietly replace the conformers they asked us to score.
        energies = _optimize_confs(molh, conf_ids, fixed,
                                   minimize=protocol != PROTOCOL_PRESAMPLED)
    if not energies:
        if strict:
            return FitResult(
                False,
                f"the warheads were put on their input poses but the force field could not "
                f"evaluate the result for any of {len(conf_ids)} conformer(s) — the linker "
                f"cannot bridge them without atoms colliding (closest conformer reached "
                f"{best_rmsd:.2f} A on its own).{gap_txt}",
                n_embedded=0, exit_gap=gap, pose_rmsd=best_rmsd, status=STATUS_NO_POSE)
        return FitResult(None, "force-field setup failed", n_embedded=len(conf_ids), exit_gap=gap)

    import numpy as np

    linker_atoms = [a.GetIdx() for a in molh.GetAtoms()
                    if a.GetAtomicNum() > 1 and a.GetIdx() not in coord_map]
    protein = ctx.protein_xyz if ctx.protein_xyz is not None and len(ctx.protein_xyz) else None

    scored = []
    for cid, energy in energies.items():
        clashes, min_dist = 0, None
        if protein is not None and linker_atoms:
            positions = molh.GetConformer(cid).GetPositions()[linker_atoms]
            dists = np.linalg.norm(positions[:, None, :] - np.asarray(protein)[None, :, :], axis=2)
            clashes = int((dists < ctx.clash_cutoff).sum())
            min_dist = float(dists.min())
        scored.append((clashes, energy, cid, min_dist))
    scored.sort(key=lambda row: (row[0], row[1]))
    clashes, energy, best_cid, min_dist = scored[0]

    free_min = _free_minimum_energy(protac, ctx.n_reference_confs, ctx.seed, ctx.n_threads)
    strain = max(0.0, energy - free_min) if free_min is not None else None

    reached = best_rmsd <= ctx.pose_tolerance
    notes = []
    if clashes:
        notes.append(f"{clashes} linker-protein contacts closer than {ctx.clash_cutoff} A")
    if strict and not reached:
        # The warheads are exactly on their poses because we put them there, not
        # because the linker got them there. Say so, or the structure looks like
        # a clean fit when the strain is the only thing recording the stretch.
        notes.append(f"warheads pinned to their input poses, but the closest conformer "
                     f"only reached {best_rmsd:.2f} A on its own: the linker is being "
                     f"stretched to close the gap — judge this one on strain")

    return FitResult(
        ok=bool(clashes == 0 and (reached or not strict)),
        reason="; ".join(notes),
        n_embedded=len(conf_ids),
        clashes=clashes if protein is not None else None,
        min_dist=min_dist,
        strain=strain,
        exit_gap=gap,
        pose_rmsd=best_rmsd,
        attempts=attempts,
        molblock=Chem.MolToMolBlock(molh, confId=best_cid),
        status=(STATUS_NEAR_MISS if strict and not reached else None),
    )


STATUS_CLEAR = "clash-free"
STATUS_CLASH = "clashes"
STATUS_NO_POSE = "no pose"
STATUS_NEAR_MISS = "near miss"        # placed in frame, warheads outside tolerance
STATUS_UNCONSTRAINED = "unconstrained"  # free conformer superimposed; not a fit at all
STATUS_ERROR = "not evaluated"
STATUS_SKIPPED = "not fitted"

#: Statuses whose coordinates exist but must not be mistaken for a fit.
STATUS_NOT_A_FIT = (STATUS_NEAR_MISS, STATUS_UNCONSTRAINED)

# A chain of n bonds cannot reach further than n * (its longest bond). C-C is 1.54 A and
# C-S 1.82 A; 1.6 A plus a 1 A allowance for pose tolerance is a safe hard upper bound for the
# C/N/O linkers LinkInvent produces, so exceeding it is proof, not a guess.
HARD_REACH_PER_BOND = 1.6
REACH_ALLOWANCE = 1.0


def max_reach(linker_length: int) -> float:
    """Longest possible distance (A) between the two attachment atoms for this linker.

    ``linker_length`` counts bonds between the two linker atoms that carry the attachment
    points; the path between the attachment atoms has two more bonds.
    """
    return (int(linker_length) + 2) * HARD_REACH_PER_BOND + REACH_ALLOWANCE


def reach_failure(gap: float, linker_length: int) -> "FitResult":
    """The 'no pose' result for a linker that provably cannot span ``gap`` Angstrom."""
    return FitResult(
        False,
        f"linker too short: {linker_length + 2} bonds reach at most "
        f"{max_reach(linker_length):.1f} A but your attachment atoms are {gap:.1f} A apart "
        "(pick atoms closer together, or use a longer linker window).",
        n_embedded=0, exit_gap=gap)


def _spread_anchors(mapping: dict, k: int) -> dict:
    """``k`` well-separated atoms from one warhead's pose map (greedy farthest-point).

    A few spread-out anchors fix a rigid warhead's position and orientation just as well as
    pinning all of it, and leave the embedder room to work.
    """
    items = list(mapping.items())
    if len(items) <= k:
        return dict(items)

    def dist2(a, b):
        return (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2

    chosen = [items[0]]
    remaining = items[1:]
    while len(chosen) < k and remaining:
        far = max(remaining, key=lambda it: min(dist2(it[1], c[1]) for c in chosen))
        remaining.remove(far)
        chosen.append(far)
    return dict(chosen)


def _embed_attempt(molh, coord_map: dict, ctx: "FitContext") -> list[int]:
    try:
        from rdkit.Chem import AllChem

        return list(AllChem.EmbedMultipleConfs(
            molh, numConfs=ctx.n_confs, coordMap=coord_map, randomSeed=ctx.seed,
            useRandomCoords=True, clearConfs=True, numThreads=ctx.n_threads,
            maxAttempts=ctx.embed_attempts,
            useExpTorsionAnglePrefs=True, useBasicKnowledge=True,
            # Rapamycin-style warheads are macrocyclic; without ring torsion knowledge the
            # embedding of a macrocycle usually fails outright.
            useMacrocycleTorsions=True,
            # An over-constrained distance matrix otherwise aborts before a single attempt.
            ignoreSmoothingFailures=True,
        ))
    except Exception:
        return []


#: The phrase that identifies an embedder failure. Shared with the summary in
#: designer.py: matching on prose written in two places drifts apart silently,
#: and misreading "too short" as "embedding failed" sends you to fix the wrong thing.
EMBED_FAILURE_NOTE = "could not build any 3D conformer"


# ---------------------------------------------------------------------------
# Presampled: conformers generated elsewhere (MacroModel, OMEGA, CREST, MD)
# ---------------------------------------------------------------------------

def read_conformers(path: str | Path) -> dict[str, list]:
    """Group an SDF of 3D structures by canonical SMILES.

    One file can hold conformers of many molecules in any order, which is what
    comes out of a conformer generator run over a whole set. The canonical SMILES
    is the join key, so the file does not have to agree with us about names or
    atom ordering.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        # Checked before importing RDKit: a wrong path is the common mistake and
        # should say so plainly, not fail on an unrelated missing dependency.
        raise FileNotFoundError(f"conformer file not found: {path}")
    from rdkit import Chem

    out: dict[str, list] = {}
    for mol in Chem.SDMolSupplier(str(path), removeHs=False):
        if mol is None or not mol.GetNumConformers():
            continue
        key = Chem.MolToSmiles(Chem.RemoveHs(Chem.Mol(mol)))
        out.setdefault(key, []).append(mol)
    return out


def _presampled_conformers(molh, protac, ctx: "FitContext") -> list[int]:
    """Copy the user's conformers onto ``molh``, renumbered to our atom order.

    The supplied file will not share our atom ordering, so each conformer is
    matched onto the molecule as a substructure and renumbered. A conformer that
    cannot be matched is skipped rather than placed wrongly: a silently
    mis-ordered conformer would give a plausible-looking but meaningless pose.
    """
    from rdkit import Chem

    supplied = (ctx.conformers or {}).get(Chem.MolToSmiles(protac)) or []
    added: list[int] = []
    for mol in supplied:
        try:
            probe = Chem.RemoveHs(Chem.Mol(mol))
            match = probe.GetSubstructMatch(protac)
            if not match or len(match) != protac.GetNumAtoms():
                continue
            # RenumberAtoms takes, for each new index, the old index that moves
            # there -- which is exactly the match, since match[i] is the probe
            # atom playing the role of our atom i.
            renum = Chem.RenumberAtoms(probe, list(match))
            with_h = Chem.AddHs(renum, addCoords=True)
            if with_h.GetNumAtoms() != molh.GetNumAtoms():
                continue
            added.append(molh.AddConformer(Chem.Conformer(with_h.GetConformer()),
                                           assignId=True))
        except Exception:
            continue
    return added


# ---------------------------------------------------------------------------
# MCMM: Monte Carlo over the linker's torsions
# ---------------------------------------------------------------------------

def mc_accept(delta: float, temperature: float, roll: float) -> bool:
    """Metropolis: always take an improvement, sometimes take a step backwards.

    Accepting the occasional worse geometry is the whole point -- a linker that
    has to thread past a loop usually gets worse before it gets better, and a
    greedy search stops at the first fold that nearly works.
    """
    if delta <= 0:
        return True
    if temperature <= 0:
        return False
    return roll < math.exp(-delta / temperature)


def rotatable_linker_torsions(molh, fixed: set[int]) -> list[tuple[int, int, int, int]]:
    """Dihedrals ``(a, b, c, d)`` whose rotation moves the linker, not a warhead.

    A bond with both ends inside a warhead is skipped: turning it would distort
    the very geometry we are trying to reproduce. Ring bonds and terminal bonds
    are skipped because rotating them changes nothing useful.
    """
    from rdkit import Chem

    out: list[tuple[int, int, int, int]] = []
    for bond in molh.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        b, c = bond.GetBeginAtom(), bond.GetEndAtom()
        if b.GetAtomicNum() == 1 or c.GetAtomicNum() == 1:
            continue
        if b.GetIdx() in fixed and c.GetIdx() in fixed:
            continue
        nb = [n.GetIdx() for n in b.GetNeighbors()
              if n.GetIdx() != c.GetIdx() and n.GetAtomicNum() > 1]
        nc = [n.GetIdx() for n in c.GetNeighbors()
              if n.GetIdx() != b.GetIdx() and n.GetAtomicNum() > 1]
        if nb and nc:
            out.append((nb[0], b.GetIdx(), c.GetIdx(), nc[0]))
    return out


def _pose_rmsd_of(positions, coord_map: dict) -> float:
    """Warhead RMSD of these coordinates after optimal superposition."""
    import numpy as np

    idx = list(coord_map)
    target = np.array([[coord_map[i].x, coord_map[i].y, coord_map[i].z] for i in idx])
    rotation, shift = _kabsch(positions[idx], target)
    moved = (rotation @ positions[idx].T).T + shift
    return float(np.sqrt(((moved - target) ** 2).sum(axis=1).mean()))


#: Minimisation budget. A Monte Carlo step only needs a quick relax, but a
#: structure whose warheads were just snapped onto their poses starts far from
#: any minimum: stopping early there leaves a half-relaxed geometry whose energy
#: is meaningless, and the strain reported from it is pure artefact.
MIN_ITS_QUICK = 200
MIN_ITS_FULL = 2000
MIN_ROUNDS_FULL = 10


def _minimize_one(molh, cid: int, props, fixed: Sequence[int], *,
                  max_its: int = MIN_ITS_QUICK, rounds: int = 1) -> float:
    """Minimise one conformer with ``fixed`` atoms held, and return its energy.

    ``Minimize`` returns 0 when it converged and 1 when it ran out of steps, so
    for the full budget we keep calling it until it says it is done. Reporting
    the energy of a structure that never converged is how a perfectly ordinary
    pose ends up with a four-figure strain.
    """
    from rdkit.Chem import AllChem

    ff = (AllChem.MMFFGetMoleculeForceField(molh, props, confId=cid) if props is not None
          else AllChem.UFFGetMoleculeForceField(molh, confId=cid))
    if ff is None:
        return float("inf")
    for idx in fixed:
        ff.AddFixedPoint(int(idx))
    for _ in range(max(1, int(rounds))):
        if ff.Minimize(maxIts=max_its) == 0:
            break
    return float(ff.CalcEnergy())


def is_new_minimum(energy: float, coords, found, *,
                   energy_window: float = MC_UNIQUE_ENERGY,
                   rmsd_window: float = MC_UNIQUE_RMSD) -> bool:
    """Whether this minimum differs from every one already found.

    The "multiple minimum" in MCMM is this test: without it the walk re-finds the
    same handful of basins and reports them as a diverse ensemble. Two structures
    are the same minimum only if they are close in BOTH energy and geometry --
    equal energies are common between genuinely different shapes.

    ``coords`` are linker heavy atoms only, already in a common frame (ligand 1
    is fixed), so no superposition is needed or wanted: two conformers that
    differ by a rigid move of the linker are different answers here.
    """
    import numpy as np

    current = np.asarray(coords, dtype=float)
    for other_energy, other in found:
        if abs(energy - other_energy) > energy_window:
            continue
        other = np.asarray(other, dtype=float)
        if other.shape != current.shape:
            continue
        rmsd = float(np.sqrt(((current - other) ** 2).sum(axis=1).mean()))
        if rmsd <= rmsd_window:
            return False
    return True


def _mcmm_conformers(molh, map1: dict, map2: dict, coord_map: dict,
                     ctx: "FitContext") -> list[int]:
    """MCMM with a closure constraint: perturb the linker, re-close it, keep minima.

    Plain Monte Carlo cannot solve this. Both ligands are fixed in space, so the
    molecule is effectively a macrocycle, and random torsion changes scatter the
    far end over tens of Angstrom -- the walk almost never lands on the second
    pose by chance. MacroModel's MCMM handles macrocycles by breaking a closure
    bond, perturbing freely, and discarding samples that fail to reconnect.

    This does the same thing: perturb, then re-close onto ligand 2 with CCD, and
    reject the move outright if the closure fails. That makes every accepted
    structure geometrically valid by construction, which frees the Metropolis
    test to do its real job -- accepting on ENERGY, so the walk explores minima
    rather than chasing a distance.
    """
    import random

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    torsions = rotatable_linker_torsions(molh, set(coord_map))
    if not torsions or not map2:
        return []
    try:
        seeds = list(AllChem.EmbedMultipleConfs(
            molh, numConfs=1, randomSeed=ctx.seed, numThreads=ctx.n_threads,
            useRandomCoords=True, ignoreSmoothingFailures=True))
    except Exception:
        seeds = []
    if not seeds:
        return []

    idx1 = list(map1)
    target1 = np.array([[map1[i].x, map1[i].y, map1[i].z] for i in idx1])
    linker_atoms = [a.GetIdx() for a in molh.GetAtoms()
                    if a.GetAtomicNum() > 1 and a.GetIdx() not in coord_map]
    movable = [(b, c, atoms_beyond_bond(molh, b, c)) for _a, b, c, _d in torsions]
    movable = [(b, c, moving) for b, c, moving in movable if not set(idx1) & set(moving)]
    if not movable:
        return []

    props = AllChem.MMFFGetMoleculeProperties(molh)
    rng = random.Random(ctx.seed)

    def anchor(positions):
        """Put ligand 1 exactly on its pose; the molecule rides along."""
        rotation, shift = _kabsch(positions[idx1], target1)
        out = (rotation @ positions.T).T + shift
        out[idx1] = target1
        return out

    def write(positions) -> int:
        conf = Chem.Conformer(molh.GetNumAtoms())
        for i in range(positions.shape[0]):
            conf.SetAtomPosition(i, Point3D(*(float(v) for v in positions[i])))
        return molh.AddConformer(conf, assignId=True)

    # A closed starting structure, or there is nothing to walk away from.
    current = anchor(np.array(molh.GetConformer(seeds[0]).GetPositions()))
    if close_linker(current, molh, torsions, map2, hold=idx1) > ctx.pose_tolerance:
        for b, c, moving in movable:              # one randomised retry
            _rotate_about(current, moving, current[b], current[c] - current[b],
                          rng.uniform(-math.pi, math.pi))
        current = anchor(current)
        if close_linker(current, molh, torsions, map2, hold=idx1) > ctx.pose_tolerance:
            return []                              # cannot close at all: not a fit

    cid = write(current)
    current_energy = _minimize_one(molh, cid, props, list(coord_map))
    current = np.array(molh.GetConformer(cid).GetPositions())
    found: list[tuple[float, Any]] = [(current_energy, current[linker_atoms].copy())]
    kept = [cid]

    for _step in range(max(0, int(ctx.mc_steps))):
        trial = current.copy()
        for _ in range(rng.randint(1, 3)):
            b, c, moving = rng.choice(movable)
            _rotate_about(trial, moving, trial[b], trial[c] - trial[b],
                          rng.uniform(-math.pi, math.pi))
        trial = anchor(trial)
        if close_linker(trial, molh, torsions, map2, hold=idx1) > ctx.pose_tolerance:
            continue                               # failed closure: reject, as MCMM does
        cid = write(trial)
        energy = _minimize_one(molh, cid, props, list(coord_map))
        if not math.isfinite(energy):
            molh.RemoveConformer(cid)
            continue
        trial = np.array(molh.GetConformer(cid).GetPositions())
        if mc_accept(energy - current_energy, ctx.mc_temperature, rng.random()):
            current, current_energy = trial, energy
            if (len(kept) < MC_MAX_KEPT
                    and is_new_minimum(energy, trial[linker_atoms], found)):
                found.append((energy, trial[linker_atoms].copy()))
                kept.append(cid)
                continue
        molh.RemoveConformer(cid)                  # a duplicate or a rejected move
    return kept


WARHEADS_FIXED = "fixed"
WARHEADS_SUPERIMPOSED = "superimposed"


def pin_warheads(molh, conf_ids: Iterable[int], coord_map: dict,
                 props=None) -> dict[int, float]:
    """Put both warheads on their input coordinates exactly, and relax the linker.

    A single rigid superposition over both warheads at once cannot satisfy either
    of them: it finds the least-squares compromise and splits the error, so both
    halves drift off poses that were individually correct. When the two poses are
    experimental facts -- an allosteric and an orthosteric ligand each solved in
    its own site -- that compromise is the wrong answer to the wrong question.

    So instead the warhead atoms are *set* to their reference coordinates and held
    there as fixed points while the force field relaxes everything else. Whatever
    the linker cannot absorb shows up as strain, which is the honest signal: a
    linker that cannot span the gap produces a distorted, high-energy structure
    rather than two subtly misplaced warheads.

    Returns ``{conformer id: energy}``, skipping conformers the force field could
    not handle after the snap.
    """
    from rdkit.Chem import AllChem

    if props is None:
        props = AllChem.MMFFGetMoleculeProperties(molh)
    fixed = list(coord_map)
    energies: dict[int, float] = {}
    for cid in conf_ids:
        conf = molh.GetConformer(cid)
        before = list(conf.GetPositions())
        for idx, point in coord_map.items():
            conf.SetAtomPosition(idx, point)
        # Full budget: this conformer was just displaced onto the poses, so it
        # starts nowhere near a minimum and a quick relax would leave it there.
        energy = _minimize_one(molh, cid, props, fixed,
                               max_its=MIN_ITS_FULL, rounds=MIN_ROUNDS_FULL)
        if not math.isfinite(energy):
            # The snap produced geometry the force field cannot evaluate (usually
            # atoms on top of each other). Put the conformer back rather than
            # leave a mangled structure that still looks like a pose.
            from rdkit.Geometry import Point3D

            for i, position in enumerate(before):
                conf.SetAtomPosition(i, Point3D(float(position[0]), float(position[1]),
                                                float(position[2])))
            continue
        # Minimisation holds fixed points, but re-assert them so the written
        # coordinates are the user's poses to the last decimal.
        for idx, point in coord_map.items():
            conf.SetAtomPosition(idx, point)
        energies[cid] = energy
    return energies


# ---------------------------------------------------------------------------
# CCD: close the linker with both ligands held rigid
# ---------------------------------------------------------------------------

def atoms_beyond_bond(molh, b: int, c: int) -> list[int]:
    """Atoms reachable from ``c`` without crossing the ``b-c`` bond.

    Rotating about that bond moves exactly this set, so it is what tells us
    whether a given torsion can bring warhead 2 anywhere at all.
    """
    seen = {b, c}
    stack = [c]
    out = [c]
    while stack:
        current = stack.pop()
        for neighbour in molh.GetAtomWithIdx(current).GetNeighbors():
            idx = neighbour.GetIdx()
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
                stack.append(idx)
    return out


def ccd_angle(moving, goals, origin, axis) -> float:
    """The rotation about ``axis`` that best moves ``moving`` onto ``goals``.

    Cyclic coordinate descent (Canutescu & Dunbrack 2003). Each atom, as the bond
    turns, travels a circle around the axis; the angle that minimises the summed
    squared distance to the goals has a closed form, so no search is needed and
    one pass over the torsions already makes real progress.
    """
    import numpy as np

    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9:
        return 0.0
    axis = axis / norm
    origin = np.asarray(origin, dtype=float)

    num = den = 0.0
    for point, goal in zip(np.asarray(moving, dtype=float), np.asarray(goals, dtype=float)):
        rel = point - origin
        along = float(np.dot(rel, axis))
        centre = origin + along * axis          # the atom's circle is centred here
        radial = point - centre
        rho = float(np.linalg.norm(radial))
        if rho < 1e-9:
            continue                            # sits on the axis: rotation cannot move it
        r_hat = radial / rho
        s_hat = np.cross(axis, r_hat)
        to_goal = goal - centre
        num += rho * float(np.dot(to_goal, s_hat))
        den += rho * float(np.dot(to_goal, r_hat))
    if abs(num) < 1e-12 and abs(den) < 1e-12:
        return 0.0
    return math.atan2(num, den)


def _rotate_about(positions, indices, origin, axis, angle) -> None:
    """Rotate ``indices`` of the ``(N, 3)`` array in place (Rodrigues)."""
    import numpy as np

    axis = np.asarray(axis, dtype=float)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-9 or abs(angle) < 1e-12:
        return
    axis = axis / norm
    origin = np.asarray(origin, dtype=float)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    rel = positions[indices] - origin
    positions[indices] = (origin + rel * cos_a
                          + np.cross(axis, rel) * sin_a
                          + np.outer(rel @ axis, axis) * (1.0 - cos_a))


def close_linker(positions, molh, torsions, targets: dict, *, hold=(),
                 passes: int = CCD_PASSES) -> float:
    """Drive warhead 2 onto its reference by turning linker torsions only.

    ``positions`` is modified in place. ``hold`` names atoms that must not move --
    ligand 1, whose pose is a fact. Without that guard a side-branch bond can
    have BOTH ligands in its moving component: rotating it swings ligand 1 off
    its pocket, and because only ligand 2's error is measured, nothing notices.

    Returns the final RMSD of the target atoms, so the caller can tell a closure
    from a failure.
    """
    import numpy as np

    goal_idx = list(targets)
    goals = np.array([[targets[i].x, targets[i].y, targets[i].z] for i in goal_idx])
    held = set(hold)

    def rmsd() -> float:
        return float(np.sqrt(((positions[goal_idx] - goals) ** 2).sum(axis=1).mean()))

    # A torsion is usable only if it moves all of warhead 2 and none of ligand 1.
    usable = []
    for a, b, c, d in torsions:
        moving = atoms_beyond_bond(molh, b, c)
        moving_set = set(moving)
        if set(goal_idx) <= moving_set and not (held & moving_set):
            usable.append((b, c, moving))
    if not usable:
        return rmsd()

    previous = rmsd()
    for _ in range(max(1, int(passes))):
        for b, c, moving in usable:
            angle = ccd_angle(positions[goal_idx], goals, positions[b],
                              positions[c] - positions[b])
            _rotate_about(positions, moving, positions[b], positions[c] - positions[b], angle)
        current = rmsd()
        if previous - current < CCD_CONVERGED:
            break                                # no longer improving
        previous = current
    return rmsd()


def _ccd_conformers(molh, map1: dict, map2: dict, coord_map: dict,
                    ctx: "FitContext") -> tuple[list[int], int]:
    """Sample linker conformations with BOTH ligands held at their input poses.

    This is the loop-closure problem, not a conformer-generation problem. Both
    anchors are experimental facts; the only unknown is the chain between them.
    So: place warhead 1 exactly, randomise the linker's torsions to get a fresh
    starting shape, then close onto warhead 2 with cyclic coordinate descent.
    Each successful closure is a genuinely different linker conformation with
    both ligands exactly where they belong.
    """
    import random

    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    try:
        seeds = list(AllChem.EmbedMultipleConfs(
            molh, numConfs=1, randomSeed=ctx.seed, numThreads=ctx.n_threads,
            useRandomCoords=True, ignoreSmoothingFailures=True))
    except Exception:
        seeds = []
    if not seeds:
        return []

    torsions = rotatable_linker_torsions(molh, set(coord_map))
    if not torsions:
        return []

    base = np.array(molh.GetConformer(seeds[0]).GetPositions())
    rng = random.Random(ctx.seed)
    want = max(1, int(ctx.n_confs))
    kept: list[int] = []
    best_id, best_rmsd = None, float("inf")

    tried = 0
    for attempt in range(want):
        if give_up_early(attempt, len(kept), best_rmsd, ctx.pose_tolerance,
                         ctx.ccd_probe):
            # Too short, too rigid, or aimed the wrong way: whatever the reason,
            # the remaining budget is better spent on the next molecule. The best
            # attempt so far is still returned, so there is something to look at.
            break
        tried += 1
        positions = base.copy()
        # A fresh random shape each time, or every closure converges to the same
        # answer and the "sample" is one conformation repeated.
        for a, b, c, d in torsions:
            moving = atoms_beyond_bond(molh, b, c)
            if set(map1) & set(moving):
                continue                      # would move warhead 1
            _rotate_about(positions, moving, positions[b], positions[c] - positions[b],
                          rng.uniform(-math.pi, math.pi))
        # Put warhead 1 exactly on its pose; the whole molecule rides along.
        idx1 = list(map1)
        target1 = np.array([[map1[i].x, map1[i].y, map1[i].z] for i in idx1])
        rotation, shift = _kabsch(positions[idx1], target1)
        positions = (rotation @ positions.T).T + shift
        positions[idx1] = target1

        rmsd = close_linker(positions, molh, torsions, map2, hold=idx1)

        conf = Chem.Conformer(molh.GetNumAtoms())
        for i in range(positions.shape[0]):
            conf.SetAtomPosition(i, Point3D(*(float(v) for v in positions[i])))
        cid = molh.AddConformer(conf, assignId=True)
        if rmsd <= ctx.pose_tolerance:
            kept.append(cid)
        if rmsd < best_rmsd:
            best_rmsd, best_id = rmsd, cid
    # Returning the best near-miss rather than nothing keeps the promise that a
    # run always produces something to look at. The attempt count comes back too:
    # closures alone are half a yield, and the denominator is not --n-confs when
    # the molecule was abandoned early.
    return kept or ([best_id] if best_id is not None else []), tried


def _free_fallback(molh, coord_map: dict, ctx: "FitContext") -> tuple[str | None, float | None, int]:
    """Last resort: embed with nothing pinned, then superimpose on the warheads.

    When the constrained embedder returns nothing there is no pose, and a run that
    answers "no pose" with no file at all leaves you nothing to look at -- which is
    the state this whole stage exists to get you out of.

    An unconstrained conformer is still a real molecule. Superimposing its warhead
    atoms onto their reference positions puts it in the PROTEIN's frame, so it can
    be opened on the receptor and measured. It is not a fit and must never be
    presented as one: the warhead RMSD comes back with it so the gap is visible.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    try:
        cids = list(AllChem.EmbedMultipleConfs(
            molh, numConfs=max(8, ctx.n_confs // 8), randomSeed=ctx.seed,
            numThreads=ctx.n_threads, useRandomCoords=True,
            ignoreSmoothingFailures=True))
    except Exception:
        return None, None, 0
    if not cids:
        return None, None, 0
    # A tolerance of 0 keeps nothing, which is the point: we want the transform
    # applied and the best conformer named, not a pass/fail verdict.
    _kept, best_cid, best_rmsd = _align_to_pose(molh, cids, coord_map, 0.0)
    if best_cid is None:
        return None, None, len(cids)
    return Chem.MolToMolBlock(molh, confId=best_cid), best_rmsd, len(cids)


def _no_conformer_result(molh, coord_map: dict, ctx: "FitContext",
                         gap: float | None, gap_txt: str) -> "FitResult":
    """The constrained embedder built nothing: fall back so there is still a pose."""
    block, rmsd, tried = _free_fallback(molh, coord_map, ctx)
    base = (f"RDKit {EMBED_FAILURE_NOTE} with both warheads pinned "
            f"({molh.GetNumAtoms()} atoms, {len(coord_map)} pinned). This is an embedding "
            "failure, not a verdict on the linker: it happens on very large or macrocyclic "
            "warheads.")
    if block is None:
        return FitResult(False, base + " Unconstrained embedding also failed, so there is "
                                       f"no structure to write at all.{gap_txt}",
                         n_embedded=0, exit_gap=gap)
    return FitResult(
        False,
        base + f" Written instead: the best of {tried} UNCONSTRAINED conformers, "
               f"superimposed on the warheads ({rmsd:.2f} A off). It is in the protein "
               f"frame and worth looking at, but it is NOT a fit.{gap_txt}",
        n_embedded=0, exit_gap=gap, molblock=block, pose_rmsd=rmsd,
        status=STATUS_UNCONSTRAINED)


def _embed_constrained(molh, map1: dict, map2: dict, ctx: "FitContext") -> tuple[list[int], int]:
    """Embed with both warheads held in place, loosening the pins only as far as needed.

    Pinning *every* warhead atom over-constrains the embedder: a rapamycin conjugate puts
    ~130 fixed points on a ~150-atom macrocyclic molecule, RDKit's bounds smoothing fails and
    it returns no conformers at all — which previously looked like "the linker cannot span
    the gap" when the linker was in fact the right length.

    So try progressively sparser anchor sets. Correctness does not depend on how many atoms
    were pinned: every conformer is afterwards superimposed on the FULL pose map and rejected
    unless it reproduces both warheads within ``pose_tolerance``.

    Returns ``(conformer_ids, how_many_atoms_were_pinned)``.
    """
    ladder = [
        {**map1, **map2},                                           # exact: all atoms
        {**_spread_anchors(map1, 6), **_spread_anchors(map2, 6)},   # shape + orientation
        {**_spread_anchors(map1, 3), **_spread_anchors(map2, 3)},   # orientation only
    ]
    seen_sizes: set[int] = set()
    for coord_map in ladder:
        if len(coord_map) in seen_sizes:
            continue                                                # small warhead: same map
        seen_sizes.add(len(coord_map))
        conf_ids = _embed_attempt(molh, coord_map, ctx)
        if conf_ids:
            return conf_ids, len(coord_map)
    return [], len(ladder[-1])


def fit_status(result: "FitResult") -> str:
    """One word for the table: what happened to this PROTAC in the 3D fit.

    ``ok`` alone is ambiguous: ``False`` means "placed, but it clashes", "placed in
    the frame but the warheads missed", "only a free conformer could be made", or
    "nothing could be built at all". Those call for completely different responses,
    so they are spelled apart -- and the three that still write coordinates must
    never be read as fits.
    """
    if result.status:
        return result.status
    if result.ok is True:
        return STATUS_CLEAR
    if result.ok is False:
        return STATUS_NO_POSE if result.n_embedded == 0 else STATUS_CLASH
    return STATUS_ERROR


def mark_not_fitted(candidates: Iterable[LinkerCandidate], note: str) -> None:
    """Candidates outside the fitted top-N: say so instead of leaving blanks."""
    for cand in candidates:
        cand.scores.setdefault("fit_status", STATUS_SKIPPED)
        cand.scores.setdefault("fit_note", note)


def _store_result(cand: LinkerCandidate, result: "FitResult") -> None:
    """Write one fit result onto its candidate."""
    cand.scores.update({
        "fit_ok": result.ok,
        "fit_status": fit_status(result),
        "fit_note": result.reason,
        "fit_clashes": result.clashes,
        "fit_min_dist": result.min_dist,
        "fit_strain": result.strain,
        "fit_pose_rmsd": result.pose_rmsd,
        "fit_n_conformers": result.n_embedded,
        "fit_attempts": result.attempts,
    })
    cand.fit_molblock = result.molblock
    if result.reason:
        cand.notes.append(result.reason)


# One context per worker process, set by the initializer: the protein coordinates and both
# warhead molecules are the same for every molecule, so shipping them with each task would
# cost more than the fit itself.
_WORKER_CTX: "FitContext | None" = None


def _init_worker(ctx: "FitContext") -> None:
    global _WORKER_CTX
    _WORKER_CTX = ctx


def _fit_worker(item: tuple[str, int | None]) -> "FitResult":
    smiles, linker_length = item
    try:
        return evaluate_fit(smiles, _WORKER_CTX, linker_length)
    except Exception as exc:                           # a worker must never kill the pool
        return FitResult(None, f"3D fit failed: {exc}")


def resolve_workers(n_workers: int | None, n_items: int) -> int:
    """How many processes to actually use: never more than there is work for."""
    import os

    if n_workers is not None and int(n_workers) > 0:
        wanted = int(n_workers)
    else:
        wanted = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") \
            else (os.cpu_count() or 1)
    return max(1, min(wanted, max(1, n_items)))


def fit_candidates(
    candidates: Iterable[LinkerCandidate],
    ctx: FitContext,
    *,
    progress: Callable[[int, int], None] | None = None,
    n_workers: int | None = None,
) -> list[LinkerCandidate]:
    """Run :func:`evaluate_fit` on each candidate, storing ``fit_*`` scores.

    Each molecule's fit is independent, so they go across processes. Threads would not help:
    the work is RDKit embedding and force-field minimisation, and while those release the GIL
    inside one molecule, the per-molecule Python orchestration does not.

    Each worker is pinned to a single RDKit thread. Parallelising *within* a molecule as well
    as *across* molecules would oversubscribe the machine and run slower than either alone.

    ``n_workers``: ``None``/``0`` = one per available core, ``1`` = serial (also the automatic
    fallback if a pool cannot be started, e.g. a frozen app or a restricted sandbox).
    """
    candidates = list(candidates)
    if not candidates:
        return candidates
    workers = resolve_workers(n_workers, len(candidates))

    if workers == 1:
        for i, cand in enumerate(candidates, start=1):
            try:
                result = evaluate_fit(cand.protac_smiles, ctx, cand.scores.get("linker_length"))
            except Exception as exc:                   # never let one molecule stop the batch
                result = FitResult(None, f"3D fit failed: {exc}")
            _store_result(cand, result)
            if progress:
                progress(i, len(candidates))
        return candidates

    items = [(c.protac_smiles, c.scores.get("linker_length")) for c in candidates]
    try:
        import concurrent.futures as cf
        from dataclasses import replace

        worker_ctx = replace(ctx, n_threads=1)         # no nested parallelism
        with cf.ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                    initargs=(worker_ctx,)) as pool:
            for i, (cand, result) in enumerate(
                    zip(candidates, pool.map(_fit_worker, items, chunksize=1)), start=1):
                _store_result(cand, result)
                if progress:
                    progress(i, len(candidates))
    except Exception:
        # A pool can fail for reasons that have nothing to do with the chemistry (no fork, a
        # pickling problem, a locked-down environment). Losing the whole fit over that would
        # be worse than being slow.
        return fit_candidates(candidates, ctx, progress=progress, n_workers=1)
    return candidates
