"""Design modes and pose-gap geometry for the linker designer (PROTAC vs bitopic inhibitor).

Both tasks join two ligands with a linker, but they differ in what is known and what matters:

* **PROTAC** -- the two warheads bind *different* proteins; their relative placement is a
  ternary-complex model (or unknown), the linker is long and flexible (often 8-20+ bonds), and
  the property targets are beyond rule-of-five.
* **Bitopic inhibitor** -- both pharmacophores bind the *same* protein (orthosteric site plus a
  second/allosteric site), docked into one receptor. The two attachment atoms are therefore at
  a fixed, usually short distance (typically 4-15 A), the linker must be short and fairly rigid
  and thread the protein surface, and the poses come from docking (less exact than a crystal).

LinkInvent knows nothing about that distance, so most sampled linkers are simply the wrong
length. The mode therefore (1) measures the attachment-atom gap, (2) turns it into a linker
length window that can physically span it and filters to that window *before* the slow 3D fit,
and (3) loosens the fit for docked poses. Pure Python, no RDKit, so it is unit-tested.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Reach (Angstrom of end-to-end distance gained per bond) of a fully extended chain: an
# all-trans sp3 zig-zag is ~1.25 A/bond, linear units (alkyne, para-phenylene) reach ~1.45.
# 1.5 is the generous ceiling, so a linker with fewer bonds than gap/1.5 cannot span the gap.
REACH_EXTENDED = 1.5

# Plausible gap above which two "warheads in one frame" are suspicious (a bitopic ligand fits
# inside one protein; even PROTAC ternary complexes rarely put attachment atoms this far apart).
IMPLAUSIBLE_GAP = 40.0


@dataclass(frozen=True)
class DesignMode:
    key: str
    label: str
    description: str
    n_confs: int                    # conformers per PROTAC/ligand in the 3D fit
    n_reference_confs: int          # free conformers for the strain reference
    pose_tolerance: float           # A RMSD allowed when matching the warhead poses
    reach_folded: float             # A per bond of a strongly folded linker: sets the MAX length
    auto_length: bool               # filter linker length from the pose gap by default
    needs_same_frame: bool = True


# Geometry defaults are SHARED by both modes. A PROTAC and a bitopic ligand pose the same
# problem — two rigid fragments at a measured distance joined by a flexible chain — with the
# same linker chemistry and overlapping gap ranges, and they run through identical fit code.
# Earlier versions gave them different conformer counts, pose tolerances and folding factors;
# those numbers were invented, not measured, and made the same gap suggest 14-36 bonds in one
# mode and 14-24 in the other. Until there is evidence for a real difference, one set of
# numbers is the honest answer. Tune them per run in the Advanced panel.
SHARED = {
    "n_confs": 200,            # conformers per molecule in the 3D fit
    "n_reference_confs": 30,   # free conformers for the strain reference
    "pose_tolerance": 1.0,     # A RMSD: neither a docked nor a modelled pose is exact to less
    "reach_folded": 0.8,       # A per bond for a moderately coiled chain -> the MAX length
    "auto_length": True,       # a measured gap should set the window whenever there is one
}

PROTAC = DesignMode(
    "protac", "PROTAC (warheads on two proteins)",
    "Two warheads binding different proteins. The 3D fit needs both of them in ONE coordinate "
    "frame — a ternary-complex model — which is the usual thing a PROTAC project does not "
    "have; without it the fit is skipped and results are ranked by model likelihood.",
    **SHARED)

BITOPIC = DesignMode(
    "bitopic", "Bitopic inhibitor (both ligands bind one protein)",
    "Two pharmacophores binding one protein, docked into the same receptor — so they already "
    "share a coordinate frame and the attachment-atom distance is a real measurement.",
    **SHARED)

MODES = {m.key: m for m in (PROTAC, BITOPIC)}


def attachment_gap(origin1, origin2) -> float | None:
    """Distance (A) between the two attachment atoms, or None without 3D coordinates."""
    if origin1 is None or origin2 is None:
        return None
    return math.dist(origin1, origin2)


def suggest_length_window(gap: float, reach_folded: float = 0.9,
                          reach_extended: float = REACH_EXTENDED) -> tuple[int, int]:
    """``(min, max)`` linker length in bonds that can span ``gap`` Angstrom.

    ``linker_length`` counts bonds between the two atoms bonded to the attachment points, and
    the path between the two attachment atoms is two bonds longer. The minimum is the fewest
    bonds that reach ``gap`` fully extended (``gap / reach_extended``); the maximum is the
    bonds needed if the chain is strongly folded (``gap / reach_folded``). The window widens
    with the gap, as real linkers have more freedom the longer they are.
    """
    if reach_folded <= 0 or reach_extended <= 0 or reach_folded > reach_extended:
        raise ValueError("need 0 < reach_folded <= reach_extended")
    fewest = max(1, math.ceil(gap / reach_extended))
    most = max(fewest, math.ceil(gap / reach_folded))
    return max(0, fewest - 2), max(0, most - 2)


def describe_gap(gap: float | None, mode: DesignMode, *, reach_folded: float | None = None,
                 reach_extended: float | None = None) -> str:
    if gap is None:
        return "Attachment-atom distance: unknown (needs 3D poses for both ligands)."
    lo, hi = suggest_length_window(
        gap, mode.reach_folded if reach_folded is None else reach_folded,
        REACH_EXTENDED if reach_extended is None else reach_extended)
    text = (f"Attachment atoms are {gap:.1f} A apart in your poses, so the linker needs at "
            f"least ~{lo} bonds; suggested window {lo}-{hi} bonds.")
    if gap > IMPLAUSIBLE_GAP:
        text += (" That is very far apart: if both ligands should bind one protein, they are "
                 "probably from different coordinate frames (separate docking runs/files).")
    elif gap < 2.0:
        text += " That is very close: the attachment atoms nearly overlap, check the poses."
    return text


def filter_by_score(candidates, key: str, lo: int | None, hi: int | None):
    """Keep candidates whose integer score ``key`` is within ``[lo, hi]``.

    Candidates without the score (unparseable linker) are kept so nothing is lost silently.
    Returns ``(kept, n_removed)``.
    """
    if lo is None and hi is None:
        return list(candidates), 0
    kept = []
    for cand in candidates:
        value = cand.scores.get(key)
        if value is not None and ((lo is not None and value < lo) or (hi is not None and value > hi)):
            continue
        kept.append(cand)
    return kept, len(candidates) - len(kept)


def filter_by_length(candidates, lo: int | None, hi: int | None):
    """Linker length (bonds) window; see :func:`filter_by_score`."""
    return filter_by_score(candidates, "linker_length", lo, hi)


def filter_by_rings(candidates, lo: int | None, hi: int | None):
    """Number of rings in the linker, e.g. ``lo=hi=1`` for exactly one ring."""
    return filter_by_score(candidates, "linker_rings", lo, hi)


def describe_distribution(candidates, key: str) -> str:
    """``min / median / max`` of an integer score across the candidates, for the log."""
    values = sorted(c.scores.get(key) for c in candidates if c.scores.get(key) is not None)
    if not values:
        return "not available"
    median = values[len(values) // 2]
    return f"min {values[0]}, median {median}, max {values[-1]}"


def apply_linker_filters(candidates, *, min_length=None, max_length=None,
                         min_rings=None, max_rings=None, log=print):
    """Length and ring-count filters in one place (shared by LinkInvent and library search).

    Runs before the slow 3D fit so its budget goes to linkers that satisfy the constraints.
    Re-numbers the survivors so ids follow the filtered ranking.

    A filter that would remove *everything* is **not** applied: throwing the batch away hides
    the one thing worth knowing, which is how far what the model produces sits from what was
    asked for. The candidates are kept, flagged ``out_of_window``, and the mismatch is logged
    so the results table and the 3D-fit notes can show the reason per row.
    """
    steps = (("linker length (bonds)", "linker_length", filter_by_length, min_length, max_length),
             ("linker rings", "linker_rings", filter_by_rings, min_rings, max_rings))
    for label, key, func, lo, hi in steps:
        if lo is None and hi is None:
            continue
        before = len(candidates)
        observed = describe_distribution(candidates, key)
        window = f"{lo if lo is not None else 0}-{hi if hi is not None else 'any'}"
        kept, removed = func(candidates, lo, hi)
        if not kept:
            log(f"WARNING: {label} window {window} removed ALL {before} candidates "
                f"(what the model actually produced: {observed}).")
            log(f"  The window is not reachable for this warhead pair, so it has been IGNORED "
                f"and all {before} candidates are kept — look at the '{label}' column and the "
                f"3D-fit notes to see how far off they are.")
            log("  Fixes, in order of usefulness: check that both attachment atoms really share "
                "one coordinate frame (a window this far from the model's output usually means "
                "they do not); pick attachment atoms that face each other; widen the window; or "
                "use library search, which has linkers of any length.")
            for cand in candidates:
                cand.scores["out_of_window"] = True
            continue
        log(f"{label} {window}: kept {len(kept)} of {before} ({removed} removed; "
            f"produced: {observed}).")
        candidates = kept
    for i, cand in enumerate(candidates, start=1):
        cand.index = i
    return candidates
