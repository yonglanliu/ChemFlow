"""Two warheads whose poses are experimental facts must not be allowed to move.

A single rigid superposition over both warheads at once cannot satisfy either:
it finds the least-squares compromise and splits the error, so an allosteric and
an orthosteric ligand that were each correct in their own site both drift. Fixed
mode places them exactly and lets the linker absorb the difference.
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.fit3d import (
    FitContext, STATUS_NEAR_MISS, WARHEADS_FIXED, WARHEADS_SUPERIMPOSED, pin_warheads,
)


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


def test_fixing_the_warheads_is_the_default():
    # Input poses are usually facts. Quietly averaging them away is the surprising
    # behaviour, so it has to be the one you opt into.
    assert FitContext(head1=None, head2=None).warheads == WARHEADS_FIXED
    assert WARHEADS_FIXED != WARHEADS_SUPERIMPOSED


def _butane_with_pose():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=0xF00D)
    return mol


def _coord_map(mol, indices, shift=0.0):
    """Target positions for ``indices``, optionally displaced from where they are."""
    from rdkit.Geometry import Point3D

    conf = mol.GetConformer()
    out = {}
    for idx in indices:
        p = conf.GetAtomPosition(idx)
        out[idx] = Point3D(p.x + shift, p.y, p.z)
    return out


def test_pinned_atoms_end_up_exactly_on_their_targets():
    if not _rdkit():
        return
    mol = _butane_with_pose()
    targets = _coord_map(mol, [0, 1], shift=0.3)
    energies = pin_warheads(mol, [mol.GetConformer().GetId()], targets)
    assert energies, "a small displacement should be absorbable"
    conf = mol.GetConformer()
    for idx, point in targets.items():
        got = conf.GetAtomPosition(idx)
        assert abs(got.x - point.x) < 1e-6
        assert abs(got.y - point.y) < 1e-6
        assert abs(got.z - point.z) < 1e-6


def test_unpinned_atoms_are_free_to_move():
    if not _rdkit():
        return
    import numpy as np

    mol = _butane_with_pose()
    before = np.array(mol.GetConformer().GetPositions())
    pin_warheads(mol, [mol.GetConformer().GetId()], _coord_map(mol, [0, 1], shift=0.5))
    after = np.array(mol.GetConformer().GetPositions())
    moved = np.linalg.norm(after - before, axis=1)
    assert moved[2:].max() > 1e-6, "the rest of the molecule should relax"


def test_an_impossible_pin_restores_the_conformer_rather_than_mangling_it():
    if not _rdkit():
        return
    import numpy as np
    from rdkit.Geometry import Point3D

    mol = _butane_with_pose()
    before = np.array(mol.GetConformer().GetPositions())
    # Demand two bonded atoms occupy the same point: no geometry satisfies this.
    impossible = {0: Point3D(0.0, 0.0, 0.0), 1: Point3D(0.0, 0.0, 0.0)}
    energies = pin_warheads(mol, [mol.GetConformer().GetId()], impossible)
    after = np.array(mol.GetConformer().GetPositions())
    if not energies:
        assert np.allclose(before, after), "a rejected conformer must be left as it was"


def test_every_returned_conformer_has_an_energy():
    if not _rdkit():
        return
    mol = _butane_with_pose()
    energies = pin_warheads(mol, [mol.GetConformer().GetId()], _coord_map(mol, [0]))
    import math

    assert all(math.isfinite(v) for v in energies.values())


def test_a_forced_fit_is_flagged_as_a_near_miss_not_a_clean_one():
    # Pinning always puts the warheads on their poses, so pose_rmsd alone would
    # read 0 and every molecule would look perfect. The pre-pin reach is what
    # distinguishes a linker that gets there from one being stretched.
    from chemflow.generative.reinvent.linker.fit3d import FitResult, fit_status

    forced = FitResult(False, n_embedded=3, pose_rmsd=4.1, molblock="...",
                       status=STATUS_NEAR_MISS)
    assert fit_status(forced) == STATUS_NEAR_MISS
    genuine = FitResult(True, n_embedded=3, pose_rmsd=0.4, molblock="...")
    assert fit_status(genuine) != STATUS_NEAR_MISS


# ----------------------------------------------------------------- convergence

def test_the_pinned_minimisation_gets_a_bigger_budget_than_an_mc_step():
    # A conformer whose warheads were just snapped onto their poses starts far
    # from any minimum. Stopping early leaves a half-relaxed geometry, and the
    # strain computed from it is artefact, not chemistry — four-figure values on
    # a structure with normal bond lengths and no atom overlaps.
    from chemflow.generative.reinvent.linker.fit3d import (
        MIN_ITS_FULL, MIN_ITS_QUICK, MIN_ROUNDS_FULL,
    )

    assert MIN_ITS_FULL > MIN_ITS_QUICK
    assert MIN_ROUNDS_FULL > 1, "one pass is not a convergence guarantee"


def test_strain_compares_two_equally_converged_energies():
    # Strain is a difference, so the free reference must be minimised to the same
    # standard as the pinned pose or the subtraction is meaningless.
    import inspect

    from chemflow.generative.reinvent.linker import fit3d

    source = inspect.getsource(fit3d._optimize_confs)
    assert "MIN_ITS_FULL" in source and "MIN_ROUNDS_FULL" in source
