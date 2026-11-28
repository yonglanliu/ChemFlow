"""Both ligands fixed, sample only the linker: the loop-closure problem.

When two poses are experimental facts the only unknown is the chain between
them. Cyclic coordinate descent turns one torsion at a time, each to the angle
that best moves the far anchor onto its target -- a closed form, so no search.
The geometry here is pure numpy and is tested without RDKit.
"""

from __future__ import annotations

import math

from chemflow.generative.reinvent.linker.fit3d import (
    CCD_PASSES, PROTOCOL_CCD, PROTOCOLS, _rotate_about, ccd_angle,
)


def _rdkit():
    try:
        from rdkit import Chem  # noqa: F401
        return True
    except ImportError:
        return False


def test_ccd_is_one_of_the_protocols():
    assert PROTOCOL_CCD in PROTOCOLS
    assert CCD_PASSES > 1


# ----------------------------------------------------------------- the rotation

def test_rotating_about_an_axis_moves_only_the_named_atoms():
    import numpy as np

    pos = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    before = pos.copy()
    _rotate_about(pos, [0], np.zeros(3), np.array([0.0, 0.0, 1.0]), math.pi / 2)
    assert np.allclose(pos[1], before[1]) and np.allclose(pos[2], before[2])
    assert np.allclose(pos[0], [0.0, 1.0, 0.0], atol=1e-9)


def test_a_point_on_the_axis_does_not_move():
    import numpy as np

    pos = np.array([[0.0, 0.0, 2.0]])
    _rotate_about(pos, [0], np.zeros(3), np.array([0.0, 0.0, 1.0]), 1.234)
    assert np.allclose(pos[0], [0.0, 0.0, 2.0], atol=1e-9)


def test_rotation_preserves_distances():
    import numpy as np

    rng = np.random.default_rng(0)
    pos = rng.normal(size=(6, 3))
    before = np.linalg.norm(pos[0] - pos[1])
    _rotate_about(pos, [0, 1], np.array([0.3, -0.2, 0.1]), np.array([1.0, 2.0, 3.0]), 0.7)
    assert abs(np.linalg.norm(pos[0] - pos[1]) - before) < 1e-9


def test_a_degenerate_axis_is_ignored_rather_than_dividing_by_zero():
    import numpy as np

    pos = np.array([[1.0, 0.0, 0.0]])
    _rotate_about(pos, [0], np.zeros(3), np.zeros(3), 1.0)
    assert np.allclose(pos[0], [1.0, 0.0, 0.0])


# ----------------------------------------------------------------- the CCD angle

def test_the_angle_lands_a_single_atom_on_its_goal():
    import numpy as np

    # A point on the unit circle in the xy-plane, goal a quarter turn away.
    point = np.array([[1.0, 0.0, 0.0]])
    goal = np.array([[0.0, 1.0, 0.0]])
    axis = np.array([0.0, 0.0, 1.0])
    angle = ccd_angle(point, goal, np.zeros(3), axis)
    assert abs(angle - math.pi / 2) < 1e-9

    moved = point.copy()
    _rotate_about(moved, [0], np.zeros(3), axis, angle)
    assert np.allclose(moved[0], goal[0], atol=1e-9)


def test_an_unreachable_goal_gets_as_close_as_the_circle_allows():
    import numpy as np

    # The goal is off the atom's circle entirely: the best angle is the one that
    # points the atom at it, not an error.
    point = np.array([[1.0, 0.0, 0.0]])
    goal = np.array([[0.0, 5.0, 0.0]])
    axis = np.array([0.0, 0.0, 1.0])
    angle = ccd_angle(point, goal, np.zeros(3), axis)
    moved = point.copy()
    _rotate_about(moved, [0], np.zeros(3), axis, angle)
    assert np.allclose(moved[0], [0.0, 1.0, 0.0], atol=1e-9)


def test_an_atom_already_on_its_goal_is_left_alone():
    import numpy as np

    point = np.array([[1.0, 0.0, 0.0]])
    assert abs(ccd_angle(point, point.copy(), np.zeros(3), np.array([0.0, 0.0, 1.0]))) < 1e-9


def test_an_atom_on_the_axis_contributes_nothing():
    import numpy as np

    # It cannot be moved by this rotation, so it must not drag the angle around.
    on_axis = np.array([[0.0, 0.0, 3.0]])
    goal = np.array([[5.0, 5.0, 3.0]])
    assert abs(ccd_angle(on_axis, goal, np.zeros(3), np.array([0.0, 0.0, 1.0]))) < 1e-9


def test_two_atoms_compromise_between_their_goals():
    import numpy as np

    axis = np.array([0.0, 0.0, 1.0])
    points = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1.0]])
    # Both want a quarter turn: the compromise is that same quarter turn.
    goals = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    assert abs(ccd_angle(points, goals, np.zeros(3), axis) - math.pi / 2) < 1e-9
    # Opposite demands cancel to roughly no rotation being clearly better.
    opposed = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
    assert abs(ccd_angle(points, opposed, np.zeros(3), axis)) < 1e-9


# ----------------------------------------------------------------- closing a chain

def test_closure_improves_the_distance_to_the_target():
    if not _rdkit():
        return
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    from chemflow.generative.reinvent.linker.fit3d import (
        close_linker, rotatable_linker_torsions,
    )

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCCCCCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    positions = np.array(mol.GetConformer().GetPositions())
    torsions = rotatable_linker_torsions(mol, set())

    # Ask the last heavy atom to move somewhere else reachable by the chain.
    last = max(a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1)
    goal = positions[last] + np.array([1.5, 1.0, -0.5])
    targets = {last: Point3D(*(float(v) for v in goal))}

    before = float(np.linalg.norm(positions[last] - goal))
    after = close_linker(positions, mol, torsions, targets)
    assert after < before, "CCD should reduce the distance to the target"


def test_closure_without_usable_torsions_reports_the_current_error():
    if not _rdkit():
        return
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    from chemflow.generative.reinvent.linker.fit3d import close_linker

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=3)
    positions = np.array(mol.GetConformer().GetPositions())
    goal = positions[0] + np.array([2.0, 0.0, 0.0])
    rmsd = close_linker(positions, mol, [], {0: Point3D(*(float(v) for v in goal))})
    assert abs(rmsd - 2.0) < 1e-6


def test_atoms_beyond_bond_splits_the_molecule_in_two():
    if not _rdkit():
        return
    from rdkit import Chem

    from chemflow.generative.reinvent.linker.fit3d import atoms_beyond_bond

    mol = Chem.MolFromSmiles("CCCC")
    far = set(atoms_beyond_bond(mol, 1, 2))
    assert far == {2, 3}, "the b-c bond must not be crossed"
    assert set(atoms_beyond_bond(mol, 2, 1)) == {0, 1}


# ----------------------------------------------------------------- the hold guard

def test_closure_never_moves_the_atoms_it_is_told_to_hold():
    if not _rdkit():
        return
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from rdkit.Geometry import Point3D

    from chemflow.generative.reinvent.linker.fit3d import (
        close_linker, rotatable_linker_torsions,
    )

    # A branched chain: a side-branch bond can have BOTH ends of the molecule in
    # its moving component, so rotating it would swing ligand 1 off its pose.
    mol = Chem.AddHs(Chem.MolFromSmiles("CCC(CC)CCCCCC"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    positions = np.array(mol.GetConformer().GetPositions())
    torsions = rotatable_linker_torsions(mol, set())

    heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    hold = heavy[:2]
    last = heavy[-1]
    goal = positions[last] + np.array([2.0, 1.0, 0.0])
    held_before = positions[hold].copy()

    close_linker(positions, mol, torsions, {last: Point3D(*(float(v) for v in goal))},
                 hold=hold)
    assert np.allclose(positions[hold], held_before, atol=1e-9), \
        "an atom named in hold must not move, whatever it would do for the closure"


def test_without_the_guard_there_is_something_to_guard_against():
    if not _rdkit():
        return
    import numpy as np
    from rdkit import Chem

    from chemflow.generative.reinvent.linker.fit3d import (
        atoms_beyond_bond, rotatable_linker_torsions,
    )

    # Demonstrates the hazard the guard exists for: on a branched molecule some
    # torsion's moving component contains both chain ends at once.
    mol = Chem.MolFromSmiles("CCC(CC)CCCCCC")
    heavy = [a.GetIdx() for a in mol.GetAtoms()]
    first, last = heavy[0], heavy[-1]
    both = [(b, c) for _a, b, c, _d in rotatable_linker_torsions(mol, set())
            if {first, last} <= set(atoms_beyond_bond(mol, b, c))]
    assert both, "expected at least one branch bond that moves both ends together"


# ----------------------------------------------------------------- giving up early

def test_a_molecule_that_keeps_missing_badly_is_abandoned():
    from chemflow.generative.reinvent.linker.fit3d import (
        CCD_HOPELESS_FACTOR, CCD_PROBE_ATTEMPTS, give_up_early,
    )

    hopeless = CCD_HOPELESS_FACTOR * 1.0 + 1.0
    assert give_up_early(CCD_PROBE_ATTEMPTS, 0, hopeless, 1.0)


def test_a_near_miss_is_given_its_full_budget():
    # One lucky starting shape away from closing: stopping here would throw away
    # a linker that works.
    from chemflow.generative.reinvent.linker.fit3d import (
        CCD_PROBE_ATTEMPTS, give_up_early,
    )

    assert not give_up_early(CCD_PROBE_ATTEMPTS, 0, 1.2, 1.0)


def test_a_molecule_that_has_already_closed_is_never_abandoned():
    from chemflow.generative.reinvent.linker.fit3d import give_up_early

    assert not give_up_early(500, 1, 99.0, 1.0)


def test_the_verdict_waits_for_enough_attempts():
    # One bad start says nothing; the whole point is that the starts are random.
    from chemflow.generative.reinvent.linker.fit3d import (
        CCD_PROBE_ATTEMPTS, give_up_early,
    )

    assert not give_up_early(1, 0, 50.0, 1.0)
    assert not give_up_early(CCD_PROBE_ATTEMPTS - 1, 0, 50.0, 1.0)
    assert give_up_early(CCD_PROBE_ATTEMPTS, 0, 50.0, 1.0)


def test_a_zero_tolerance_does_not_divide_by_zero():
    from chemflow.generative.reinvent.linker.fit3d import (
        CCD_PROBE_ATTEMPTS, give_up_early,
    )

    assert give_up_early(CCD_PROBE_ATTEMPTS, 0, 1.0, 0.0)
