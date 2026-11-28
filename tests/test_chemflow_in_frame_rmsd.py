"""A conformer built in the protein's frame must not be superimposed again.

CCD and MCMM place ligand 1 exactly and close the linker onto ligand 2. Running
a global best-fit superposition over both ligands afterwards throws that away:
it rotates the molecule to the least-squares compromise, so BOTH ligands come
off their pockets, and reports the flattering best-fit RMSD rather than the real
error. That is the bug behind "the two inhibitors moved out of their sites".
"""

from __future__ import annotations

from chemflow.generative.reinvent.linker.fit3d import (
    IN_FRAME_PROTOCOLS, PROTOCOL_CCD, PROTOCOL_ETKDG, PROTOCOL_MCMM,
    PROTOCOL_PRESAMPLED, direct_pose_rmsd,
)


class _Point:
    """Stand-in for RDKit's Point3D, so the geometry is testable on its own."""

    def __init__(self, x, y, z):
        self.x, self.y, self.z = float(x), float(y), float(z)


def test_the_protocols_that_build_in_frame_are_exempt_from_realignment():
    assert PROTOCOL_CCD in IN_FRAME_PROTOCOLS
    assert PROTOCOL_MCMM in IN_FRAME_PROTOCOLS
    # ETKDG conformers come out in an arbitrary frame and genuinely need it.
    assert PROTOCOL_ETKDG not in IN_FRAME_PROTOCOLS
    assert PROTOCOL_PRESAMPLED not in IN_FRAME_PROTOCOLS


def test_an_exactly_placed_conformer_scores_zero():
    import numpy as np

    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 9.0, 9.0]])
    targets = {0: _Point(0, 0, 0), 1: _Point(1, 0, 0)}
    assert direct_pose_rmsd(positions, targets) == 0.0


def test_the_error_is_reported_as_it_stands_not_as_it_could_be():
    import numpy as np

    # Shift everything by 2 A. A best-fit superposition would call this a perfect
    # match; here it is exactly the 2 A displacement that it is.
    positions = np.array([[2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    targets = {0: _Point(0, 0, 0), 1: _Point(1, 0, 0)}
    assert abs(direct_pose_rmsd(positions, targets) - 2.0) < 1e-12


def test_a_rotation_is_not_forgiven_either():
    import numpy as np

    # Rigidly rotated about the origin: best-fit RMSD would be 0, the true
    # displacement from the pocket is not.
    positions = np.array([[0.0, 1.0, 0.0], [0.0, 2.0, 0.0]])
    targets = {0: _Point(1, 0, 0), 1: _Point(2, 0, 0)}
    assert direct_pose_rmsd(positions, targets) > 1.0


def test_only_the_mapped_atoms_count():
    import numpy as np

    # Linker atoms move freely; they must not enter the warhead RMSD.
    positions = np.array([[0.0, 0.0, 0.0], [50.0, 50.0, 50.0]])
    assert direct_pose_rmsd(positions, {0: _Point(0, 0, 0)}) == 0.0


def test_rmsd_averages_over_atoms_rather_than_summing():
    import numpy as np

    one_off = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    targets = {0: _Point(0, 0, 0), 1: _Point(0, 0, 0)}
    # One atom 1 A out of two: RMS is sqrt(1/2), not 1 and not 2.
    assert abs(direct_pose_rmsd(one_off, targets) - (0.5 ** 0.5)) < 1e-12
