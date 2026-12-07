"""
Bitwise mirror symmetry of non-relativistic MHD on uniform, SMR and AMR meshes.

A spherical blast in a uniform field along one axis (inputs/mhd_mirror_sym.athinput) on
a domain symmetric about the origin is symmetric under the reflections across the other
two axes with B a polar vector (the normal component flips), and under the reflection
along the field with B a pseudovector (the tangential components flip). The evolved
state must keep these symmetries exactly: any order of operations that a reflection
does not map onto itself (FMA contraction, sums of mirrored terms in a fixed order, an
upwind choice on a mirror plane where the mass flux vanishes, copies of a shared face
that differ between MeshBlocks) leaves a roundoff seed that the upwinding amplifies to
O(1e-2) within a few tens of cycles.

The checks read the restart dumps, which hold the conserved variables and the
face-centered field in double precision.
"""

import glob
import os

import numpy as np
import pytest
import test_suite.testutils as testutils
import test_suite.nr.mhd_rst_utils as mru

_INPUT = "inputs/mhd_mirror_sym.athinput"
_FULL = ([-0.5, -0.5, -0.5], [1.0, 1.0, 1.0])


def _remove_rst(basename):
    for f in glob.glob(f"rst/{basename}.*.rst"):
        os.remove(f)


def _field(axis):
    """Flags for a uniform field of 0.5 along x_{axis+1}, and the matching parities."""
    flags = [f"problem/b0_x{d+1}={0.5 if d == axis else 0.0}" for d in range(3)]
    parity = {d: ("pseudo" if d == axis else "polar") for d in range(3)}
    return flags, parity


def _run(basename, flags):
    """Run the problem and return its final restart dump."""
    _remove_rst(basename)
    testutils.run(_INPUT, [f"job/basename={basename}"] + flags)
    files = sorted(glob.glob(f"rst/{basename}.*.rst"))
    assert files, f"no restart dump found for {basename}"
    rst = mru.read_mhd_rst(files[-1])
    _remove_rst(basename)
    return rst


def _assert_evolved(rst):
    """The comparison must use a nonuniform state with a bent field."""
    assert rst["time"] > 0.0
    dens = np.concatenate([mru.active(rst, b["u"])[0].ravel() for b in rst["blocks"]])
    b1 = max(np.abs(mru.active(rst, b["b"][0], 0)).max() for b in rst["blocks"])
    assert np.ptp(dens) > 0.1 and b1 > 1e-3, "solution is too close to uniform"


def _assert_symmetric(rst, parity, label):
    for ax in parity:
        worst = mru.mirror_asymmetry(rst, ax, parity[ax])
        bad = {k: v for k, v in worst.items() if v != 0.0}
        assert not bad, f"{label}: reflection across x{ax+1}=0 is not exact: {bad}"


@pytest.mark.parametrize("refinement,rsolver,axis", [
    ("none", "hlle", 0), ("none", "hlle", 2), ("static", "hlle", 1),
    ("adaptive", "hlle", 1), ("none", "llf", 1)])
def test_mirror_symmetry_3d(refinement, rsolver, axis):
    """Every MeshBlock must equal the mirror image of its mirror MeshBlock, bit for bit,
    on a uniform grid of 64 MeshBlocks, with two nested SMR levels, and with AMR."""
    flags, parity = _field(axis)
    try:
        rst = _run("MHDMirrorSym3D", [f"mesh_refinement/refinement={refinement}",
                                      f"mhd/rsolver={rsolver}"] + flags)
        _assert_evolved(rst)
        if refinement != "none":
            assert len(rst["blocks"]) > 64, "mesh was not refined"
        _assert_symmetric(rst, parity, f"3D {refinement} {rsolver} B||x{axis+1}")
    finally:
        testutils.cleanup()


def test_mirror_symmetry_2d_amr():
    """2D AMR over enough cycles that MeshBlocks are both refined and derefined, with
    the field in the plane. A derefined MeshBlock takes the faces its children share
    from one of them, so their copies must be identical."""
    flags, parity = _field(1)
    parity.pop(2)
    try:
        rst = _run("MHDMirrorSym2D", ["mesh/nx1=64", "mesh/nx2=64", "mesh/nx3=1",
                                      "meshblock/nx3=1", "time/nlim=200",
                                      "mesh_refinement/refinement=adaptive"] + flags)
        _assert_evolved(rst)
        assert len(rst["blocks"]) > 64, "mesh was not refined"
        _assert_symmetric(rst, parity, "2D adaptive B||x2")
    finally:
        testutils.cleanup()


def test_reflecting_half_domain_matches_full():
    """Evolving x1 >= 0 behind reflecting faces at x1 = 0 (and at x1 = 0.5, the image of
    the periodic boundary) must reproduce the x1 >= 0 half of the full-domain solution
    bit for bit: the reflecting BC flips the normal field component, as the polar
    parity of the x1 reflection (with the field along x3) does."""
    flags, _ = _field(2)
    try:
        full = _run("MHDMirrorSymFull", ["time/nlim=40"] + flags)
        half = _run("MHDMirrorSymHalf", ["time/nlim=40", "mesh/x1min=0.0", "mesh/nx1=16",
                                         "mesh/ix1_bc=reflect", "mesh/ox1_bc=reflect"]
                    + flags)
        assert full["time"] == half["time"]
        _assert_evolved(half)
        worst = mru.max_difference(full, half, _FULL,
                                   ([0.0, -0.5, -0.5], [0.5, 1.0, 1.0]))
        bad = {k: v for k, v in worst.items() if v != 0.0}
        assert not bad, f"reflecting half domain differs from the full domain: {bad}"
    finally:
        testutils.cleanup()
