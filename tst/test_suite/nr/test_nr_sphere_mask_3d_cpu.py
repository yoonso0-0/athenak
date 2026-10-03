"""
Spherical inner mask test for non-relativistic hydro, 3D.

3D analog of test_nr_sphere_mask_cpu.py, covering what 2D cannot reach: the trilinear
mirror-point interpolation, the x3 components and k indexing, and the non_slipping BC.
test_run also puts the origin at a corner of the mesh, with reflect BCs on all three
inner faces. The grids are 24^3 to keep the tests short.

test_octant_split_matches_single_block covers the 3D layouts a 2^N-MeshBlocks-per-axis
root grid produces on a domain symmetric about the origin: the block corners meet AT the
origin, so the masked sphere is cut into octants. Each block masks its own octant BEFORE
the halo exchange, so SendU/RecvU carry finished values and no block ever has to
reconstruct a neighbour's masked cells. This is the sharpest of the sphere_mask tests:
with the mask applied only at the end of the stage instead, the same comparison fails in
every variable, seeded in a thin shell just outside r=radius.

test_fatal_block_too_small_for_mirror covers the one layout constraint: the mirror BCs
interpolate at a point up to 2*radius from the origin, which must land in the same
MeshBlock as the masked cell.
"""

import glob
import os

import numpy as np
import pytest
import test_suite.testutils as testutils
import test_suite.nr.sphere_mask_utils as smu

_RADIUS = 0.05
_SM_DENS = 2.0
_SM_EINT = 20.0
_VEL_R = 0.5


def _remove_bin_outputs(basename):
    for f in glob.glob(f"bin/{basename}.hydro_w.*.bin"):
        os.remove(f)


def _latest_bin(basename):
    files = sorted(glob.glob(f"bin/{basename}.hydro_w.*.bin"))
    assert files, f"no .bin output found for {basename}"
    return files[-1]


@pytest.mark.parametrize("bc", ["spherical_wind", "reflecting", "non_slipping"])
def test_run(bc):
    """Run one 3D BC variant and check every interior (r<radius) cell."""
    basename = f"SphereMask{bc.capitalize()}3D"
    _remove_bin_outputs(basename)
    try:
        results = testutils.run("inputs/sphere_mask_3d.athinput",
                                [f"job/basename={basename}", f"sphere_mask/bc={bc}"])
        assert results, f"sphere_mask 3D {bc} test run failed."

        d = smu.read_bin(_latest_bin(basename))
        m, x, y, z, dx, dy, dz = smu.origin_meshblock_3d(d)
        dens = d["mb_data"]["dens"][m]
        velx = d["mb_data"]["velx"][m]
        vely = d["mb_data"]["vely"][m]
        velz = d["mb_data"]["velz"][m]
        eint = d["mb_data"]["eint"][m]

        Zg, Yg, Xg = np.meshgrid(z, y, x, indexing="ij")
        mask = np.sqrt(Xg**2 + Yg**2 + Zg**2) < _RADIUS
        assert mask.sum() > 0, "no interior cells found -- check mesh/radius setup"

        if bc == "spherical_wind":
            assert np.allclose(dens[mask], _SM_DENS, atol=1e-5), (
                "spherical_wind: interior density not pinned")
            assert np.allclose(eint[mask], _SM_EINT, atol=1e-4), (
                "spherical_wind: interior internal energy not pinned")
            r = np.sqrt(Xg**2 + Yg**2 + Zg**2)
            for v, x_i in ((velx, Xg), (vely, Yg), (velz, Zg)):
                assert np.allclose(v[mask], _VEL_R*(x_i/r)[mask], atol=1e-6), (
                    "spherical_wind: interior velocity is not vel_r*rhat")
        else:
            max_err = 0.0
            for k in range(len(z)):
                for j in range(len(y)):
                    for i in range(len(x)):
                        if not mask[k, j, i]:
                            continue
                        dm, vxe, vye, vze, em = smu.expected_mirror_state_3d(
                            dens, velx, vely, velz, eint, x[0], dx, y[0], dy, z[0], dz,
                            x[i], y[j], z[k], _RADIUS, bc)
                        max_err = max(max_err,
                                      abs(dm - dens[k, j, i]), abs(em - eint[k, j, i]),
                                      abs(vxe - velx[k, j, i]), abs(vye - vely[k, j, i]),
                                      abs(vze - velz[k, j, i]))
            assert max_err < 1e-4, (
                f"3D {bc}: interior state does not match the mirror-point formula "
                f"(max_err={max_err:g})")
    finally:
        _remove_bin_outputs(basename)
        testutils.cleanup()


@pytest.mark.parametrize("bc", ["reflecting", "non_slipping"])
def test_full_domain_matches_reflecting_half_domain(bc):
    """3D full/half-domain equivalence for a spherical, nonuniform solution.  This
    exercises a symmetry plane that cuts the spherical mask while retaining all three
    dimensions in the mirror interpolation and hydro update."""
    input_file = "inputs/sphere_mask_octant_split_3d.athinput"
    full_name = f"SphereMask{bc.capitalize()}Full3D"
    half_name = f"SphereMask{bc.capitalize()}Half3D"
    _remove_bin_outputs(full_name)
    _remove_bin_outputs(half_name)
    common = [f"sphere_mask/bc={bc}", "problem/radial_jump_radius=0.10",
              "time/nlim=4"]
    try:
        testutils.run(input_file, common + ["meshblock/nx1=24", "meshblock/nx2=24",
                                            "meshblock/nx3=24",
                                            f"job/basename={full_name}"])
        testutils.run(input_file, common + ["mesh/x1min=0.0", "mesh/nx1=12",
                                            "meshblock/nx1=12", "meshblock/nx2=24",
                                            "meshblock/nx3=24", "mesh/ix1_bc=reflect",
                                            f"job/basename={half_name}"])

        t_full, _, full = smu.stitch(_latest_bin(full_name))
        t_half, _, half = smu.stitch(_latest_bin(half_name))
        assert abs(t_full - t_half) < 1e-12
        assert t_full > 0.0 and np.ptp(full["dens"]) > 0.1, (
            "comparison must use an evolved, nonuniform solution")
        for var in full:
            expected = full[var][..., full[var].shape[-1]//2:]
            assert expected.shape == half[var].shape
            err = np.max(np.abs(expected-half[var]))
            scale = max(np.max(np.abs(expected)), 1.0)
            assert err/scale < 1e-10, (
                f"3D {bc}: reflecting half-domain disagrees with full domain in {var} "
                f"(max scaled difference={err/scale:g})")
    finally:
        _remove_bin_outputs(full_name)
        _remove_bin_outputs(half_name)
        testutils.cleanup()


_INPUT = "inputs/sphere_mask_octant_split_3d.athinput"
_SPLIT_BASENAME = "SphereMaskOctantSplit3D"
_BLK = ["meshblock/nx1", "meshblock/nx2", "meshblock/nx3"]


def _stitched_run(bc, nblk):
    """Run the octant-split problem with bc on an (24/nblk)^3 root grid and return its
    dump stitched back into one global array."""
    testutils.run(_INPUT, [f"sphere_mask/bc={bc}"] + [f"{k}={nblk}" for k in _BLK])
    out = smu.stitch(_latest_bin(_SPLIT_BASENAME))
    _remove_bin_outputs(_SPLIT_BASENAME)
    return out


@pytest.mark.parametrize("bc,nblk", [
    ("spherical_wind", 4), ("reflecting", 6), ("non_slipping", 6)])
def test_octant_split_matches_single_block(bc, nblk):
    """The masked sphere split across 4x4x4 or 6x6x6 MeshBlocks, eight of which meet at
    the origin, must give the same answer as masking it inside a single MeshBlock.
    spherical_wind runs on blocks too small for the mirror BCs."""
    try:
        t_w, n_w, a = _stitched_run(bc, 24)
        t_s, n_s, b = _stitched_run(bc, nblk)
        assert n_w == 1 and n_s == (24//nblk)**3, (
            f"expected 1 vs {(24//nblk)**3} MeshBlocks, got {n_w} vs {n_s}")
        assert abs(t_w - t_s) < 1e-12, f"dumps at different times: {t_w} vs {t_s}"
        # Use an absolute scale for fields that are analytically zero. Dividing the
        # ~1e-16 velocity roundoff floor by another ~1e-16 number reports a meaningless
        # O(1) relative error even when density/eint agree bitwise.
        worst = max(np.abs(a[v] - b[v]).max()/max(np.abs(a[v]).max(), 1.0) for v in a)
        assert worst < 1e-10, (
            f"{bc}: {n_s}-MeshBlock octant split does not reproduce the single-MeshBlock "
            f"answer (max rel diff={worst:g})")
    finally:
        _remove_bin_outputs(_SPLIT_BASENAME)
        testutils.cleanup()


def test_fatal_block_too_small_for_mirror():
    """A 6x6x6 root grid leaves each block 0.1 of reach from the origin, short of
    2*radius+margin=0.125, so the mirror-point stencil would leave the MeshBlock.
    InitSphereMask must reject that at startup (see module docstring)."""
    try:
        with pytest.raises(RuntimeError):
            testutils.run(_INPUT, ["sphere_mask/bc=non_slipping", "time/nlim=0"] +
                          [f"{k}=4" for k in _BLK])
    finally:
        testutils.cleanup()
