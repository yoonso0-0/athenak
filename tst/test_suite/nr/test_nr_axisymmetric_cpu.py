"""Newtonian meridional hydro with the built-in problem generators."""

from pathlib import Path
import subprocess

import numpy as np
import pytest


def run(tmp_path, problem, *overrides):
    subprocess.run(
        ["./athena", "-i", str(problem), "-d", str(tmp_path), *overrides],
        check=True,
    )


UNIFORM = "inputs/nr_axisymmetric.athinput"


@pytest.mark.parametrize("recon", ["plm", "ppm4_cyl"])
def test_uniform(tmp_path, recon):
    """Pressure balance on the axis and across two static refinement levels."""
    run(tmp_path, UNIFORM, f"hydro/reconstruct={recon}")
    data = np.loadtxt(tmp_path / "tab/uniform.hydro_w.00001.tab")
    assert data[:, 2].min() == pytest.approx(0.0625)
    assert np.max(np.abs(data[:, -5:] - [1., 0.6, 0., 0., 0.3])) < 1.e-12
    hst = np.loadtxt(tmp_path / "uniform.hydro.hst")
    np.testing.assert_allclose(hst[:, 2], np.pi * 8**2 * 16, rtol=1.e-12)
    np.testing.assert_array_equal(hst[:, 5], 0.)


@pytest.mark.parametrize("recon", ["plm", "ppm4_cyl"])
def test_radial_shock(tmp_path, recon):
    """A radial pressure jump moves through a coarse/fine interface."""
    run(tmp_path, UNIFORM, f"hydro/reconstruct={recon}",
        "mesh/ox2_bc=reflect", "problem/shock_dir=2",
        "problem/xshock=1.875", "problem/ul=0", "problem/ur=0",
        "problem/wl=0.6", "problem/wr=0.6", "problem/pr=0.05", "problem/dr=0.5")
    hst = np.loadtxt(tmp_path / "uniform.hydro.hst")
    assert hst[-1, 4] > 0.0
    # Closed cylinder with periodic ends. Mass, axial momentum and energy.
    columns = [2, 3, 6]
    np.testing.assert_allclose(hst[-1, columns], hst[0, columns], rtol=1.e-12)


@pytest.mark.parametrize("solver", ["hllc", "hlle"])
@pytest.mark.parametrize("recon,nr", [("ppm4", 128), ("ppm4_cyl", 512)])
def test_cylindrical_noh(tmp_path, solver, recon, nr):
    """Cold radial inflow shocks at the reflecting axis (Noh 1987)."""
    run(tmp_path, UNIFORM, "mesh_refinement/refinement=none", "mesh/nx1=8",
        f"mesh/nx2={nr}", f"meshblock/nx2={nr}", "hydro/gamma=1.6666666666666667",
        f"hydro/reconstruct={recon}", f"hydro/rsolver={solver}", "problem/shock_dir=2",
        "problem/ul=-1", "problem/ur=-1", "problem/pl=1.e-6", "problem/pr=1.e-6")
    data = np.loadtxt(tmp_path / "tab/uniform.hydro_w.00001.tab")
    assert np.isfinite(data).all()
    radius, rho, vr, eint = data[:, [2, 3, 5, 7]].T
    # For gamma=5/3 the strong shock moves at 1/3. Check the innermost
    # rings separately since their volume vanishes quadratically with dx2.
    assert radius[vr > -0.5].max() == pytest.approx(2./3., abs=8./nr)
    np.testing.assert_allclose(rho[:4], 16., rtol=0.15)
    np.testing.assert_allclose(eint[:4]*(2./3.), 16./3., rtol=0.05)
    assert np.max(np.abs(vr[:4])) < 0.02


@pytest.mark.parametrize("vr", [-1., 1.])
def test_axis_pressure(tmp_path, vr):
    """One Euler step with known reflected LLF stress, including expansion."""
    dt, dr, p = 0.01, 0.5, 0.1
    run(tmp_path, UNIFORM, "mesh_refinement/refinement=none", "mesh/nx1=8",
        "time/integrator=rk1", f"time/tlim={dt}", "hydro/fofc=false",
        "hydro/reconstruct=dc", "hydro/rsolver=llf", "problem/shock_dir=2",
        f"problem/ul={vr}", f"problem/ur={vr}")
    data = np.loadtxt(tmp_path / "tab/uniform.hydro_w.00001.tab")
    # The reflected jump in radial momentum is 2 v_R at unit density.
    speed = abs(vr) + np.sqrt(4./3.*p)
    p_axis = max(0., p + vr**2 - speed*vr)
    p_source = (2.*p + p_axis)/3.
    expected = vr - 2.*dt/dr*(vr**2 + p - p_source)
    assert data[0, 3]*data[0, 5] == pytest.approx(expected, abs=1.e-13)


@pytest.mark.parametrize("rate", [-1., 1.])
def test_cylindrical_expansion(tmp_path, rate):
    """Check the axis and radial block interfaces before outer signals arrive."""
    problem = "inputs/nr_cylindrical_expansion.athinput"
    run(tmp_path, problem, f"problem/expansion_rate={rate}")
    initial, final = [np.loadtxt(f) for f in sorted((tmp_path / "tab").glob("*.tab"))]
    dr = 8./128
    r = initial[:, 2]
    centroid = r + dr**2/(12*r)
    assert r.min() == pytest.approx(dr/2)
    np.testing.assert_allclose(initial[:, 5], rate*centroid, rtol=1.e-13)
    b = 1. + 0.25*rate
    inner = r < 4.
    np.testing.assert_allclose(final[inner, 3], b**-2, rtol=1.e-4)
    np.testing.assert_allclose(final[inner, 5], rate*centroid[inner]/b, atol=2.e-5)


def test_reject_planar_ppm_cyl(tmp_path):
    with pytest.raises(subprocess.CalledProcessError):
        run(tmp_path, UNIFORM, "coord/axisymmetric=false", "hydro/reconstruct=ppm4_cyl")


@pytest.mark.parametrize("eos", ["ideal", "isothermal"])
@pytest.mark.parametrize("recon", ["ppm4", "ppm4_cyl"])
def test_bondi(tmp_path, eos, recon):
    """Volume-weighted errors against the steady solution with a fixed mask."""
    problem = Path("inputs/nr_bondi_axisymmetric.athinput")
    if eos == "isothermal":
        text = problem.read_text().replace("gamma = 1.3333333333333333",
                                           "iso_sound_speed = 1.0")
        problem = tmp_path / "iso.athinput"
        problem.write_text(text.replace("ideal", "isothermal").replace("hllc", "hlle"))
    for nx in (32, 64, 128):
        run(tmp_path, problem, f"mesh/nx1={nx}", f"mesh/nx2={nx // 2}",
            f"hydro/reconstruct={recon}")
    errors = np.loadtxt(tmp_path / "bondi_axisymmetric-errs.dat")
    np.testing.assert_array_equal(errors[:, 0], [32, 64, 128])
    assert np.isfinite(errors).all()
    assert (errors[1:, 4] < 0.85 * errors[:-1, 4]).all()
    assert (errors[1:, 6] < 0.55 * errors[:-1, 6]).all()
    assert (errors[:, 9] == 0.).all()
