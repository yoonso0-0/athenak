"""Run from a double-precision -DPROBLEM=hydro/bhl_wind_tunnel build."""

from pathlib import Path
import subprocess

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "inputs/hydro/bhl_wind_tunnel_axisymmetric.athinput"


@pytest.fixture(autouse=True)
def require_bhl():
    path = Path("config.hpp")
    config = path.read_text() if path.exists() else ""
    if 'PROBLEM_GENERATOR "hydro/bhl_wind_tunnel"' not in config:
        pytest.skip("Requires the Newtonian BHL build directory")


def simulate(out, *args, problem=EXAMPLE):
    out.mkdir(exist_ok=True)
    subprocess.run(["src/athena", "-i", str(problem), "-d", str(out), *args],
                   check=True)
    return {p.name.split(".")[-2]: np.loadtxt(p, ndmin=2)
            for p in out.glob("*.hst")}


@pytest.mark.parametrize("ntheta", [17, 32])
@pytest.mark.parametrize("recon", ["ppm4", "ppm4_cyl"])
def test_arc(tmp_path, ntheta, recon):
    """Nearest-cell ring samples straddling the discontinuity at the mask."""
    radius = 0.101
    hst = simulate(tmp_path, "time/nlim=0", "sphere_mask/vel_r=3",
                   f"problem/flux_radii={radius}", "problem/flux_ninterp=1",
                   f"problem/flux_ntheta={ntheta}", f"hydro/reconstruct={recon}")
    header = (tmp_path / "BHLAxisymmetric.user.flux0.hst").read_text()
    assert f"# nangles={ntheta}\n" in header
    assert "# symmetry_factor=1\n" in header
    edges = np.linspace(0., np.pi, ntheta + 1)
    theta = 0.5 * (edges[1:] + edges[:-1])
    normal = np.array([np.cos(theta), np.sin(theta)])
    # Finest spacing is 1/64. Inside the mask only, s=1 and v=3 rhat_cell.
    centers = (np.floor(64 * radius * normal) + 0.5) / 64
    r = np.linalg.norm(centers, axis=0)
    tagged = r < 0.1
    assert 0 < tagged.sum() < ntheta
    # Membership always uses cell centers. The cylindrical scheme samples
    # the prescribed wind direction at the annular centroid.
    if recon == "ppm4_cyl":
        centers[1] += 1. / (12 * 64**2 * centers[1])
    vr = 3 * (centers * normal).sum(axis=0) / np.linalg.norm(centers, axis=0)
    area = -2 * np.pi * radius**2 * np.diff(np.cos(edges))
    expected = np.sum((area * vr)[tagged])
    # Uniform ambient flow cancels between opposite rings.
    np.testing.assert_allclose(hst["flux0"][0, 2:4], expected, rtol=1.e-12)
    # Mask cells are included in hydro totals and excluded from user histories.
    x = (np.arange(-16, 16) + 0.5) / 64
    rad = (np.arange(16)[:, None] + 0.5) / 64
    mask_volume = np.sum(2 * np.pi * rad * (np.hypot(x, rad) < 0.1)) / 64**2
    assert hst["hydro"][0, 2] == pytest.approx(4 * np.pi, rel=1.e-12)
    assert hst["domain"][0, 2] == pytest.approx(4 * np.pi - mask_volume, rel=1.e-12)
    assert hst["domain"][0, 4] == 0.


@pytest.mark.parametrize("recon", ["ppm4", "ppm4_cyl"])
def test_matched_fluxes(tmp_path, recon):
    """Compare with the full 3D SMR run described in inputs/hydro/axisymmetric.md."""
    ref = [[-0.867867375, -2.21269137], [-1.17685121, -3.08351005]]
    fluxes = []
    for ntheta in (128, 512):
        hst = simulate(tmp_path / str(ntheta), "time/tlim=0.1",
                       f"problem/flux_ntheta={ntheta}", f"hydro/reconstruct={recon}")
        assert all(np.isfinite(data).all() for data in hst.values())
        flux = np.array([hst["flux0"], hst["flux1"]])
        np.testing.assert_array_equal(flux[:, :, 5:7], 0.)
        np.testing.assert_allclose(flux[:, 0, 2:], 0., atol=1.e-13)
        assert (flux[:, -1, 0] == 0.1).all()
        fluxes.append(flux[:, -1, [2, 4]])
        np.testing.assert_allclose(fluxes[-1], ref, rtol=0.005)
    np.testing.assert_allclose(*fluxes, rtol=0.001)


@pytest.mark.parametrize("bc", ["reflecting", "non_slipping", "spherical_wind"])
@pytest.mark.parametrize("recon", ["ppm4", "ppm4_cyl"])
def test_isothermal(tmp_path, bc, recon):
    text = EXAMPLE.read_text().replace("eos = ideal", "eos = isothermal")
    text = text.replace("gamma = 1.6666666666666667", "iso_sound_speed = 1.0")
    problem = tmp_path / "iso.athinput"
    problem.write_text(text.replace("hllc", "hlle"))
    hst = simulate(tmp_path, f"sphere_mask/bc={bc}", "sphere_mask/vel_r=4",
                   "time/tlim=0.05", f"hydro/reconstruct={recon}", problem=problem)
    assert all(np.isfinite(data).all() for data in hst.values())
    assert hst["flux0"].shape[1] == 8  # no internal energy
    assert (hst["domain"][-1, 4] > 0.) == (bc == "spherical_wind")
    np.testing.assert_array_equal(hst["hydro"][:, 5], 0.)


@pytest.mark.parametrize("override", ["mesh/ix2_bc=outflow", "mesh/x3max=1.0",
                                      "problem/flux_ntheta=1", "problem/flux_ninterp=10",
                                      "coord/axisymmetric=false"])
def test_reject_invalid_setup(tmp_path, override):
    with pytest.raises(subprocess.CalledProcessError):
        simulate(tmp_path, "time/nlim=0", override)
