"""Run from a double-precision build directory configured with -DPROBLEM=gr_bhl."""

import math
from pathlib import Path
import subprocess

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
EXAMPLE = ROOT / "inputs/grhydro/gr_bhl_axisymmetric.athinput"


@pytest.fixture
def chart():
    path = Path("config.hpp")
    config = path.read_text() if path.exists() else ""
    if 'PROBLEM_GENERATOR "gr_bhl"' not in config:
        pytest.skip("Requires a gr_bhl build directory")
    harmonic = "CARTESIAN_HARMONIC_ENABLED 1" in config
    harmonic_time = harmonic or "HARMONIC_SLICED_KS_ENABLED 1" in config
    # Mesh radius and lapse at the Schwarzschild horizon, M = 1.
    return (1.0 if harmonic else 2.0), (0.5 if harmonic_time else 1 / math.sqrt(2))


@pytest.mark.parametrize("ntheta", [17, 32])
def test_meridional_rings(tmp_path, chart, ntheta):
    """Resolve a density step with nearest-cell samples, including the equator."""
    radius, alpha = chart
    # Put the cavity boundary at the horizon. The Lorentz ceiling makes the
    # exterior cells in this stencil start at rest in the normal frame too.
    text = EXAMPLE.read_text().replace("<problem>", "<problem>\nwind_rmin = 2.0")
    input_file = tmp_path / "step.athinput"
    input_file.write_text(text)
    subprocess.run(
        ["src/athena", "-i", str(input_file), "-d", str(tmp_path), "time/nlim=0",
         "problem/v_inf=0", "hydro/gamma_max=1.01", "problem/flux_ninterp=1",
         f"problem/flux_ntheta={ntheta}"], check=True,
    )
    hst = tmp_path / "gr_bhl_axisymmetric.user.flux0.hst"
    assert f"# nangles={ntheta}\n" in hst.read_text()
    row = np.loadtxt(hst, ndmin=2)[0]
    edges = np.linspace(0., np.pi, ntheta + 1)
    theta = (edges[:-1] + edges[1:]) / 2
    # Finest spacing in the example is M/4. Assign each midpoint to its cell.
    x, r = radius * np.cos(theta), radius * np.sin(theta)
    xc, rc = (np.floor(4 * np.array([x, r])) + 0.5) / 4
    density = np.where(np.hypot(xc, rc) < radius, 1.e-8, 1.)
    domega = -2 * np.pi * np.diff(np.cos(edges))
    # u^r = -alpha for the normal observer at r_BL = 2.
    assert row[2] == pytest.approx(4 * alpha * (density @ domega), rel=1.e-12)
    assert abs(row[5]) < 1.e-13  # pressure forces cancel between opposite rings
    np.testing.assert_array_equal(row[[4, 6, 7]], 0.)


def test_meridional_fluxes(tmp_path, chart):
    """Check normalization, symmetry and angular resolution in evolving BHL."""
    _, alpha = chart
    horizons = []
    for ntheta in (128, 512):
        out = tmp_path / str(ntheta)
        out.mkdir()
        subprocess.run(
            ["src/athena", "-i", str(EXAMPLE), "-d", str(out), "time/tlim=8",
             f"problem/flux_ntheta={ntheta}"], check=True,
        )
        for n in range(5):
            hst = out / f"gr_bhl_axisymmetric.user.flux{n}.hst"
            data = np.loadtxt(hst)
            assert np.isfinite(data).all()
            np.testing.assert_array_equal(data[:, [4, 6, 7]], 0.)
            if data.shape[1] == 14:  # Harmonic-sliced KS also reports harmonic fluxes.
                np.testing.assert_array_equal(data[:, [10, 12, 13]], 0.)
                np.testing.assert_allclose(data[:, 2:4], data[:, 8:10],
                                           atol=1.e-11, rtol=1.e-12)
            if n == 0:
                mdot = 16 * np.pi * alpha * 1.e-8
                assert data[0, 2] == pytest.approx(mdot, rel=1.e-12, abs=0.)
                assert data[-1, 0] == 8.
                horizons.append(data[-1, [2, 3, 5]])
    np.testing.assert_allclose(*horizons, rtol=1.e-3)
