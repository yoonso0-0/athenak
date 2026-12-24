"""Meridional GR hydro tests using the built-in problem generators."""

import math
import subprocess

import numpy as np
import pytest


def run(tmp_path, problem, *overrides):
    subprocess.run(
        ["./athena", "-i", f"inputs/{problem}.athinput", "-d", str(tmp_path),
         *overrides],
        check=True,
    )


def test_uniform(tmp_path):
    """Pressure balance at the axis and across two static refinement levels."""
    run(tmp_path, "gr_axisymmetric")
    data = np.loadtxt(tmp_path / "tab/uniform.hydro_w.00001.tab")
    assert data[:, 2].min() == pytest.approx(0.0625)
    expected = np.array([1.0, 0.75, 0.0, 0.0, 0.3])
    assert np.max(np.abs(data[:, -5:] - expected)) < 1.0e-10
    history = np.loadtxt(tmp_path / "uniform.hydro.hst")
    # rho u^t times the full cylinder volume, independent of the dummy z width.
    np.testing.assert_allclose(history[:, 2], 1.25 * math.pi * 8**2 * 16, rtol=1e-12)


def test_radial_shock(tmp_path):
    """Test refluxing with a moving radial discontinuity and nonzero axial flux."""
    run(tmp_path, "gr_axisymmetric", "mesh/ox2_bc=reflect", "problem/shock_dir=2",
        "problem/xshock=1.875", "problem/ul=0", "problem/ur=0",
        "problem/wl=0.6", "problem/wr=0.6", "problem/pr=0.05", "problem/dr=0.5")
    history = np.loadtxt(tmp_path / "uniform.hydro.hst")
    assert history[-1, 4] > 0.0  # outward radial momentum
    # Mass, axial momentum and energy are conserved in this closed domain.
    columns = [2, 3, 6]
    np.testing.assert_allclose(history[-1, columns], history[0, columns], rtol=1e-12)


def test_bondi(tmp_path):
    """Convergence of the volume-weighted error, including the excision boundary."""
    for nx in (32, 64, 128):
        run(tmp_path, "gr_bondi_axisymmetric", f"mesh/nx1={nx}", f"mesh/nx2={nx // 2}")
    errors = np.loadtxt(tmp_path / "bondi_axisymmetric-errs.dat")
    np.testing.assert_array_equal(errors[:, 0], [32, 64, 128])
    assert np.isfinite(errors).all()
    assert (errors[1:, 4] < 0.65 * errors[:-1, 4]).all()
    assert (errors[:, 9] == 0).all()  # no azimuthal momentum
