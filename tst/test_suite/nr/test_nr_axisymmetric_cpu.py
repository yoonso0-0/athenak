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


def test_uniform(tmp_path):
    """Pressure balance on the axis and across two static refinement levels."""
    run(tmp_path, UNIFORM)
    data = np.loadtxt(tmp_path / "tab/uniform.hydro_w.00001.tab")
    assert data[:, 2].min() == pytest.approx(0.0625)
    assert np.max(np.abs(data[:, -5:] - [1., 0.6, 0., 0., 0.3])) < 1.e-12
    hst = np.loadtxt(tmp_path / "uniform.hydro.hst")
    np.testing.assert_allclose(hst[:, 2], np.pi * 8**2 * 16, rtol=1.e-12)
    np.testing.assert_array_equal(hst[:, 5], 0.)


def test_radial_shock(tmp_path):
    """A radial pressure jump moves through a coarse/fine interface."""
    run(tmp_path, UNIFORM, "mesh/ox2_bc=reflect", "problem/shock_dir=2",
        "problem/xshock=1.875", "problem/ul=0", "problem/ur=0",
        "problem/wl=0.6", "problem/wr=0.6", "problem/pr=0.05", "problem/dr=0.5")
    hst = np.loadtxt(tmp_path / "uniform.hydro.hst")
    assert hst[-1, 4] > 0.0
    # Closed cylinder with periodic ends. Mass, axial momentum and energy.
    columns = [2, 3, 6]
    np.testing.assert_allclose(hst[-1, columns], hst[0, columns], rtol=1.e-12)


@pytest.mark.parametrize("eos", ["ideal", "isothermal"])
def test_bondi(tmp_path, eos):
    """Volume-weighted errors against the steady solution with a fixed mask."""
    problem = Path("inputs/nr_bondi_axisymmetric.athinput")
    if eos == "isothermal":
        text = problem.read_text().replace("gamma = 1.3333333333333333",
                                           "iso_sound_speed = 1.0")
        problem = tmp_path / "iso.athinput"
        problem.write_text(text.replace("ideal", "isothermal").replace("hllc", "hlle"))
    for nx in (32, 64, 128):
        run(tmp_path, problem, f"mesh/nx1={nx}", f"mesh/nx2={nx // 2}")
    errors = np.loadtxt(tmp_path / "bondi_axisymmetric-errs.dat")
    np.testing.assert_array_equal(errors[:, 0], [32, 64, 128])
    assert np.isfinite(errors).all()
    assert (errors[1:, 4] < 0.85 * errors[:-1, 4]).all()
    assert (errors[1:, 6] < 0.55 * errors[:-1, 6]).all()
    assert (errors[:, 9] == 0.).all()
