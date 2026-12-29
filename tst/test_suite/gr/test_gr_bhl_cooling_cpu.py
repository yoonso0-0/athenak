"""Single-block cooling checks for a double-precision -DPROBLEM=gr_bhl build."""

from pathlib import Path
import subprocess

import numpy as np
import pytest


INPUT = Path(__file__).resolve().parents[2] / "inputs/gr_bhl_cooling.athinput"
# The suite runs in build/src, while standalone pytest runs in build.
BUILD = Path.cwd().parent if Path.cwd().name == "src" else Path.cwd()
GAMMA = 4 / 3
CS_INF = 0.051234567891
TAU = 2.0


@pytest.fixture(scope="module", autouse=True)
def chart():
    path = BUILD / "config.hpp"
    config = path.read_text() if path.exists() else ""
    if ('PROBLEM_GENERATOR "gr_bhl"' not in config or
            "SINGLE_PRECISION_ENABLED 1" in config):
        pytest.skip("Requires a double-precision gr_bhl build directory")
    harmonic = "CARTESIAN_HARMONIC_ENABLED 1" in config
    return harmonic, harmonic or "HARMONIC_SLICED_KS_ENABLED 1" in config


def run(out, *args, extra="", restart=None, error=None):
    out.mkdir(exist_ok=True)
    if restart is None:
        inp = out / "test.in"
        inp.write_text(INPUT.read_text() + "\n" + extra + "\n")
        source = ["-i", str(inp)]
    else:
        source = ["-r", str(restart)]
    result = subprocess.run([str(BUILD / "src/athena"), *source, "-d", str(out), *args],
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if error is None:
        assert result.returncode == 0, result.stdout
    else:
        assert result.returncode != 0 and error in result.stdout, result.stdout


def epsilon(cs):
    return cs**2 / (GAMMA * (GAMMA - 1 - cs**2))


def history(out):
    file = out / "cooling.user.cooling-0.hst"
    header = file.read_text()
    for i, label in enumerate(["Lcool", "Lloss", "Lheat"], start=3):
        assert f"[{i}]={label}" in header
    data = np.loadtxt(file, ndmin=2)
    assert data.shape[1] == 5 and np.isfinite(data).all()
    np.testing.assert_allclose(data[:, 2], data[:, 3] - data[:, 4], atol=1e-13,
                               rtol=1e-12)
    return data


def test_cooling_rings(tmp_path, chart):
    """Hot floor gas inside r=3 and a colder static wind outside it."""
    run(tmp_path, "time/nlim=0", "hydro/dfloor=0.01", "hydro/pfloor=3.33e-5",
        extra="cooling_cs_target = 0.06")
    harmonic, harmonic_time = chart
    x, y = np.meshgrid(np.arange(-7.5, 8), np.arange(0.5, 8))
    s = np.hypot(x, y)
    r = s + int(harmonic)
    # Unit spacing. In harmonic spatial coordinates sqrt(-g) = (r/s)^2.
    weight = 2 * np.pi * y * (r / s)**2 / TAU
    # -u_t is the lapse for a normal observer and sqrt(1-2/r) for static gas.
    q = 2 / r
    lapse = 1 / np.sqrt((1 + q) * (1 + q**2 if harmonic_time else 1))
    hot, cold = (r > 2) & (r < 3), (r >= 3) & (r < 6)
    target = epsilon(0.06)
    loss = (weight[hot] * lapse[hot]).sum() * (3.33e-5 / (GAMMA - 1) - 0.01 * target)
    heat = (weight[cold] * np.sqrt(1 - q[cold])).sum() * (target - epsilon(CS_INF))
    np.testing.assert_allclose(history(tmp_path)[0, 2:], [loss - heat, loss, heat],
                               rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("cs_target", [CS_INF, 0.03])
def test_relaxation(tmp_path, cs_target):
    """At large radii the stationary wind obeys d(eps-eps*)/dt = -(eps-eps*)/tau."""
    # All centers lie at r > 7e8 M. The time limit sets one RK2 step.
    run(tmp_path, "mesh/x1min=-8e9", "mesh/x1max=8e9", "mesh/x2max=8e9",
        "time/tlim=0.2", "output2/variable=hydro_w",
        extra=f"cooling_cs_target = {cs_target}")
    w = np.loadtxt(tmp_path / "tab/cooling.hydro_w.00001.tab")
    eps = w[:, -1] / w[:, 3]
    target = epsilon(cs_target)
    excess = epsilon(CS_INF) - target
    z = 0.2 / TAU
    np.testing.assert_allclose(eps, target + excess * (1 - z + z**2 / 2), rtol=1e-9)
    np.testing.assert_allclose(eps, target + excess * np.exp(-z), rtol=1e-9,
                               atol=abs(excess) * z**3 / 6)


def test_moving_source(tmp_path, chart):
    """Subtract identical RK1 hydro updates to isolate the covariant four-force."""
    off, on = tmp_path / "off", tmp_path / "on"
    args = ["time/integrator=rk1", "problem/v_inf=0.6"]
    run(off, *args, "problem/cooling_tau=0")
    assert not list(off.glob("*.user.cooling*.hst"))
    run(on, *args, extra="cooling_cs_target = 0.08")
    initial = np.loadtxt(on / "tab/cooling.hydro_u.00000.tab")
    # Use wind cells outside the cavity. D = sqrt(-g) rho u^t, rho = 1.
    wind = np.abs(initial[:, 2]) > 4
    s = np.hypot(initial[wind, 2], 0.5)
    sqrt_g = (1 + int(chart[0]) / s)**2
    d, mx, my, mz, energy = initial[wind, 3:].T
    eps = epsilon(CS_INF)
    pressure = (GAMMA - 1) * eps
    # Invert T^t_nu + rho u^t delta^t_nu for the covariant velocity.
    u_lower = np.array([mx, my, mz, energy - d - sqrt_g * pressure])
    u_lower /= d * (1 + GAMMA * eps)
    dt = history(on)[0, 1]
    expected = -dt * sqrt_g * (eps - epsilon(0.08)) / TAU * u_lower
    hydro, heated = [np.loadtxt(p / "tab/cooling.hydro_u.00001.tab")[wind, 3:]
                     for p in (off, on)]
    np.testing.assert_allclose(heated[:, 0], hydro[:, 0], atol=1e-13, rtol=0)
    np.testing.assert_allclose((heated - hydro)[:, 1:], expected.T, atol=1e-13,
                               rtol=1e-10)


def test_equilibrium_restart(tmp_path):
    """The omitted target follows the full-precision sound speed through a restart."""
    run(tmp_path, "problem/wind_rmin=2", "time/nlim=3",
        extra="<output3>\nfile_type = rst\ndcycle = 2")
    full = history(tmp_path)
    np.testing.assert_allclose(full[0, 2:], 0, atol=1e-11)
    out = tmp_path / "resumed"
    run(out, restart=tmp_path / "rst/cooling.00001.rst")
    np.testing.assert_allclose(history(out)[-1], full[-1], rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("args, extra, error", [
    (["problem/cooling_tau=-1"], "", "cooling_tau must be nonnegative"),
    (["problem/cooling_tau=nan"], "", "cooling_tau must be a finite number"),
    ([], "cooling_cs_target = 0.6", "cooling_cs_target^2 < gamma-1"),
    ([], "<hydro_srcterms>\nrel_cooling = true\ncrate_rel = 1",
     "gr_bhl does not support"),
    ([], "<hydro_srcterms>\nism_cooling = true\nhrate = 1",
     "gr_bhl does not support"),
])
def test_invalid_cooling(tmp_path, args, extra, error):
    run(tmp_path, *args, extra=extra, error=error)
