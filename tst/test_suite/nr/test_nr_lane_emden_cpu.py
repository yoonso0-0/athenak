"""Run with an AthenaK build configured using -DPROBLEM=hydro/lane_emden."""

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "inputs/hydro/lane_emden.athinput"
GRID = ["mesh/nx1=24", "mesh/nx2=24", "mesh/nx3=12",
        "meshblock/nx1=12", "meshblock/nx2=12", "meshblock/nx3=6"]

sys.path.insert(0, str(ROOT / "vis/python"))
from bin_convert import read_binary  # noqa: E402


@pytest.fixture(scope="module")
def lane_emden_exe():
    override = os.environ.get("ATHENAK_LANE_EMDEN_EXE")
    exe = Path(override).resolve() if override else ROOT / "tst/build/src/athena"
    if not exe.is_file() and not override:
        pytest.skip("Requires an AthenaK Lane-Emden build")
    config = subprocess.check_output([str(exe), "-c"], text=True)
    if not any(line.strip().split() == ["Problem", "generator:", "hydro/lane_emden"]
               for line in config.splitlines()):
        if override:
            pytest.fail("ATHENAK_LANE_EMDEN_EXE must use -DPROBLEM=hydro/lane_emden")
        pytest.skip("Requires -DPROBLEM=hydro/lane_emden")
    return exe


def run_star(exe, work, *options):
    command = [str(exe), *options]
    result = subprocess.run(command, cwd=work, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return np.loadtxt(work / "lane_emden.hydro.hst")


def snapshots(work):
    return sorted((work / "bin").glob("*.bin"))


@pytest.mark.parametrize(("solver", "recon", "fofc"),
                         [("llf", "plm", "true"), ("hllc", "ppm4", "false")])
def test_lane_emden_is_static(lane_emden_exe, tmp_path, solver, recon, fofc):
    history = run_star(lane_emden_exe, tmp_path, "-i", INPUT, *GRID,
                       "problem/companion_mass_ratio=0", "time/tlim=0.5",
                       "output2/dt=0.25", "output1/data_format=%24.16e",
                       f"hydro/rsolver={solver}", f"hydro/reconstruct={recon}",
                       f"hydro/fofc={fofc}")
    assert history[-1, 0] == 0.5
    assert np.all(history[:, 7:10] == 0.0)
    files = snapshots(tmp_path)
    initial = read_binary(files[0])["mb_data"]
    final = read_binary(files[-1])
    assert final["time"] == 0.5
    for var in initial:
        np.testing.assert_array_equal(final["mb_data"][var], initial[var], err_msg=var)


def test_lane_emden_responds_to_tides(lane_emden_exe, tmp_path):
    history = run_star(lane_emden_exe, tmp_path, "-i", INPUT, *GRID,
                       "problem/companion_mass_ratio=1.e-5", "time/tlim=0.5",
                       "output2/dt=-1", "output1/data_format=%24.16e")
    assert history[-1, 0] == 0.5
    assert np.all(np.isfinite(history))
    assert np.sum(history[-1, 7:10]) > 0.0


def gas_plus_potential_energy(filename):
    snap = read_binary(filename)
    fields = snap["mb_data"]
    total = 0.0
    for m, edges in enumerate(snap["mb_geometry"]):
        rho = fields["dens"][m].astype(np.float64)
        nz, ny, nx = rho.shape
        centers = [lo + (np.arange(n) + 0.5)*(hi - lo)/n
                   for lo, hi, n in zip(edges[::2], edges[1::2], (nx, ny, nz))]
        z, y, x = np.meshgrid(*centers[::-1], indexing="ij", sparse=True)
        radius = np.sqrt(x*x + y*y + z*z)
        # This test uses R = rho_c = G = 1 and the potential zero at R.
        depth = np.where(radius < 1.0, np.sinc(radius), 1.0/np.maximum(radius, 1.0) - 1.0)
        potential = -(4.0/np.pi)*depth
        speed_squared = sum(fields["vel" + axis][m].astype(np.float64)**2
                            for axis in "xyz")
        volume = np.prod((edges[1::2] - edges[::2]) / (nx, ny, nz))
        total += volume*np.sum(fields["eint"][m] + rho*(0.5*speed_squared + potential))
    return total


def test_lane_emden_restart_conserves_energy_with_fofc(lane_emden_exe, tmp_path):
    deck = tmp_path / "closed.athinput"
    deck.write_text(INPUT.read_text() + "\n<output3>\nfile_type = log\ndt = 0.01\n"
                    "\n<output4>\nfile_type = rst\ndt = 100\n")
    boundary = [f"mesh/{side}x{axis}_bc=reflect" for axis in (1, 2, 3) for side in "io"]
    # Uneven domain extents exercise shared faces with non-binary grid spacings.
    forced = tmp_path / "forced"
    forced.mkdir()
    history = run_star(lane_emden_exe, forced, "-i", deck, *GRID, *boundary,
                       "mesh/x1min=-1.51", "mesh/x2max=1.62", "time/tlim=0.8",
                       "output2/dt=0.4", "output1/data_format=%24.16e")
    assert history[-1, 0] == 0.8
    checkpoint = sorted((forced / "rst").glob("*.rst"))[-1]
    free = tmp_path / "free"
    free.mkdir()
    resumed = run_star(lane_emden_exe, free, "-r", checkpoint,
                       "problem/companion_mass_ratio=0", "time/tlim=1.6")
    assert resumed[-1, 0] == 1.6
    events = np.loadtxt(free / "lane_emden.log", ndmin=2)
    assert np.sum(events[:, -1]) > 0  # Exercise the actual face replacements.
    assert np.all(events[:, 1:4] == 0)  # No EOS floor interventions.
    np.testing.assert_allclose(resumed[:, 2], history[-1, 2], rtol=1.e-12, atol=0)
    # Binary snapshots contain float32 fields even in a double-precision build.
    before = gas_plus_potential_energy(snapshots(forced)[-1])
    after = gas_plus_potential_energy(snapshots(free)[-1])
    np.testing.assert_allclose(after, before, rtol=1.e-7, atol=0)
