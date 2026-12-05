"""Exercise a double-precision collision_debris binary on one CPU rank.

Run python3 tst/collision_debris_dual_energy.py /path/to/athena.
Pass --baseline /path/to/original/athena to check scheme-off restart data.
Independent runs execute concurrently; --jobs sets how many (default 4).
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import time
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vis/python"))
from bin_convert import read_binary

# One MeshBlock, four ghost cells. Supply controlled planar initial data via
# AthenaK's own restart header without adding test-only code to the generator.
# The scheme requires 3D; the transverse extent is the minimum MeshBlock size.
NX, NT = 128, 4
SHAPE = (6, NT + 8, NT + 8, NX + 8)
ARAD = 3e12
C = 2.99792458e10
T_UNIT = 0.6 * 1.660538921e-24 * C**2 / 1.3806488e-16
DENSITY_UNIT = 7.56573325e-15 * T_UNIT**4 / (ARAD * C**2)
GAS_GAMMA = 5 / 3
X = (np.arange(NX + 8) - 3.5) / 64 - 1


def run(directory, exe, args, timeout=120):
    """Run athena; accept a run whose log is complete even if it hangs in MPI_Finalize."""
    directory.mkdir()
    log = directory / "stdout.txt"
    with open(log, "w") as out:
        proc = subprocess.Popen([exe, *args], cwd=directory, stdout=out,
                                stderr=subprocess.STDOUT, text=True)
        start = time.monotonic()
        while proc.poll() is None:
            text = log.read_text()
            if "zone-cycles/cpu_second" in text:
                time.sleep(1)  # outputs are written before this line
                proc.kill()
                proc.wait()
                return directory
            if time.monotonic() - start > timeout:
                proc.kill()
                proc.wait()
                raise RuntimeError(f"{directory.name}: timed out\n" + text)
            time.sleep(0.2)
    if proc.returncode:
        raise RuntimeError(log.read_text())
    return directory


def checkpoint(directory):
    return sorted((directory / "rst").glob("*.rst"))[-1].read_bytes()


def conserved(raw):
    nbytes = int(np.prod(SHAPE)) * 8
    assert int.from_bytes(raw[-nbytes-8:-nbytes], sys.byteorder) == nbytes
    return np.frombuffer(raw[-nbytes:], dtype=np.float64).reshape(SHAPE)


def seed_input(path):
    template = (ROOT / "inputs/grhydro/collision_debris.athinput").read_text()
    text = template.split("<output1>")[0].replace("<coord>\n", "<coord>\nminkowski = true\n")
    path.write_text(text + """
<output1>
file_type = bin
variable = hydro_w
dt = 10
<output2>
file_type = rst
dt = 10
<output3>
file_type = log
dt = 10
""")
    args = ["-i", path, "problem/user_hist=false", "hydro/nscalars=1", "time/nlim=0",
            "time/tlim=10", "time/cfl_number=0.65", "hydro/eos=lte_gas_rad",
            f"hydro/gamma={GAS_GAMMA}", f"problem/density_scale={DENSITY_UNIT}",
            "hydro/dfloor=1e-20", "hydro/pfloor=1e-24"]
    for axis, nx in enumerate((NX, NT, NT), 1):
        bc = "outflow" if axis == 1 else "periodic"
        args += [f"mesh/nx{axis}={nx}", f"meshblock/nx{axis}={nx}",
                 f"mesh/x{axis}min=-1", f"mesh/x{axis}max=1",
                 f"mesh/ix{axis}_bc={bc}", f"mesh/ox{axis}_bc={bc}"]
    return args


def initial_state(case, gamma, ideal):
    rho = np.ones_like(X)
    temperature = np.full_like(X, (3 * 1.015 / ARAD)**(1/3))
    v = 0.25 * X
    vy = vz = 0.0
    if case == "shock":
        rho[X >= 0] = 0.125
        temperature = np.where(X < 0, 2e-4, 3e-5)
        v[:] = 0
    elif case in ("contact", "cold"):
        # A gas-dominated and a radiation-dominated state in pressure balance.
        rho = np.where(X < 0, 10.0, 0.01)
        pressure = 1e-4
        temperature = np.minimum(pressure/rho, (3*pressure/ARAD)**0.25)
        for _ in range(8):
            temperature -= ((rho*temperature + ARAD*temperature**4/3 - pressure) /
                            (rho + 4*ARAD*temperature**3/3))
        v = -1e-4*X
    elif case == "fofc":
        v = 0.35 + 0.17 * np.sin(3 * X)
        transverse = 0.12 + 0.08 * np.sin(2*np.pi*(np.arange(NT + 8) - 3.5)/NT)
        vy, vz = transverse[None, :, None], transverse[:, None, None]
        temperature[:] = 2e-4

    # For gamma=4/3 compare both EOS at identical conserved states.
    er = ARAD * temperature**4 if gamma == 4/3 or not ideal else 0
    p = rho * temperature + er / 3
    e = rho * temperature / (gamma - 1) + er
    v2 = v*v + vy*vy + vz*vz
    lor = 1 / np.sqrt(1 - v2)
    u = np.zeros(SHAPE)
    u[0] = rho * lor
    u[1] = (rho + e + p) * lor**2 * v
    u[2] = (rho + e + p) * lor**2 * vy
    u[3] = (rho + e + p) * lor**2 * vz
    u[4] = -(e + lor**2*v2 * (rho * lor / (lor+1) + e + p))
    if ideal or gamma == 4/3:
        scalar = (gamma - 1) * e / rho**gamma
    else:
        scalar = np.log(temperature)/(gamma - 1) - np.log(rho) + 4*er/(3*rho*temperature)
    u[5] = u[0] * scalar
    if case == "cold":
        # Energy of the same flow with no internal energy: energy recovery floors
        # everywhere, while the scalar still carries the hot adiabat.
        u[4] = -(lor**2*v2 * rho * lor / (lor+1))
    return u, scalar


def temperature_from_energy(rho, e):
    t = np.minimum((e / ARAD)**0.25, e / (1.5 * rho))
    for _ in range(8):
        t -= (ARAD*t**4 + 1.5*rho*t - e) / (4*ARAD*t**3 + 1.5*rho)
    return t


def check(directory, exe, baseline, pool):
    args = seed_input(directory / "test.athinput")
    raw = checkpoint(run(directory / "seed", exe, args))
    header = raw[:-conserved(raw).nbytes]

    def evolve(name, case, gamma=GAS_GAMMA, ideal=False, dual=True, extra=()):
        """Start a run; the future yields the final 1D profiles and initial scalar."""
        state, scalar = initial_state(case, gamma, ideal)
        restart = directory / (name + ".rst")
        restart.write_bytes(header + state.tobytes())
        tlim = 8 if case == "shock" else 1.2

        def job():
            path = run(directory / name, exe, [
                "-r", restart, "time/nlim=-1", f"time/tlim={tlim}", f"hydro/gamma={gamma}",
                "hydro/eos=" + ("ideal" if ideal else "lte_gas_rad"),
                "problem/dual_energy=" + str(dual).lower(), *extra])
            data = read_binary(str(sorted((path / "bin").glob("*.bin"))[-1]))
            assert data["cycle"] > 0
            fields = {k: v[0][NT // 2, NT // 2].astype(float)
                      for k, v in data["mb_data"].items()}
            return fields, scalar
        return pool.submit(job)

    # Submit everything first, longest runs first, then check in order.
    baselines = {}
    if baseline:
        for eos in ("ideal", "lte_gas_rad"):
            settings = args + ["coord/minkowski=false", "time/nlim=3", f"hydro/eos={eos}",
                               "problem/density_scale=1e-6"]
            for axis in (1, 2, 3):
                settings += [f"mesh/x{axis}min=-64", f"mesh/x{axis}max=64"]
            baselines[eos] = (pool.submit(run, directory / ("original_" + eos), baseline,
                                          settings),
                              pool.submit(run, directory / ("disabled_" + eos), exe, settings))
    shock_run = evolve("shock", "shock", extra=["hydro/lte_temperature_inversion=halley"])
    alternate_shock_runs = {
        scheme: evolve(f"{scheme}_shock", "shock", extra=[
            f"hydro/lte_temperature_inversion={scheme}"])
        for scheme in ("analytic", "taylor_halley")}
    reference_run = evolve("conservative", "shock", dual=False)
    mixed_run = evolve("mixed", "exp")
    ideal53_run = evolve("ideal53", "exp", ideal=True)
    ideal43_run = evolve("ideal43", "exp", gamma=4/3, ideal=True)
    lte43_run = evolve("lte43", "exp", gamma=4/3)
    corrected_run = evolve("corrected", "fofc", extra=["hydro/dfloor=0.99999", "time/nlim=2"])
    floor_run = evolve("floor", "exp", extra=["time/nlim=3", "hydro/pfloor=0.002"])
    contact_run = evolve("contact", "contact", extra=["time/nlim=1", "time/integrator=rk1"])
    hot_run = evolve("hot", "contact", extra=["time/nlim=1", "time/integrator=rk1",
                                              "problem/de_eta=1e-3"])
    cold_runs = {fallback: evolve("cold_" + fallback, "cold", extra=[
        "time/nlim=1", "time/integrator=rk1", "problem/de_eta=1e-3",
        "problem/de_fallback=" + fallback]) for fallback in ("false", "true")}

    for eos, (a, b) in baselines.items():
        original = conserved(checkpoint(a.result()))
        disabled = conserved(checkpoint(b.result()))
        np.testing.assert_allclose(disabled, original, rtol=5e-14, atol=1e-28)
        print(eos, "disabled baseline max absolute difference",
              np.max(np.abs(disabled - original)), flush=True)

    exp, scalar = mixed_run.result()
    core = slice(32, 96)
    rho = exp["dens"][core]
    t = temperature_from_energy(rho, exp["eint"][core])
    ratio = ARAD * t**3 / (3*rho)
    entropy = 1.5*np.log(t) - np.log(rho) + 4*ratio
    assert np.all(ratio < 1)
    np.testing.assert_allclose(entropy, scalar[4], atol=2e-6, rtol=0)
    print("smooth expansion: initial pressure ratio 1.015, final", ratio.min(), ratio.max(),
          "maximum absolute entropy error", np.max(np.abs(entropy - scalar[4])), flush=True)

    try:
        gas, scalar = ideal53_run.result()
    except RuntimeError as error:
        if "lte_gas_rad" not in str(error):
            raise
        print("ideal-gas cases skipped: the generator requires lte_gas_rad", flush=True)
    else:
        np.testing.assert_allclose((GAS_GAMMA-1)*gas["eint"]/gas["dens"]**GAS_GAMMA,
                                   scalar[4], rtol=2e-6)
        gas, _ = ideal43_run.result()
        photons, _ = lte43_run.result()
        for k in gas:
            np.testing.assert_allclose(gas[k], photons[k], rtol=2e-6, atol=1e-12)
        print("ideal-gas adiabat and gamma=4/3 equivalence passed", flush=True)

    _, uniform = corrected_run.result()
    path = directory / "corrected"
    events = np.loadtxt(path / "debris.log", ndmin=2)
    assert events[-1, 7] > 0
    state = conserved(checkpoint(path))[:, 4:-4, 4:-4, 4:-4]
    np.testing.assert_allclose(state[5] / state[0], uniform[4], rtol=3e-12)
    print("FOFC marked cells", int(events[-1, 7]), "uniform entropy preserved", flush=True)

    floor_run.result()
    floor_count = np.loadtxt(directory / "floor/debris.log", ndmin=2)[-1, 7]
    # Entropy cells skip the energy-floor test; a restart keeps them unflagged.
    assert floor_count == 0
    print("FOFC marks with the energy-floor exemption", int(floor_count), flush=True)

    contact_run.result()
    events = np.loadtxt(directory / "contact/debris.log", ndmin=2)
    # A restart keeps the scalar, so no cell uses the energy equation.
    assert events[-1, -1] == 0
    print("initial pressure-balanced contact passed the shock detector", flush=True)
    hot, _ = hot_run.result()
    events = np.loadtxt(directory / "hot/debris.log", ndmin=2)
    # At rest e/tau ~ 1: de_eta sends every active cell to the energy equation.
    assert events[-1, -1] > 0 and events[-1, -1] % (NX*NT*NT) == 0
    print("de_eta: hot cells use the energy equation", int(events[-1, -1]), flush=True)
    cold = {k: future.result()[0]["eint"] / hot["eint"] for k, future in cold_runs.items()}
    # Energy recovery floors every cell of the cold state. Without de_fallback the gas
    # stays on the floor; with it the carried entropy restores the hot run's state.
    assert np.all(cold["false"] < 1e-10)
    np.testing.assert_allclose(cold["true"], 1.0, rtol=1e-12, atol=0)
    print("de_fallback: floored energy recovery restored from the scalar; without it",
          "e/e_hot <", cold["false"].max(), flush=True)

    shock, _ = shock_run.result()
    for scheme, future in alternate_shock_runs.items():
        alternate_shock, _ = future.result()
        for field in shock:
            np.testing.assert_allclose(alternate_shock[field], shock[field], rtol=2e-6,
                                       atol=1e-11, err_msg=f"{field} with {scheme}")
        print(f"{scheme} and halley agree on the shock profiles", flush=True)
    reference, _ = reference_run.result()
    # Plateau between the contact and right-moving shock, at t=8.
    downstream = (X[4:-4]/8 > 0.054) & (X[4:-4]/8 < 0.059)
    assert downstream.sum() >= 2
    upstream = 1.5*np.log(3e-5) - np.log(0.125) + 4*ARAD*(3e-5)**3/(3*0.125)
    jumps = []
    for f in (shock, reference):
        rho = f["dens"][downstream]
        t = temperature_from_energy(rho, f["eint"][downstream])
        s = 1.5*np.log(t) - np.log(rho) + 4*ARAD*t**3/(3*rho)
        jumps.append(np.mean(s) - upstream)
    assert min(jumps) > 10
    np.testing.assert_allclose(jumps[0], jumps[1], rtol=0.04)
    np.testing.assert_allclose(shock["eint"][downstream], reference["eint"][downstream], rtol=0.03)
    print("downstream entropy increase (dual, conservative)", *jumps, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("athena", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    with TemporaryDirectory() as temp, ThreadPoolExecutor(args.jobs) as executor:
        check(Path(temp), args.athena.resolve(),
              args.baseline.resolve() if args.baseline else None, executor)
