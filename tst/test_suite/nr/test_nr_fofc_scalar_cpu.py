"""Passive scalars must follow the mass flux that FOFC puts on the faces it corrects."""

from pathlib import Path
import subprocess

import numpy as np
import pytest
import test_suite.testutils  # noqa: F401  (adds vis/python to the path)
import bin_convert

INPUT = Path("inputs/fofc_scalar.athinput")

pytestmark = [
    pytest.mark.parametrize("fluid", ["hydro", "mhd"]),
    pytest.mark.parametrize("axis", [1, 2, 3]),
]


def run(tmp_path, fluid, axis, *overrides):
    """Run along one axis of a 3D mesh. Returns the scalar in every dump."""
    text = INPUT.read_text()
    if fluid == "mhd":
        text = text.replace("<hydro>", "<mhd>").replace("= hydro_w", "= mhd_w_bcc")
    problem = tmp_path / "problem.athinput"
    problem.write_text(text)
    subprocess.run(
        ["./athena", "-i", str(problem), "-d", str(tmp_path), f"mesh/nx{axis}=64",
         f"problem/shock_dir={axis}", *overrides],
        check=True,
    )
    # columns: cycle, dfloor, efloor, tfloor, vceil, fail, c2p_it, fofc
    log = np.loadtxt(tmp_path / "fofc_scalar.log", ndmin=2)
    assert log[:, 7].sum() > 0, "FOFC was never used"
    assert log[:, 1].sum() == 0, "the density floor also changes the scalar"
    dumps = sorted((tmp_path / "bin").glob("*.bin"))
    assert len(dumps) > 2
    return np.array([bin_convert.read_binary(str(f))["mb_data"]["s_00"] for f in dumps])


def test_uniform_scalar(tmp_path, fluid, axis):
    """A uniform scalar drifts if density and scalar are updated with different mass
    fluxes."""
    scalar = run(tmp_path, fluid, axis)
    np.testing.assert_allclose(scalar, 1.0, rtol=0.0, atol=1.e-6)


@pytest.mark.parametrize("velocity", [-1.0, 1.0])
def test_advected_step(tmp_path, fluid, axis, velocity):
    """A pressure floor above the gas pressure triggers FOFC in every cell of a uniform
    stream. The scalar step it carries is unstable unless it is taken from upwind."""
    left, right = (1.0, 0.0) if velocity > 0.0 else (0.0, 1.0)
    scalar = run(tmp_path, fluid, axis, f"{fluid}/pfloor=0.41", "problem/dr=1.0",
                 f"problem/ul={velocity}", f"problem/ur={velocity}",
                 f"problem/yl={left}", f"problem/yr={right}", "time/tlim=0.04")
    assert scalar.min() >= 0.0
    assert scalar.max() <= 1.0 + 1.e-6
    assert np.ptp(scalar[-1]) > 0.9, "the step left the domain"
