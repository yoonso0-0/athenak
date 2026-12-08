# Well-balanced Lane–Emden hydrodynamics

The Lane–Emden problem evolves a Newtonian ideal gas in the fixed analytic
potential of an $n=1$ polytrope. The reference is a static star joined to an
isothermal atmosphere. A companion on an equatorial circular orbit can perturb
this reference. The stellar gravity ignores the mass of the atmosphere and any
redistribution of the gas during the run.

## Build and run

From the repository root, build the problem generator and run the isolated-star
check in a separate output directory.

```sh
cmake -S . -B build_lane_emden -DPROBLEM=hydro/lane_emden
cmake --build build_lane_emden -j
mkdir -p build_lane_emden/isolated
build_lane_emden/src/athena -i inputs/hydro/lane_emden.athinput \
  -d build_lane_emden/isolated problem/companion_mass_ratio=0
```

The [example input](lane_emden.athinput) sets `<problem>/well_balanced = true` and
otherwise uses a companion with mass $M'=M$ at separation $a=4R$. In a custom
input, add that option to enable deviation well-balancing. A missing or false
option selects the original cell-center initialization and gravity source.

| Setting | Meaning |
| --- | --- |
| `problem/radius`, `central_density`, `gravitational_constant` | Set $R$, $\rho_c$, and $G$ in code units. The reference has $M=4\rho_c R^3/\pi$ and $p_c=GM\rho_c/(2R)$. |
| `problem/atmosphere_pressure_fraction` | Sets $p_{\rm match}/p_c$. |
| `problem/atmosphere_temperature_fraction` | Sets $(p/\rho)_{\rm atm}/(GM/R)$. Pressure is continuous at the match and density can jump. |
| `problem/companion_mass_ratio`, `companion_separation` | Set $M'/M$ and $a/R$. Zero mass ratio switches off the tide. |
| `hydro/gamma` | Adiabatic index of the evolving gas. The stellar reference has $p\propto\rho^2$ for any supported $\gamma>1$. |

Use a fixed uniform 3D Cartesian grid and ideal-gas hydrodynamics. For time
evolution use `evolution = dynamic`, SSP `rk1`, `rk2`, or `rk3`, and the Newtonian
`llf`, `hlle`, `hllc`, or `roe` solver. Physical faces support `reflect`,
`outflow`, and `diode`. The domain must reach at least the stellar radius on
each side of the origin, except where an origin-centered reflecting face supplies
a symmetry plane. With a companion, only the equatorial plane has that symmetry.
Static and adaptive refinement, mesh zoom, and shearing boxes are unsupported
in this mode. The Lane–Emden problem requires the analytic stellar field, so
leave out the `<gravity>` block and disable hydro self-gravity.

The reference cell density and internal energy must be positive and satisfy the
EOS floors. Initialization reports an error if a reference cell would trigger a
floor. Exact equilibrium preservation applies to inviscid hydrodynamics in the
static stellar potential without additional forcing or diffusion that changes
the equilibrium. The companion tide is applied as a separate momentum and energy
source at each RK stage. Strong forcing can still trigger EOS floors even with
first-order flux correction.

## Discrete update

The problem generator uses two-point Gauss quadrature in each coordinate for the
reference cell averages $\bar{\tilde\rho}$ and $\bar{\tilde e}$, where $e$ is
internal energy density. It samples the stellar potential $\Phi$ and acceleration
$\mathbf g_\star=-\nabla\Phi$ at the cell centers, with $\Phi(R)=0$. The face
reference comes from the face midpoint. To limit the unresolved density jump at the atmosphere match,
the face density and internal energy are each capped at twice the smaller of
the two adjacent reference cell values, then bounded below by the density and
pressure floors. This cap leaves $\Phi_f$ unchanged. Global indices locate the
reference samples shared by adjacent MeshBlocks. Physical ghost cells mirror
the reference for `reflect` and copy the nearest interior reference for
`outflow` and `diode`, matching the thermodynamic ghost fill at rest.
The cap also affects the flux of perturbations crossing an unresolved interface.

At every RK stage, the usual hydro reconstructor operates on the primitive
deviations $\ln(\rho/\bar{\tilde\rho})$, $\ln(e/\bar{\tilde e})$, and
$\mathbf v$. For either side of a face, the reconstructed log deviations are
exponentiated and multiplied by the same face reference. The Riemann solver uses
these restored states. The momentum flux then has the static normal pressure
$\tilde p_f=(\gamma-1)\tilde e_f$ subtracted. The cell momentum source is
$(\rho-\bar{\tilde\rho})\mathbf g_\star$. For cell momentum $\mathbf m$,

$$
\dot{\mathbf m}=-D\!\left(\widehat{\mathbf F}_{\mathbf m}
                           -\tilde p_f \mathbf n_f\right)
                 +(\rho-\bar{\tilde\rho})\mathbf g_\star.
$$

Here $\mathbf n_f$ points along the positive coordinate direction of the face
flux. The conserved arrays store the full state. Its derivative equals the
deviation derivative because the reference is static. At equilibrium, both
reconstructed states equal the face reference, so the code sets the residual
flux to zero directly. The momentum source is zero as well. Passive scalars
advect with the mass flux.
The standard Riemann solvers retain their own numerical diffusion at low Mach
numbers; see [Edelmann et al. (2021)](https://doi.org/10.1051/0004-6361/202140653).

Let $D$ denote the finite-volume divergence, and let $F_\rho$ and $F_E$ denote
the face mass and gas-energy fluxes. AthenaK stores
$E_{\rm gas}=e+\rho|\mathbf v|^2/2$. Its discrete stellar gravity term in the gas
energy equation follows from mass conservation in a static potential.

$$
\dot\rho=-D(F_\rho),\qquad
\dot E_{\rm gas}=-D(F_E)+D\!\left[(\Phi_c-\Phi_f)F_\rho\right].
$$

Here $\Phi_c$ is held fixed across the faces of the cell in its divergence.
Adding $\Phi_c\dot\rho$ yields
$\partial_t(E_{\rm gas}+\rho\Phi_c)=-D(F_E+\Phi_f F_\rho)$.
The discrete gas-plus-stellar-potential energy therefore changes only through
boundary fluxes and other energy inputs such as the tide or EOS floors. The
history column `tot-E` reports gas energy.

When `hydro/fofc = true`, first-order flux correction tests the predicted RK
update with the stellar source included. If either adjacent cell is flagged,
the face uses an LLF flux from piecewise-constant deviations restored against
the same face reference. The corrected mass flux supplies both the scalar
transport and stellar gravitational work. The predictor and RK update both use
the global uniform spacings.

Code entry points are the [reference initialization and tide](../../src/pgen/hydro/lane_emden.cpp),
[hydro fluxes](../../src/hydro/hydro_fluxes.cpp),
[first-order flux correction](../../src/hydro/hydro_fofc.cpp), and
[RK update](../../src/hydro/hydro_update.cpp). The flux subtraction follows the
deviation formulation of Berberich et al., with gas-plus-potential energy as
in Edelmann et al. and the broader context in Käppeli.
[Berberich, Chandrashekar & Klingenberg (2021)](https://doi.org/10.1016/j.compfluid.2021.104858),
[Edelmann et al. (2021)](https://doi.org/10.1051/0004-6361/202140653),
[Käppeli (2022)](https://doi.org/10.1007/s41115-022-00014-6).

## Restart and verification

On restart, the code regenerates the reference from the saved input and mesh.
Keep the well-balancing flag, stellar and atmosphere parameters, EOS, and
boundaries consistent with the original run. Switching a legacy checkpoint to
this mode does not rebuild its gas state from the quadrature-based reference.
To study the response after removing the tide, restart with
`problem/companion_mass_ratio=0` while keeping the stellar reference fixed.

For an isolated run, the history should show zero directional kinetic energies
and the density, velocity, internal energy, and tracer snapshots should match
the initial snapshot at the output precision. A tidal run develops nonzero
kinetic energy. A `file_type = log` output block records first-order flux
correction triggers and EOS floor events.

The regression tests check the isolated fields cell by cell, verify a weak
tidal response, and check mass and gas-plus-stellar-potential energy after
removing the tide in a closed-boundary restart with active flux correction.
Run them with NumPy, h5py, and pytest installed.

```sh
ATHENAK_LANE_EMDEN_EXE="$PWD/build_lane_emden/src/athena" \
  python3 -m pytest -q tst/test_suite/nr/test_nr_lane_emden_cpu.py
```

## Known limitations

These points were found in an audit of the well-balanced implementation and
left unchanged.

- **Floating-point flags.** At equilibrium, the stored density and internal
  energy equal the reference exactly. Then $\ln(\rho/\bar{\tilde\rho})=0$, and
  the update leaves the state bit-for-bit unchanged. Compiler options that allow
  reciprocal math, such as Intel's default `-fp-model fast` or `-ffast-math`,
  can evaluate $\rho/\bar{\tilde\rho}$ as $\rho\cdot(1/\bar{\tilde\rho})\neq1$.
  The equilibrium then holds only to roundoff, and the cell-by-cell static
  regression test fails. Build with `-fp-model precise` or
  `-fno-reciprocal-math` to keep the exact property.
- **Cost.** On a serial CPU build, the well-balanced mode ran about 24% slower
  in zone-cycles per second than the cell-centre gravity source. The extra work
  is the log-deviation pass, the exponentials that restore the face states, and
  the gravitational-work source.
- **Riemann solver.** Only `llf`, `hlle`, `hllc`, and `roe` restore the deviations
  and subtract the reference pressure. The problem generator does not reject
  `rsolver = advect`. With it, the solver receives log deviations as primitive
  states and gives wrong results without an error.
- **Ghost cells at walls away from the origin.** Beyond a physical face, the
  reference density and internal energy are mirrored or copied, but the
  potential, acceleration, and face reference are sampled at the actual ghost
  positions. At a reflecting wall that is not a symmetry plane through the
  origin, the first-order flux correction predictor in those ghost cells
  therefore does not exactly mirror the interior. This changes only which
  boundary faces are flagged for correction. It does not affect equilibrium
  preservation or the conservative update. At the $z=0$ symmetry plane the
  samples are exactly symmetric.
