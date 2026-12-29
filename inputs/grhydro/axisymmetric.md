# Axisymmetric GR hydrodynamics

The [Schwarzschild BHL example](gr_bhl_axisymmetric.athinput) evolves the
meridional half-plane about the wind axis. From the repository root, run

```sh
cmake -S . -B build-axis -DPROBLEM=gr_bhl
cmake --build build-axis -j 4
mkdir -p run-axis
build-axis/src/athena -i inputs/grhydro/gr_bhl_axisymmetric.athinput -d run-axis time/tlim=8
```

The default chart is Cartesian Kerr–Schild. For the other charts, use a
separate build directory with either `-DHARMONIC_SLICED_KS=ON` or
`-DCARTESIAN_HARMONIC=ON`. All history radii are Boyer–Lindquist radii.
In Cartesian harmonic coordinates the mesh radius is $r_{\rm BL}-M$.

## Mesh and physics

- Enable `axisymmetric = true` in `<coord>` with `general_rel = true` and
  `a = 0`. For flat-space tests set `minkowski = true`. The option defaults
  to false, including in ordinary 2D runs.
- Use `x1` along the axis and `x2` for cylindrical radius $R$. Set
  `x2min = 0`, `ix2_bc = reflect`, `nx2 > 1`, `nx3 = 1` and
  `x3min = -x3max`. The single cell is centered on $z=0$. Its width
  has no physical meaning.
- Use ideal, inviscid GR hydro on a fixed spacetime, with uniform or static
  mesh refinement. Initial data and boundaries must be axisymmetric with
  zero azimuthal velocity. The third momentum component is constrained to
  zero. For BHL use `wind_inclination = 0` for inflow from positive $x$.
- Keep refinement interfaces away from the outer user boundaries. AthenaK
  applies user boundaries only on the fine arrays. The built-in reflecting
  axis works at every refinement level.

## Equations and diagnostics

The stored $U$ and face fluxes $F$ include the Cartesian metric determinant
$\sqrt{-g_{\rm cart}}$ as in the 3D solver. Rotating a cell through a full
turn gives the coordinate volume $2\pi R_c\,\Delta R\,\Delta x$.
For meridional flow $T^\phi{}_\phi=p$. The reduced equations are

$$
\partial_t(R U)+\partial_x(R F^x)+\partial_R(R F^R)
=R S_{\rm cart} + \sqrt{-g_{\rm cart}}\,p\,e_{S_R},
$$

where $e_{S_R}$ selects radial momentum. The face at $R=0$ has zero area.
Radial momentum is odd across the axis and all other evolved components
are even. The Runge–Kutta update and first-order flux predictor both use
the face radii and the radial pressure source. Restriction and flux
correction use annular weights. See [Kellermann et al. (2008)](https://doi.org/10.1088/0264-9381/25/22/225007).

The standard hydro history integrates over rings. Its `2-mom` is integrated
radial momentum. The BHL user histories report full 3D Cartesian integrals.
Transverse vector integrals and angular momentum flux vanish by symmetry.
`flux0` measures horizon fluxes. `gr-2` in the example gives the integrated
gravitational source on the gas from the horizon to $16M$. This is one term
in the axial momentum budget. The surface momentum flux and the change in
gas momentum are recorded separately.

### Cooling histories

Set `cooling_tau > 0` in `<problem>` to relax the gas toward the temperature
specified by `cooling_cs_target` (default `cs_inf`). The time scale is uniform
in the fluid frame. The source is explicit, so choose a timestep much shorter
than `cooling_tau`.

With user histories enabled, each `cooling-N.hst` covers the same volume as
`gr-N.hst`. After `time` and `dt`, the columns give instantaneous rates of
Killing energy transfer per unit mesh time.

- `Lcool` is the net energy removed from the gas.
- `Lloss` counts cooling in gas above the target temperature.
- `Lheat` counts heating in gas below the target temperature.

`Lcool = Lloss - Lheat` up to roundoff. All three include gas at the density
or pressure floor. They measure the thermal source applied to the gas and
exclude any energy restored by floor enforcement. To check floor sensitivity,
compare time averages over the same steady interval after lowering both floors
by the same factor.

### Surface histories

For each flux radius, `MeridionalGrid` divides the half-circle from $+x_1$ to
$-x_1$ into $N$ equal polar-angle bins. With $\Delta\theta=\pi/N$, node
$i=0,\ldots,N-1$ lies at $\theta_i=(i+1/2)\Delta\theta$. Its position and
solid angle are

$$
(x_1,R)=r_{\rm mesh}(\cos\theta_i,\sin\theta_i),\qquad
\Delta\Omega_i=4\pi\sin\theta_i\sin(\Delta\theta/2).
$$

The weight integrates the full ring between the bin edges, so
$\sum_i\Delta\Omega_i=4\pi$. The flux measure is $r_{\rm BL}^2\Delta\Omega_i$
in all three charts. No additional symmetry factor is needed.

Set `<problem>/flux_ntheta` to the number of bins (at least 2). The example
uses 128. Older inputs without this parameter use `16 * flux_nlev`, with
`flux_nlev` defaulting to 5. The history header reports the actual count
as `nangles`. Use `flux_ninterp` to set the interpolation stencil width in
each mesh direction. The example uses bilinear interpolation. For a feature
of width $\ell$ along a surface, check that the arc spacing
$\pi r_{\rm mesh}/N$ resolves it and repeat at larger $N$.

## Reproducing the checks

Run the surface tests from the `gr_bhl` build created above. They check
an initial density step at the horizon using 17 and 32 bins, then compare
the evolved horizon fluxes at 128 and 512 bins.

```sh
(cd build-axis && python3 -m pytest -q ../tst/test_suite/gr/test_gr_bhl_axisymmetric.py)
```

The cooling tests use a single $16\times8$ block and at most three steps per
run. They check relaxation, the energy and momentum source, integrated cooling
and heating, restarts and input validation.

```sh
(cd build-axis && python3 -m pytest -q ../tst/test_suite/gr/test_gr_bhl_cooling_cpu.py)
```

The uniform flow, radial shock and [Michel (1972)](https://inspirehep.net/literature/2731893)
accretion tests use the built-in problem generators. Run the following from
the repository root, using a fresh build directory.

```sh
cmake -S . -B build-check
cmake --build build-check -j 4
(cd build-check && ln -s ../tst/inputs inputs && ln -s src/athena athena && \
  python3 -m pytest -q ../tst/test_suite/gr/test_gr_axisymmetric_cpu.py)
```

The double-precision axisymmetric error files and BHL example histories
print 17 significant digits. To match the BHL precision in 3D, add
`data_format = %24.16e` to the history block (`<output1>`) of a copy
of the 3D input. The following commands make that copy and run it.

```sh
mkdir -p run-3d
awk '{print} /^file_type = hst$/ {print "data_format = %24.16e"}' \
  inputs/grhydro/gr_bhl.athinput > run-3d/gr_bhl.athinput
build-axis/src/athena -i run-3d/gr_bhl.athinput -d run-3d \
  coord/a=0 time/tlim=8 problem/flux_nlev=10 problem/flux_ninterp=2
```

Both use three static refinement levels and a finest spacing of $0.25M$.
The Cartesian and cylindrical cells cut the initial cavity, excision region
and integration shells differently. Compare at equal simulation times and
check resolution dependence. A run to $8M$ probes the initial transient.

## Validation results

Serial CPU, double precision, RK2, PLM, HLLE and first-order flux correction.
The uniform-flow slice had a maximum absolute primitive error of
$2.04\times10^{-13}$ at $t=2$ in each chart. In the closed radial shock
test, relative changes in total mass, axial momentum and energy were below
$3\times10^{-15}$ in Kerr–Schild coordinates.

The Bondi test compares the conserved state at $t=2M$ with the stationary
solution, including cells near excision. Entries are the Euclidean norm
of the volume-averaged absolute errors in the five conserved fields.

| Chart | 32 × 16 | 64 × 32 | 128 × 64 |
|---|---:|---:|---:|
| Kerr–Schild | 9.088458854e-06 | 2.849095897e-06 | 8.901408063e-07 |
| Harmonic-sliced Kerr–Schild | 1.596518337e-05 | 6.779712071e-06 | 2.691298549e-06 |
| Cartesian harmonic | 1.553015840e-05 | 6.252204394e-06 | 1.972738833e-06 |

### Accuracy next to the axis

Relative errors in the first row converge at first order. Three effects
contribute at this order:

- The slope limiter sets the radial slope of density, pressure and axial
  velocity to zero in the first row, because the reflected ghost row holds
  the same values.
- The $p/R$ source uses the cell pressure in place of an average over $R$.
- Reconstruction places each cell value at the cell center $R_c$. The
  centroid of a ring lies $\Delta R^2/(12R_c)$ farther out, which is
  $\Delta R/6$ in the first row and second order away from the axis.

In Kerr–Schild trials of the Bondi test, removing the radial limiter lowered
the radial velocity error in the first row by a factor of about 4.
Reconstruction about the centroids
([Mignone 2014](https://doi.org/10.1016/j.jcp.2014.04.001)) lowered it by
10–20%. Neither restored second order, and neither is included in the code.

The table gives the largest relative error in the radial velocity over
$3M<|x_1|<6.5M$ in the same Bondi test, for the row at the axis and the row
just outside $R=4M$.

| Chart | Row | 64 × 32 | 128 × 64 | 256 × 128 |
|---|---|---:|---:|---:|
| Kerr–Schild | axis | 0.30 | 0.15 | 0.078 |
| Kerr–Schild | $R=4M$ | 1.0e-3 | 2.8e-4 | 7.3e-5 |
| Harmonic-sliced Kerr–Schild | axis | 0.19 | 0.097 | 0.049 |
| Harmonic-sliced Kerr–Schild | $R=4M$ | 3.3e-4 | 1.0e-4 | 3.3e-5 |
| Cartesian harmonic | axis | 0.096 | 0.049 | 0.023 |
| Cartesian harmonic | $R=4M$ | 2.5e-4 | 8.9e-5 | 3.1e-5 |

The radial velocity itself vanishes at the axis, so its absolute error there
still decreases at second order. At 256 × 128 the relative density error in
the first row is about 1e-4 to 1e-3. Conservation is unaffected, and the
first row carries little volume in integrated diagnostics. A BHL wake lies on
the axis, so check resolution before interpreting profiles there.

The Kerr–Schild BHL comparison at $t=8M$ used identical wind parameters.
The finer runs doubled the cell counts per active direction
on the root mesh and within each block at fixed refinement depth.
The finer 3D reference used [quadrant symmetry](gr_bhl_quadrant.athinput)
with 64 × 32 × 32 root cells and 16³ blocks. For the finer slice use
64 × 32 root cells and 16 × 16 blocks. Set `flux_ntheta=128` on the slice,
`flux_nlev=10` in 3D and `flux_ninterp=2` in both runs. The volume terms
cover $2M<r_{\rm BL}<16M$.

| Quantity | Slice, 0.25M | Full 3D, 0.25M | Slice, 0.125M | 3D quadrant, 0.125M |
|---|---:|---:|---:|---:|
| Horizon mass flux | 55.0918439780 | 54.9490483534 | 55.3004174335 | 55.1725401350 |
| Horizon axial momentum flux | 18.0275182325 | 18.0128946742 | 18.1926886931 | 18.1541093962 |
| Axial gravitational source | -26.3634274587 | -26.5354630588 | -26.4245128671 | -26.4632084020 |
| Change in gas axial momentum | -12.5363840569 | -14.3197097153 | -15.0915420355 | -15.6664824878 |

To isolate angular resolution, we repeated the slice runs with 2,048 bins.
At $t=8M$, the 128-bin horizon mass, energy and axial momentum fluxes
differed by less than 0.0018% from the denser quadrature in all three charts
at $0.25M$ and in Kerr–Schild at $0.125M$. Across the five surfaces, the
largest relative difference was 0.0742% for the axial momentum flux at
$16M$ on the finer Kerr–Schild mesh.

The change in gas momentum is the least well matched of these diagnostics.
Its relative difference decreases from 12.453644% to 3.669876%. These checks do
not establish the accuracy of a steady-state drag estimate.
