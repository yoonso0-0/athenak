# Axisymmetric Newtonian hydrodynamics

The [wind tunnel example](bhl_wind_tunnel_axisymmetric.athinput) evolves a
Mach-2 wind along $+x_1$ past a masked point mass with $GM=1$. The accretion
radius $2GM/(v_\infty^2+a_\infty^2)$ is 0.4 and the mask radius is 0.1.
The mask holds gas at rest by default. For a tagged wind, set
`sphere_mask/vel_r` to a positive speed. The measured net inflow includes
the effect of this boundary condition. For the physical problem see
[Bondi & Hoyle (1944)](https://doi.org/10.1093/mnras/104.5.273).

From the repository root, run

```sh
cmake -S . -B build-bhl -DPROBLEM=hydro/bhl_wind_tunnel
cmake --build build-bhl -j 4
mkdir -p run-bhl
build-bhl/src/athena -i inputs/hydro/bhl_wind_tunnel_axisymmetric.athinput -d run-bhl time/tlim=0.1
```

## Mesh and physics

- Set `axisymmetric = true` in `<coord>`. It defaults to false. Ordinary 2D
  runs retain planar geometry.
- Use axial distance $x=x_1$ and cylindrical radius $R=x_2$. Set
  `nx2 > 1`, `x2min = 0`, `ix2_bc = reflect`, `nx3 = 1` and `x3min = -x3max`.
  The third extent is a placeholder. The example also records `meshblock/nx3`
  for the Python binary reader, which can lead to an unused-parameter warning.
- Use inviscid Newtonian hydro with `evolution = dynamic`, an ideal or
  isothermal EOS, and zero azimuthal velocity. The solver constrains the
  third momentum to zero. For isothermal BHL use `rsolver = hlle` and set
  `iso_sound_speed` to the upstream `a_inf`. BHL allows one optional tracer.
- Uniform and static meshes are supported. Keep refinement interfaces away
  from user boundary faces because user BCs fill only the fine arrays.
  The example refines around the mask and leaves the upstream face coarse.
  The usual block-size requirements for the `reflecting` and `non_slipping`
  masks still apply. The `spherical_wind` mask has no mirror stencil.
- The centered point-mass force and its work use the same 3D potential as
  the Cartesian wind tunnel, evaluated at $r=\sqrt{x^2+R^2}$. Keep
  `gravity_softening_length` positive and at most the mask radius.

## Finite volumes and histories

For Cartesian state densities $U$, Euler fluxes $F$ and physical sources
$S$, the meridional equations with zero swirl are

$$
\partial_t(RU)+\partial_x(RF^x)+\partial_R(RF^R)
= RS + p\,e_{m_R}.
$$

Here $e_{m_R}$ selects radial momentum. For this component the update
subtracts the cell pressure from each radial face flux before multiplying
by its face radius. This accounts for the pressure source and preserves
uniform pressure at the axis. The first-order flux correction predictor
uses the same operation. The inner face at $R=0$ has zero area. Restriction
and axial flux correction weight radial rows by annular volume and area.

Each cell contributes $2\pi R_c\,\Delta R\,\Delta x$ to volume integrals.
The standard hydro history includes masked cells and records integrated
radial momentum as `2-mom`. BHL shell and domain histories exclude mask
cells by center position. Their symmetry factor is one.

## Regression checks

Run the built-in tests from `tst` with the default double-precision executable
at `./athena`.

```sh
(cd tst && python3 -m pytest -q test_suite/nr/test_nr_axisymmetric_cpu.py)
```

The built-in tests check uniform flow, a closed radial shock with two levels
of static refinement, and convergence to [Bondi (1952)](https://doi.org/10.1093/mnras/112.2.195).
At $t=0.1$ the volume-averaged absolute density errors at fixed mask radius
were

| Mesh | Ideal, $\gamma=4/3$ | Isothermal |
| --- | ---: | ---: |
| 32 × 16 | 0.0142704 | 0.0223505 |
| 64 × 32 | 0.0060458 | 0.0086376 |
| 128 × 64 | 0.0029489 | 0.0036587 |
| 256 × 128 | 0.0010689 | 0.0010874 |
