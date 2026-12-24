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

## Cylindrical reconstruction

Set `reconstruct = ppm4_cyl` in `<hydro>` or append `hydro/reconstruct=ppm4_cyl`
to the example command. This option requires axisymmetry and at least three
ghost cells (four with first-order flux correction). The example keeps
`ppm4` for comparison.

The axial sweep uses standard PPM4. The radial sweep applies the annular
weights and monotonicity constraints of [Mignone (2014)](https://doi.org/10.1016/j.jcp.2014.04.001),
Eqs. 45–48 and B.6, to the primitive variables and tracers. At the axis the
unlimited weights are $(-1,5,5,-1)/8$ on two reflected and two active rings.
They cancel an odd radial velocity. The limiter can flatten an extremum in
the first ring, so we retain the reflected pressure estimate described below.

With this option the point-mass force, spherical wind direction, and analytic
Bondi and Parker states use the annular centroid
$\bar R=R_c+\Delta R^2/(12R_c)$, where $R_c$ is the radial midpoint.
In the first ring $\bar R=2\Delta R/3$. Mask membership and output
coordinates still use the midpoint. Centroid sampling approximates a
volume average to second order. The time integrator, primitive conversion
and source quadrature also limit the accuracy of the full update.

## Finite volumes and histories

For Cartesian state densities $U$, Euler fluxes $F$ and physical sources
$S$, the meridional equations with zero swirl are

$$
\partial_t(RU)+\partial_x(RF^x)+\partial_R(RF^R)
= RS + p\,e_{m_R}.
$$

Here $e_{m_R}$ selects radial momentum. The pressure source requires a
radial average $\int p\,dR/\Delta R$ ([Mignone 2014](https://doi.org/10.1016/j.jcp.2014.04.001),
§4.2). Away from the axis the default estimate is the cell pressure $\bar p$.
With `ppm4_cyl` we use Simpson integration of the limited parabola,
$\bar p+(p_{\rm inner}-p_{\rm outer})\Delta R/(12 R_c)$, with both
face values taken from the same cell.
In the first ring we use $(2\bar p+p_{\rm axis})/3$. This follows by
integrating $p(R)=p_{\rm axis}+aR^2$ with weights $R\,dR$ and $dR$.
The reflected radial momentum flux estimates $p_{\rm axis}$, bounded below
by zero. This captures the pressure rise as inflowing gas hits the axis.
The face at $R=0$ still has zero area and transports no conserved quantity.

Both the update and the first-order flux correction predictor subtract
the source pressure from each radial momentum flux before multiplying
by the face radius. This preserves uniform pressure. Restriction and
axial flux correction weight radial rows by annular volume and area.

Each cell contributes $2\pi R_c\,\Delta R\,\Delta x$ to volume integrals.
The standard hydro history includes masked cells and records integrated
radial momentum as `2-mom`. BHL shell and domain histories exclude mask
cells by center position. Their symmetry factor is one.

For each `problem/flux_radii` entry, the half-circle grid samples
$(x,R)=r(\cos\theta_i,\sin\theta_i)$ at
$\theta_i=(i+1/2)\pi/N$, measured from $+x_1$. Each node represents the
full ring of area $4\pi r^2\sin\theta_i\sin[\pi/(2N)]$.
Set `flux_ntheta` to $N\ge 2$ (default `16 * flux_nlev`, normally 80).
The example uses 128 bins and `flux_ninterp = 2` for bilinear interpolation.
Keep the stencil clear of the mask. The default width is `2 * nghost`.
Positive `mflux` means outflow. The axial momentum flux includes pressure,
and the Cartesian transverse fluxes `pflux2` and `pflux3` vanish by symmetry.

## Regression checks

Run the built-in tests from `tst` with the default double-precision executable
at `./athena`. Run the wind tunnel tests from the BHL build directory.

```sh
(cd tst && python3 -m pytest -q test_suite/nr/test_nr_axisymmetric_cpu.py)
(cd build-bhl && python3 -m pytest -q ../tst/test_suite/nr/test_nr_bhl_axisymmetric.py)
```

The built-in tests check uniform flow, reflected pressure in compression
and expansion, and a closed radial shock with two levels of static refinement.
The [smooth cylinder test](../../tst/inputs/nr_cylindrical_expansion.athinput)
starts with exact annular averages and $v_R=\alpha R$. For
$b=1+\alpha t>0$, the solution is $\rho=b^{-2}$ and $v_R=\alpha R/b$
until the outer boundary affects the flow.

The cylindrical [Noh (1987)](https://doi.org/10.1016/0021-9991(87)90074-X)
test checks the first four rings directly. For unit initial density,
$v_R=-1$, $\gamma=5/3$ and negligible upstream pressure, the shock travels
at $1/3$ and leaves gas at rest with density 16 and pressure $16/3$.

The convergence test uses [Bondi (1952)](https://doi.org/10.1093/mnras/112.2.195) accretion.
At $t=0.1$ the volume-averaged absolute density errors at fixed mask radius
were as follows for $\gamma=4/3$ and for isothermal gas.

| Mesh | Ideal ppm4 | Ideal ppm4_cyl | Isothermal ppm4 | Isothermal ppm4_cyl |
| --- | ---: | ---: | ---: | ---: |
| 32 × 16 | 0.0142749 | 0.0167955 | 0.0223505 | 0.0270031 |
| 64 × 32 | 0.0060458 | 0.0065494 | 0.0086205 | 0.0093222 |
| 128 × 64 | 0.0029489 | 0.0030842 | 0.0036587 | 0.0038014 |
| 256 × 128 | 0.0010689 | 0.0011184 | 0.0010874 | 0.0011415 |

For the 3D comparison use the wind tunnel example with axisymmetry disabled.
Give both transverse directions 64 cells on $[-1,1]$, outflow faces, and
16 cells per block. Refine $[-0.49,0.49]^3$ by one level. Replace
`flux_ntheta` with `flux_nlev = 16`. Both runs use a finest spacing of
$1/64$ and finish at $t=0.1$.

| Radius | Quantity | Slice ppm4 | Slice ppm4_cyl | 3D ppm4 |
| ---: | --- | ---: | ---: | ---: |
| 0.25 | mflux | -0.868980 | -0.868384 | -0.867867 |
| 0.50 | mflux | -1.177176 | -1.176897 | -1.176851 |
| 0.25 | pflux1 | -2.214446 | -2.213122 | -2.212691 |
| 0.50 | pflux1 | -3.084399 | -3.083595 | -3.083510 |

This compares the early transient on common spheres. The outer domains
are a cylinder and a rectangular box, so their domain totals differ.

Check resolution and timestep sensitivity before interpreting a narrow
isothermal wake. In the Mach-2 isothermal example with HLLE, the largest
first-to-second-ring density ratio sampled over $0.15<x<2.5$ every
$0.2$ through $t=4$ was 1.63 with `ppm4_cyl` and 1.22 with `ppm4`.
Doubling the resolution in both directions gave 1.44 and 1.19 respectively.
The peaks occurred at different times.
