//========================================================================================
// AthenaK astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file bhl_wind_tunnel.cpp
//! \brief Uniform wind tunnel for Bondi-Hoyle-Lyttleton (BHL) accretion,
//! Newtonian hydro. Compile with '-D PROBLEM=hydro/bhl_wind_tunnel' to enroll
//! as the user-specific problem generator.
//!
//! A uniform flow of density dens_inf and speed v_inf is directed along +x1
//! past the point mass from <hydro_srcterms>/point_particle_gravity_at_center,
//! with GM = <hydro_srcterms>/point_particle_gm (default 1). With the gravity
//! switch off (or no <hydro_srcterms> block), GM = 0 and the flow is purely
//! hydrodynamic around the mask. The singular center is replaced by the
//! spherical inner mask (<sphere_mask>), which supports bc=reflecting, bc=non_slipping,
//! and bc=spherical_wind. The net inward mass flow is measured as minus the outward
//! mass flux through a sphere outside the mask radius. This includes any injected wind.
//!
//! The initial state is the uniform wind, evolved until the wake settles. The
//! upstream state is set by <problem>/v_inf (flow speed) and <problem>/a_inf
//! (adiabatic sound speed), giving R_B = 2GM/(v_inf^2 + a_inf^2) and
//! mach_inf = v_inf/a_inf. Startup prints the upstream and mask-wind states and
//! the Bondi-Hoyle rate estimate (and the Bondi rate for gamma < 5/3). The rate
//! estimates are reference values for accretion without an injected mask wind.
//!
//! For bc=spherical_wind, the mask wind is set in <sphere_mask>: vel_r and
//! dens, and, for an ideal-gas EOS, either eint or mach = |vel_r|/cs_mask.
//!
//! Ideal and isothermal EOS are supported. For isothermal gas a_inf overrides
//! <hydro>/iso_sound_speed. Use a 3D mesh or set <coord>/axisymmetric=true on
//! the (x1,R) half-plane with a reflecting axis. Planar 2D tests use the same
//! 1/r potential and have no user histories. Faces
//! flagged 'user' are held at the upstream state, e.g. ix1_bc=user with
//! ox1_bc=outflow.
//!
//! An optional passive scalar (<hydro>/nscalars=1) tags the gas injected by the
//! mask: s = 0 upstream and in the initial state, while the mask holds s =
//! <sphere_mask>/scalar for bc=spherical_wind (set it to 1, so s is the mass
//! fraction of wind material) and s = 0 for reflecting and non_slipping.
//!
//! User histories (<problem>/user_hist = true, 3D or axisymmetric), one file each:
//!   <basename>.user.flux<n>.hst  fluxes through r = <problem>/flux_radii[n]
//!   <basename>.user.vol<n>.hst   integrals over r_mask <= r < volume_radii[n]
//!   <basename>.user.domain.hst   integrals outside the mask (domain_hist=true)
//! See SphericalFluxHistory and VolumeHistory for the columns, and
//! SphericalFluxHistory for how close a flux sphere may be to the mask. On a
//! mesh covering x2 >= 0 and/or x3 >= 0 behind reflecting faces at 0, all are
//! full-domain values; the second header line records the mirror factor.
//! In axisymmetry each cell and arc node represents a full ring, so the
//! mirror factor is one and both transverse momentum fluxes vanish.
//!
//! References: Hoyle & Lyttleton 1939, PCPS, 35, 405; Bondi & Hoyle 1944,
//! MNRAS, 104, 273; Edgar 2004, NewAR, 48, 843.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "athena.hpp"
#include "coordinates/axisymmetric.hpp"
#include "coordinates/coordinates.hpp"
#include "eos/eos.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "srcterms/srcterms.hpp"

namespace {

struct WindTunnelData {
  Real dens_inf;  // upstream density
  Real v_inf;     // upstream speed, directed along +x1
  Real a_inf;     // upstream (adiabatic) sound speed
  Real eint_inf;  // upstream internal energy density (ideal EOS only)
  Real gm;        // GM of the point mass, <hydro_srcterms>/point_particle_gm
  Real R_B;       // accretion radius 2GM/(v_inf^2+a_inf^2)
  Real cons_mom1; // upstream x1 momentum density
  Real cons_etot; // upstream total energy density (ideal EOS only)
  bool is_ideal;
};

WindTunnelData wind_tunnel;

// Transverse coordinate planes through the point mass that are reflecting mesh
// faces, for history output on a mesh covering a symmetric part of the domain:
// +1 (-1) if the mesh covers x_d >= 0 (x_d <= 0) with a reflecting face at
// x_d = 0, else 0. symmetry_fold[0] is always 0: the wind blows along +x1, so a
// reflecting face at x1 = 0 is a wall, not a mirror plane.
int symmetry_fold[3] = {0, 0, 0};

// Number of mirror images of the mesh that make up the full domain.
int HistorySymmetryFactor() {
  int nimages = 1;
  for (int d = 0; d < 3; ++d)
    nimages *= (symmetry_fold[d] != 0) ? 2 : 1;
  return nimages;
}

// One user history file. history_files[HistoryData::user_index] describes the
// file written by that call of BHLUserHistory; the problem generator fills the
// vector in file order and registers the tags with HistoryOutput.
struct HistoryFile {
  enum class Kind { flux, volume, domain };
  Kind kind;
  std::string tag; // written to <basename>.user.<tag>.hst
  int grid;        // flux: index into the active surface grid vector
  Real rout;       // volume: outer radius; the inner one is the mask radius
};
std::vector<HistoryFile> history_files;

// Volume integrals shared by the vol<n> and domain histories, in column order.
// The integrands are documented in VolumeHistory. To add one, add its enum
// entry, its column below, and its integrand in CellSums. Every entry must be
// even under x2 -> -x2 and x3 -> -x3, since CellSums scales all of them by
// HistorySymmetryFactor(); an x2 or x3 force or momentum would be odd.
enum CellIntegral {
  kMass,
  kMassExcess,
  kScalarMass,
  kScalarVolume,
  kMomentumExcessX1,
  kGravityForceX1,
  kScalarGravityForceX1,
  kAmbientDragX1,
  kOutflowDragX1,
  kAmbientKineticEnergy,
  kWindKineticEnergy,
  kAmbientInternalEnergy,
  kWindInternalEnergy,
  kNumCellIntegrals
};

struct CellIntegralColumn {
  const char *label;
  bool needs_scalar; // column omitted without a passive scalar
  bool needs_ideal = false;
};
constexpr CellIntegralColumn kCellIntegralColumns[kNumCellIntegrals] = {
    {"mass", false},         {"dM", false},        {"scal-0", true},
    {"vol_s", true},         {"dPx", false},       {"fgrav1", false},
    {"fgrav1_s", true},      {"DF_ambient", true}, {"DF_outflow", true},
    {"dKE_amb", true},       {"dKE_wind", true},   {"dIE_amb", true, true},
    {"dIE_wind", true, true}};
// HistoryOutput prints at most 10 characters of each label.
static_assert(kNumCellIntegrals <= NHISTORY_VARIABLES,
              "too many volume history columns");

[[noreturn]] void Fatal(const std::string &message) {
  std::cout << "### FATAL ERROR in " << __FILE__ << std::endl
            << message << std::endl;
  std::exit(EXIT_FAILURE);
}

// Replace <block>/name, already read into field, by value (derived from
// source): in field and in the stored parameters, so that parameter dumps and
// restart files record the value actually used. Rank 0 prints a notice if the
// value read differs. SetReal keeps 6 significant digits, so a restart reads
// back a value within ~5e-6 of the one computed here: the notice tolerance must
// be looser than that.
void ReplaceParameter(ParameterInput *pin, const std::string &block,
                      const std::string &name, const std::string &source,
                      const Real value, Real &field) {
  const Real notice_tol = 1.0e-5;
  if (global_variable::my_rank == 0 &&
      fabs(field - value) > notice_tol * fabs(value)) {
    std::cout << "BHL wind tunnel: <" << block << ">/" << name << " = " << field
              << " replaced by " << value << " from " << source << std::endl;
  }
  field = value;
  pin->SetReal(block, name, value);
}

// Parse <problem>/name, a comma-separated list of numbers, e.g. 0.3, 0.5, 1.0
std::vector<Real> ParseRadii(ParameterInput *pin, const std::string &name) {
  std::string list = pin->GetString("problem", name);
  std::replace(list.begin(), list.end(), ',', ' ');
  std::stringstream stream(list);
  std::vector<Real> radii;
  Real value;
  while (stream >> value)
    radii.push_back(value);
  if (!stream.eof() || radii.empty()) {
    Fatal("<problem>/" + name + " must be a comma-separated list of numbers");
  }
  return radii;
}

// Overwrite one boundary cell with the uniform upstream state.
KOKKOS_INLINE_FUNCTION
void SetUpstream(const WindTunnelData p, const DvceArray5D<Real> &u0,
                 const int m, const int k, const int j, const int i,
                 const int nhydro, const int nscalars) {
  u0(m, IDN, k, j, i) = p.dens_inf;
  u0(m, IM1, k, j, i) = p.cons_mom1;
  u0(m, IM2, k, j, i) = 0.0;
  u0(m, IM3, k, j, i) = 0.0;
  if (p.is_ideal)
    u0(m, IEN, k, j, i) = p.cons_etot;
  for (int n = nhydro; n < nhydro + nscalars; ++n)
    u0(m, n, k, j, i) = 0.0;
}

// Hold every face flagged 'user' at the uniform upstream state. Conserved
// variables are written directly, since converting a whole array from
// primitives at this point would overwrite active cells with stale stage data.
void FixedWindBoundary(Mesh *pm) {
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto *phydro = pmbp->phydro;
  if (phydro == nullptr)
    return;

  auto &indcs = pm->mb_indcs;
  const int ie = indcs.ie, je = indcs.je, ke = indcs.ke;
  const int ng = indcs.ng;
  const int n1 = indcs.nx1 + 2 * ng;
  const int n2 = (indcs.nx2 > 1) ? (indcs.nx2 + 2 * ng) : 1;
  const int n3 = (indcs.nx3 > 1) ? (indcs.nx3 + 2 * ng) : 1;
  const int nmb = pmbp->nmb_thispack;
  const int nhydro = phydro->nhydro;
  const int nscalars = phydro->nscalars;
  auto &mb_bcs = pmbp->pmb->mb_bcs;
  auto &u0 = phydro->u0;
  const WindTunnelData p = wind_tunnel;

  par_for(
      "bhl_wind_bc_x1", DevExeSpace(), 0, nmb - 1, 0, n3 - 1, 0, n2 - 1, 0,
      ng - 1, KOKKOS_LAMBDA(int m, int k, int j, int g) {
        if (mb_bcs.d_view(m, BoundaryFace::inner_x1) == BoundaryFlag::user) {
          SetUpstream(p, u0, m, k, j, g, nhydro, nscalars);
        }
        if (mb_bcs.d_view(m, BoundaryFace::outer_x1) == BoundaryFlag::user) {
          SetUpstream(p, u0, m, k, j, ie + 1 + g, nhydro, nscalars);
        }
      });

  par_for(
      "bhl_wind_bc_x2", DevExeSpace(), 0, nmb - 1, 0, n3 - 1, 0, ng - 1, 0,
      n1 - 1, KOKKOS_LAMBDA(int m, int k, int g, int i) {
        if (mb_bcs.d_view(m, BoundaryFace::inner_x2) == BoundaryFlag::user) {
          SetUpstream(p, u0, m, k, g, i, nhydro, nscalars);
        }
        if (mb_bcs.d_view(m, BoundaryFace::outer_x2) == BoundaryFlag::user) {
          SetUpstream(p, u0, m, k, je + 1 + g, i, nhydro, nscalars);
        }
      });

  if (pm->three_d) {
    par_for(
        "bhl_wind_bc_x3", DevExeSpace(), 0, nmb - 1, 0, ng - 1, 0, n2 - 1, 0,
        n1 - 1, KOKKOS_LAMBDA(int m, int g, int j, int i) {
          if (mb_bcs.d_view(m, BoundaryFace::inner_x3) == BoundaryFlag::user) {
            SetUpstream(p, u0, m, g, j, i, nhydro, nscalars);
          }
          if (mb_bcs.d_view(m, BoundaryFace::outer_x3) == BoundaryFlag::user) {
            SetUpstream(p, u0, m, ke + 1 + g, j, i, nhydro, nscalars);
          }
        });
  }
}

//----------------------------------------------------------------------------------------
//! \fn void SphericalFluxHistory()
//! \brief User history: net outward fluxes through the sphere grid centered on
//! the point mass. With vr = v.rhat, the columns are:
//!   mflux    = \oint dens vr dA
//!   sflux    = \oint dens s vr dA (passive scalar only)
//!   pflux<i> = \oint (dens v_i vr + pres rhat_i) dA, i = 1, 2, 3
//!   keflux   = \oint (1/2) dens |v|^2 vr dA
//!   eintflux = \oint eint vr dA (ideal gas only)
//! eintflux is advected internal energy, excluding pressure work.
//! Called once per <problem>/flux_radii entry; each gets its own history file,
//! <basename>.user.flux<n>.hst, n = 0, 1, ... in flux_radii order. If the mesh
//! covers only half (or a quarter) of the domain behind reflecting faces at
//! x2 = 0 and/or x3 = 0, the part of the sphere outside the mesh is sampled at
//! the mirror image points and the fluxes are those of the full sphere.
//!
//! The primitives are interpolated with a Lagrange stencil, which
//! reaches flux_ninterp/2 cells inward along each axis, i.e. up to about
//! (flux_ninterp/2)*sqrt(ndim)*dx toward the origin. A sphere closer than that to
//! the mask surface reads masked cells. With the default flux_ninterp =
//! 2*nghost the polynomial also rings across the mask surface and across
//! shocks, with alternating sign; flux_ninterp = 2 is monotone.

template <typename Grid>
void SphericalFluxHistory(HistoryData *pdata, Mesh *pm, Grid *grid) {
  constexpr bool cylindrical = std::is_same_v<Grid, MeridionalGrid>;
  pdata->header_params.emplace_back("radius", grid->radius);
  auto *phydro = pm->pmb_pack->phydro;
  const auto &eos = phydro->peos->eos_data;
  const int nhydro = phydro->nhydro;
  const int nscalars = phydro->nscalars;

  pdata->label[0] = "mflux";
  if (nscalars > 0)
    pdata->label[1] = "sflux";
  const int pflux_index = 1 + nscalars;
  pdata->label[pflux_index] = "pflux1";
  pdata->label[pflux_index + 1] = "pflux2";
  pdata->label[pflux_index + 2] = "pflux3";
  pdata->nhist = pflux_index + 3;
  const int ke_index = pdata->nhist;
  pdata->label[pdata->nhist++] = "keflux";
  const int eint_index = pdata->nhist;
  if (eos.is_ideal)
    pdata->label[pdata->nhist++] = "eintflux";

  // Each rank interpolates onto the angles it owns and zeros the rest; the
  // history output then sums over ranks.
  if constexpr (cylindrical) {
    pdata->header_params.emplace_back("nangles", grid->nangles);
    grid->InterpolateToArc(nhydro + nscalars, phydro->w0);
  } else {
    grid->InterpolateToSphere(nhydro + nscalars, phydro->w0);
  }
  const Real r = grid->radius;
  auto &flux = pdata->hdata;
  std::fill_n(flux, NHISTORY_VARIABLES, 0.0);
  for (int n = 0; n < grid->nangles; ++n) {
    const Real dens = grid->interp_vals.h_view(n, IDN);
    Real vel[3] = {grid->interp_vals.h_view(n, IVX),
                   grid->interp_vals.h_view(n, IVY),
                   grid->interp_vals.h_view(n, IVZ)};
    Real rhat[3], domega;
    if constexpr (cylindrical) {
      rhat[0] = grid->interp_coord(n, 0) / r;
      rhat[1] = grid->interp_coord(n, 1) / r;
      rhat[2] = 0.0;
      domega = grid->solid_angles(n);
    } else {
      const Real theta = grid->polar_pos.h_view(n, 0);
      const Real phi = grid->polar_pos.h_view(n, 1);
      rhat[0] = sin(theta) * cos(phi);
      rhat[1] = sin(theta) * sin(phi);
      rhat[2] = cos(theta);
      domega = grid->solid_angles.h_view(n);
      // Restore the normal velocity for points sampled at a mirror image.
      for (int d = 0; d < 3; ++d) {
        if (symmetry_fold[d] * rhat[d] < 0.0)
          vel[d] = -vel[d];
      }
    }
    const Real eint = eos.is_ideal ? grid->interp_vals.h_view(n, IEN) : 0.0;
    const Real pres =
        eos.is_ideal ? eos.IdealGasPressure(eint) : dens * SQR(eos.iso_cs);
    const Real vr = vel[0] * rhat[0] + vel[1] * rhat[1] + vel[2] * rhat[2];
    const Real dA = SQR(r) * domega;
    const Real dm_dt = dens * vr * dA;
    flux[0] += dm_dt;
    if (nscalars > 0)
      flux[1] += dens * grid->interp_vals.h_view(n, nhydro) * vr * dA;
    // Only the axial component survives integration around a full ring.
    for (int d = 0; d < (cylindrical ? 1 : 3); ++d) {
      flux[pflux_index + d] += (dens * vel[d] * vr + pres * rhat[d]) * dA;
    }
    const Real v2 = SQR(vel[0]) + SQR(vel[1]) + SQR(vel[2]);
    flux[ke_index] += 0.5 * v2 * dm_dt;
    if (eos.is_ideal)
      flux[eint_index] += eint * vr * dA;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void CellSums()
//! \brief Volume integrals over the cells whose centers lie in rin <= r < rout,
//! using conserved variables. The CellIntegral entries have the integrands
//! documented in VolumeHistory; scalar-dependent entries are zero without a
//! passive scalar. s is read as the conserved scalar density divided by dens,
//! with no clipping or selection by tracer value.
//!
//! The force is that of the gas on the point mass, per unit GM (the integrals
//! do not include GM, so they stay defined for GM = 0). The histories use
//! rin = sphere_mask_radius, which with gravity on is >=
//! gravity_softening_length, where the kernel is Newtonian. Only active cells
//! inside the mesh are integrated. Cell centers determine shell membership, so
//! spherical boundaries are resolved to the cell scale. Both volume and domain
//! histories exclude mask cells.
//!
//! These are sums on this MPI rank; HistoryOutput sums them across ranks.
//! Mirror symmetry scales each integral by HistorySymmetryFactor(), which is
//! exact because every entry is even under the x2 and x3 reflections.

void CellSums(Mesh *pm, const Real rin, const Real rout,
              Real sums[kNumCellIntegrals]) {
  auto *phydro = pm->pmb_pack->phydro;
  auto &u0 = phydro->u0;
  const int nhydro = phydro->nhydro;
  const bool has_scalar = phydro->nscalars > 0;
  const bool is_ideal = phydro->peos->eos_data.is_ideal;
  const bool cylindrical = pm->pmb_pack->pcoord->axisymmetric;
  auto &size = pm->pmb_pack->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3 * nx2 * nx1;
  const int nji = nx2 * nx1;
  const int nmkji = pm->pmb_pack->nmb_thispack * nkji;
  const auto &msize = pm->mesh_size;
  const Real mx1min = msize.x1min, mx1max = msize.x1max;
  const Real mx2min = msize.x2min, mx2max = msize.x2max;
  const Real mx3min = msize.x3min, mx3max = msize.x3max;
  const Real mom1_inf = wind_tunnel.cons_mom1;
  const Real dens_inf = wind_tunnel.dens_inf;
  const Real ekin_inf = 0.5 * wind_tunnel.cons_mom1 * wind_tunnel.v_inf;
  const Real eint_inf = wind_tunnel.eint_inf;

  array_sum::GlobalSum sum_this_rank;
  Kokkos::parallel_reduce(
      "bhl_cell_sums", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int &idx, array_sum::GlobalSum &sum) {
        int m = idx / nkji;
        int k = (idx - m * nkji) / nji;
        int j = (idx - m * nkji - k * nji) / nx1;
        int i = idx - m * nkji - k * nji - j * nx1;
        // Same cell centers and radius expression as the sphere mask, so
        // r >= rin with rin = sphere_mask_radius selects exactly the unmasked
        // cells.
        const auto &sz = size.d_view(m);
        const Real x1 =
            hydro::SphereMaskCellCenter(i, 0, sz.x1min, sz.dx1, mx1min, mx1max);
        const Real x2 =
            hydro::SphereMaskCellCenter(j, 0, sz.x2min, sz.dx2, mx2min, mx2max);
        const Real x3 = cylindrical ? 0.0 :
            hydro::SphereMaskCellCenter(k, 0, sz.x3min, sz.dx3, mx3min, mx3max);
        const Real r2 = x1 * x1 + x2 * x2 + x3 * x3;
        const Real r = sqrt(r2);
        if (r >= rin && r < rout) {
          const Real vol = cylindrical ? axisymmetric::RingVolume(sz, x2)
                                       : sz.dx1 * sz.dx2 * sz.dx3;
          const Real dens = u0(m, IDN, k + ks, j + js, i + is);
          const Real dm = vol * dens;
          sum.the_array[kMass] += dm;
          sum.the_array[kMassExcess] += vol * (dens - dens_inf);
          sum.the_array[kGravityForceX1] += (dm / (r2 * r)) * x1;
          const Real mom1 = u0(m, IM1, k + ks, j + js, i + is);
          sum.the_array[kMomentumExcessX1] += vol * (mom1 - mom1_inf);
          if (has_scalar) {
            const Real scalar_dens = u0(m, nhydro, k + ks, j + js, i + is);
            const Real s = scalar_dens / dens;
            const Real ambient = 1.0 - s;
            const Real scalar_dm = vol * scalar_dens;
            sum.the_array[kScalarMass] += scalar_dm;
            sum.the_array[kScalarVolume] += vol * s;
            sum.the_array[kScalarGravityForceX1] += scalar_dm * x1 / (r2 * r);
            sum.the_array[kOutflowDragX1] +=
                vol * s * (dens - dens_inf) * x1 / (r2 * r);
            sum.the_array[kAmbientDragX1] +=
                vol * ambient * (dens - dens_inf) * x1 / (r2 * r);

            const Real mom2 = u0(m, IM2, k + ks, j + js, i + is);
            const Real mom3 = u0(m, IM3, k + ks, j + js, i + is);
            const Real ekin = 0.5 * (SQR(mom1) + SQR(mom2) + SQR(mom3)) / dens;
            const Real ke = vol * (ekin - ekin_inf);
            sum.the_array[kAmbientKineticEnergy] += ambient * ke;
            sum.the_array[kWindKineticEnergy] += s * ke;
            if (is_ideal) {
              const Real ie =
                  vol * (u0(m, IEN, k + ks, j + js, i + is) - ekin - eint_inf);
              sum.the_array[kAmbientInternalEnergy] += ambient * ie;
              sum.the_array[kWindInternalEnergy] += s * ie;
            }
          }
        }
      },
      Kokkos::Sum<array_sum::GlobalSum>(sum_this_rank));

  const Real nimages = HistorySymmetryFactor();
  for (int n = 0; n < kNumCellIntegrals; ++n)
    sums[n] = nimages * sum_this_rank.the_array[n];
}

//----------------------------------------------------------------------------------------
//! \fn void VolumeHistory()
//! \brief Shared volume and domain history integrals. Each
//! <basename>.user.vol<n>.hst uses rout = <problem>/volume_radii[n];
//! <basename>.user.domain.hst uses the whole mesh outside the mask.
//! All integrals use active cells whose centers satisfy
//! sphere_mask_radius <= r < rout and include mirror symmetry scaling.
//!
//! Notation: dens = rho; s = outflow tracer mass fraction; mom1 = rho v1;
//! mom1_inf = dens_inf v_inf. The force kernel is x1/r^3, per unit GM;
//! positive force acts on the central mass toward +x1.
//!
//! Columns in output order:
//!
//!   mass       = \int dens dV
//!                Integrand: total gas mass density.
//!
//!   dM         = \int (dens - dens_inf) dV
//!                Integrand: mass density excess over the initial upstream
//!                state.
//!
//!   scal-0     = \int dens s dV
//!                Integrand: mass density of tracer-tagged outflow material.
//!
//!   vol_s      = \int s dV
//!                Integrand: outflow tracer mass fraction. The volume filled by
//!                mask material (the wind bubble), with mixed cells counted in
//!                proportion to s.
//!
//!   dPx        = \int (mom1 - mom1_inf) dV
//!                Integrand: x1 momentum density minus the upstream value.
//!
//!   fgrav1     = \int dens x1/r^3 dV
//!                Integrand: total gas density times the x1 force kernel.
//!
//!   fgrav1_s   = \int dens s x1/r^3 dV
//!                Integrand: tracer-tagged density times the x1 force kernel.
//!
//!   DF_ambient = \int (1-s) (dens - dens_inf) x1/r^3 dV
//!                Integrand: density excess over upstream, weighted by the
//!                ambient fraction (1-s), times the x1 force kernel.
//!
//!   DF_outflow = \int s (dens - dens_inf) x1/r^3 dV
//!                Integrand: density excess over upstream, weighted by the
//!                outflow fraction s, times the x1 force kernel.
//!
//!   dKE_amb, dKE_wind = \int (1-s) (ekin - ekin_inf) dV,
//!                       \int s (ekin - ekin_inf) dV
//!                Kinetic energy density ekin = (mom1^2 + mom2^2 + mom3^2)/(2
//!                dens) minus its upstream value ekin_inf = dens_inf v_inf^2/2.
//!
//!   dIE_amb, dIE_wind = \int (1-s) (eint - eint_inf) dV,
//!                       \int s (eint - eint_inf) dV
//!                Internal energy density eint = conserved energy density -
//!                ekin, minus its upstream value eint_inf. These columns are
//!                available for the ideal-gas EOS.
//!
//! DF_ambient + DF_outflow = \int (dens - dens_inf) x1/r^3 dV, and likewise
//! the energy pairs sum to the total excess over the uniform initial state.
//! Scalar-dependent columns are omitted without a passive scalar.
//! Mass and momentum can change through fluxes across the domain and mask
//! boundaries. dPx is a momentum difference, not a time derivative.

void VolumeHistory(HistoryData *pdata, Mesh *pm, const Real rout) {
  const auto *phydro = pm->pmb_pack->phydro;
  const bool has_scalar = phydro->nscalars > 0;
  const bool is_ideal = phydro->peos->eos_data.is_ideal;
  Real sums[kNumCellIntegrals];
  CellSums(pm, phydro->sphere_mask_radius, rout, sums);

  pdata->nhist = 0;
  for (int n = 0; n < kNumCellIntegrals; ++n) {
    const auto &column = kCellIntegralColumns[n];
    if ((column.needs_scalar && !has_scalar) ||
        (column.needs_ideal && !is_ideal))
      continue;
    pdata->label[pdata->nhist] = column.label;
    pdata->hdata[pdata->nhist++] = sums[n];
  }

  for (int n = pdata->nhist; n < NHISTORY_VARIABLES; ++n)
    pdata->hdata[n] = 0.0;
}

//----------------------------------------------------------------------------------------
//! \fn void BHLUserHistory()
//! \brief Writes user history file history_files[pdata->user_index]. The
//! domain file has the VolumeHistory columns over the entire mesh outside the
//! mask.

void BHLUserHistory(HistoryData *pdata, Mesh *pm) {
  const HistoryFile &file = history_files[pdata->user_index];
  // Recorded in the file header only; HistoryOutput does not rescale. The
  // values are already full-domain: CellSums multiplies the volume sums by this
  // factor, and the fluxes cover the full sphere by sampling mirror images.
  pdata->symmetry_factor = HistorySymmetryFactor();
  pdata->header_params.clear();
  switch (file.kind) {
  case HistoryFile::Kind::flux: {
    if (pm->pmb_pack->pcoord->axisymmetric)
      SphericalFluxHistory(pdata, pm, pm->pgen->meridional_grids[file.grid].get());
    else
      SphericalFluxHistory(pdata, pm, pm->pgen->spherical_grids[file.grid].get());
    break;
  }
  case HistoryFile::Kind::volume:
    pdata->header_params.emplace_back("rin",
                                      pm->pmb_pack->phydro->sphere_mask_radius);
    pdata->header_params.emplace_back("rout", file.rout);
    VolumeHistory(pdata, pm, file.rout);
    break;
  case HistoryFile::Kind::domain:
    pdata->header_params.emplace_back("rin",
                                      pm->pmb_pack->phydro->sphere_mask_radius);
    VolumeHistory(pdata, pm, std::numeric_limits<Real>::max());
    break;
  }
}

//----------------------------------------------------------------------------------------
//! \fn void PrintSetup()
//! \brief Startup summary on rank 0: the upstream flow, the mask wind, the
//! passive scalar, the accretion rate estimates, and the user history files.

template <typename Grid>
void PrintSetup(hydro::Hydro *phydro,
                const std::vector<std::unique_ptr<Grid>> &grids) {
  auto &eos = phydro->peos->eos_data;
  const WindTunnelData &p = wind_tunnel;
  std::cout << std::endl
            << "BHL wind tunnel (GM = " << p.gm << ")" << std::endl
            << "- R_B = " << p.R_B << ", mach_inf = " << p.v_inf / p.a_inf
            << std::endl
            << "- dens_inf = " << p.dens_inf << std::endl
            << "- v_inf = " << p.v_inf << std::endl
            << "- a_inf = " << p.a_inf << std::endl;

  if (phydro->sphere_mask_bc == hydro::Hydro::SphereMaskBC::spherical_wind) {
    const Real cs_mask = p.is_ideal ? sqrt(eos.gamma * (eos.gamma - 1.0) *
                                           phydro->sm_eint / phydro->sm_dens)
                                    : eos.iso_cs;
    // Ram-pressure standoff of a free outward wind of constant speed vel_r from
    // the mask surface, where dens(r) = sm_dens (r_mask/r)^2:
    // dens(R_0) vel_r^2 = dens_inf v_inf^2, so R_0 = r_mask sqrt(ram_ratio)
    // with ram_ratio the ram-pressure ratio at the mask surface. Without an
    // outward wind there is no standoff (R_0 = 0).
    const Real ram_ratio = (phydro->sm_velr > 0.0)
                               ? (phydro->sm_dens * SQR(phydro->sm_velr)) /
                                     (p.dens_inf * SQR(p.v_inf))
                               : 0.0;
    const Real R_0 = phydro->sphere_mask_radius * sqrt(ram_ratio);
    // mach_mask = vel_r/cs_mask is signed (negative for inflow), unlike
    // <sphere_mask>/mach = |vel_r|/cs_mask.
    std::cout << std::endl
              << "Spherical wind from the mask" << std::endl
              << "- R_0 = " << R_0
              << ", mach_mask = " << phydro->sm_velr / cs_mask << std::endl
              << "- dens = " << phydro->sm_dens << std::endl
              << "- vel_r = " << phydro->sm_velr << std::endl
              << "- cs = " << cs_mask << std::endl;
  }

  if (phydro->nscalars > 0) {
    const bool wind =
        phydro->sphere_mask_bc == hydro::Hydro::SphereMaskBC::spherical_wind;
    std::cout << std::endl
              << "Passive scalar: s = 0 upstream, s = "
              << (wind ? phydro->sm_scalar : 0.0) << " in the mask"
              << std::endl;
  }

  const Real gm2rho = SQR(p.gm) * p.dens_inf; // (GM)^2 dens_inf
  std::cout << std::endl
            << "Accretion rate estimates:" << std::endl
            << "- mdot_bhl = "
            << 4.0 * M_PI * gm2rho / pow(SQR(p.v_inf) + SQR(p.a_inf), 1.5)
            << std::endl;
  // Print the Bondi expression for gamma < 5/3 (gamma = 1 for isothermal gas).
  const Real gamma = p.is_ideal ? eos.gamma : 1.0;
  const Real q = 5.0 - 3.0 * gamma;
  if (q > 0.0) {
    const Real lambda = p.is_ideal
                            ? 0.25 * pow(2.0 / q, 0.5 * q / (gamma - 1.0))
                            : 0.25 * exp(1.5);
    std::cout << "- mdot_bondi = "
              << 4.0 * M_PI * lambda * gm2rho / (SQR(p.a_inf) * p.a_inf)
              << std::endl;
  }

  if (!history_files.empty()) {
    std::cout << std::endl
              << "User history files <basename>.user.<tag>.hst:" << std::endl;
    for (const HistoryFile &file : history_files) {
      std::cout << "- " << file.tag << ": ";
      switch (file.kind) {
      case HistoryFile::Kind::flux:
        std::cout << "r = " << grids[file.grid]->radius << " (";
        if constexpr (std::is_same_v<Grid, MeridionalGrid>)
          std::cout << grids[file.grid]->nangles << " rings, ";
        std::cout << grids[file.grid]->ninterp << "-point interpolation)";
        break;
      case HistoryFile::Kind::volume:
        std::cout << phydro->sphere_mask_radius << " <= r < " << file.rout;
        break;
      case HistoryFile::Kind::domain:
        std::cout << "outside the mask";
        break;
      }
      std::cout << std::endl;
    }
    std::cout << "- symmetry_factor = " << HistorySymmetryFactor()
              << " (recorded on the second header line)" << std::endl;
  }
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Initialize a uniform wind flowing past a masked, gravitating point
//! mass.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto *phydro = pmbp->phydro;

  if (phydro == nullptr || pmbp->pmhd != nullptr) {
    Fatal("BHL wind tunnel requires a <hydro> block and no <mhd> block");
  }
  if (pmbp->pcoord->is_special_relativistic ||
      pmbp->pcoord->is_general_relativistic) {
    Fatal("BHL wind tunnel cannot be used with relativistic coordinates");
  }
  if (!pmy_mesh_->multi_d) {
    Fatal("BHL wind tunnel requires a 2D or 3D mesh");
  }
  if (!phydro->use_sphere_mask) {
    Fatal("BHL wind tunnel requires <sphere_mask>/enabled=true");
  }
  if (phydro->sphere_mask_bc == hydro::Hydro::SphereMaskBC::dirichlet) {
    Fatal("BHL wind tunnel does not allow <sphere_mask>/bc=dirichlet, which "
          "pins a fixed Cartesian velocity inside the mask; use reflecting, "
          "non_slipping, or spherical_wind");
  }
  if (phydro->nscalars > 1) {
    Fatal("BHL wind tunnel supports at most one passive scalar, "
          "<hydro>/nscalars = 0 or 1");
  }

  auto &eos = phydro->peos->eos_data;
  wind_tunnel.is_ideal = eos.is_ideal;
  wind_tunnel.dens_inf = pin->GetOrAddReal("problem", "dens_inf", 1.0);
  wind_tunnel.v_inf = pin->GetOrAddReal("problem", "v_inf", 2.0);
  wind_tunnel.a_inf = pin->GetOrAddReal("problem", "a_inf", 1.0);
  if (!(wind_tunnel.dens_inf > 0.0)) {
    Fatal("BHL wind tunnel requires <problem>/dens_inf > 0");
  }
  if (!(wind_tunnel.v_inf > 0.0)) {
    Fatal("BHL wind tunnel requires <problem>/v_inf > 0");
  }
  if (!(wind_tunnel.a_inf > 0.0)) {
    Fatal("BHL wind tunnel requires <problem>/a_inf > 0");
  }
  if (wind_tunnel.is_ideal && !(eos.gamma > 1.0)) {
    Fatal("BHL wind tunnel requires gamma > 1 for an ideal-gas EOS");
  }

  // R_B = 2GM/(v_inf^2 + a_inf^2).
  const bool gravity = (phydro->psrc != nullptr &&
                        phydro->psrc->point_particle_gravity_at_center);
  wind_tunnel.gm = gravity ? phydro->psrc->point_particle_gm : 0.0;
  wind_tunnel.R_B =
      2.0 * wind_tunnel.gm / (SQR(wind_tunnel.v_inf) + SQR(wind_tunnel.a_inf));
  // eint_inf = p_inf/(gamma-1), with p_inf = dens_inf a_inf^2/gamma for the
  // adiabatic sound speed a_inf.
  wind_tunnel.eint_inf = wind_tunnel.is_ideal
                             ? wind_tunnel.dens_inf * SQR(wind_tunnel.a_inf) /
                                   (eos.gamma * (eos.gamma - 1.0))
                             : 0.0;
  wind_tunnel.cons_mom1 = wind_tunnel.dens_inf * wind_tunnel.v_inf;
  wind_tunnel.cons_etot = wind_tunnel.eint_inf +
                          0.5 * wind_tunnel.dens_inf * SQR(wind_tunnel.v_inf);

  // For an isothermal EOS, a_inf is the sound speed, so it overrides
  // <hydro>/iso_sound_speed.
  if (!wind_tunnel.is_ideal) {
    ReplaceParameter(pin, "hydro", "iso_sound_speed", "<problem>/a_inf",
                     wind_tunnel.a_inf, eos.iso_cs);
  }

  // Validate the mask state now, before PrintSetup derives the mask sound
  // speed from it (Driver::InitBoundaryValuesAndPrimitives checks it again).
  phydro->CheckSphereMaskState();

  // Confine gravitational softening to the mask, so the force outside it is
  // exactly Newtonian. The mask radius relative to R_B is left to the user.
  if (gravity) {
    const Real softening = phydro->psrc->softening_length;
    if (!(softening > 0.0 && softening <= phydro->sphere_mask_radius)) {
      Fatal("<hydro_srcterms>/gravity_softening_length must be positive and no "
            "larger than <sphere_mask>/radius");
    }
  }

  user_bcs_func = FixedWindBoundary;

  // Optional histories: flux<n> for spherical fluxes, vol<n> for the domain
  // integrals restricted by radius, and domain for totals outside the mask.
  // BHLUserHistory dispatches files in that order.
  const bool cylindrical = pmbp->pcoord->axisymmetric;
  if (user_hist) {
    if (!pmy_mesh_->three_d && !cylindrical) {
      Fatal("<problem>/user_hist requires a 3D or axisymmetric mesh");
    }
    const bool has_flux = pin->DoesParameterExist("problem", "flux_radii");
    const bool has_volume = pin->DoesParameterExist("problem", "volume_radii");
    const bool has_domain =
        pin->GetOrAddBoolean("problem", "domain_hist", false);
    if (!has_flux && !has_volume && !has_domain) {
      Fatal("<problem>/user_hist=true requires <problem>/flux_radii, "
            "<problem>/volume_radii and/or <problem>/domain_hist=true");
    }
    // A transverse face at x2 = 0 or x3 = 0 with a reflecting BC is a symmetry
    // plane: the integrals cover the full domain by mirroring (see
    // SphericalFluxHistory). Flux and volume spheres must otherwise fit inside
    // the mesh.
    auto &msize = pmy_mesh_->mesh_size;
    const Real lo[3] = {msize.x1min, msize.x2min, msize.x3min};
    const Real hi[3] = {msize.x1max, msize.x2max, msize.x3max};
    // The half-plane covers all azimuths. Ignore the placeholder x3
    // extent and do not count the reflecting axis as a mirror plane.
    Real extent = cylindrical ? std::min({-lo[0], hi[0], hi[1]})
                              : std::numeric_limits<Real>::max();
    for (int d = 0; d < 3; ++d) {
      symmetry_fold[d] = 0;
      if (cylindrical) continue;
      const bool transverse = (d > 0); // see symmetry_fold
      const bool fold_lo = transverse && lo[d] == 0.0 &&
                           pmy_mesh_->mesh_bcs[2 * d] == BoundaryFlag::reflect;
      const bool fold_hi =
          transverse && hi[d] == 0.0 &&
          pmy_mesh_->mesh_bcs[2 * d + 1] == BoundaryFlag::reflect;
      symmetry_fold[d] = fold_lo ? 1 : (fold_hi ? -1 : 0);
      if (!fold_lo)
        extent = std::min(extent, -lo[d]);
      if (!fold_hi)
        extent = std::min(extent, hi[d]);
    }

    history_files.clear();
    if (has_flux) {
      // geodesic grid level of the flux spheres: 10*nlev^2 + 2 points each
      const int flux_nlev = pin->GetOrAddInteger("problem", "flux_nlev", 5);
      if (flux_nlev < 1)
        Fatal("<problem>/flux_nlev must be at least 1");
      int ntheta = 0;
      if (cylindrical) {
        if (flux_nlev > std::numeric_limits<int>::max() / 16)
          Fatal("flux_nlev is too large to derive flux_ntheta");
        ntheta = pin->GetOrAddInteger("problem", "flux_ntheta", 16 * flux_nlev);
        if (ntheta < 2)
          Fatal("<problem>/flux_ntheta must be at least 2");
      }
      // Interpolation points per dimension. -1 selects 2*nghost.
      const int flux_ninterp =
          pin->GetOrAddInteger("problem", "flux_ninterp", -1);
      const std::vector<Real> flux_radii = ParseRadii(pin, "flux_radii");
      for (std::size_t n = 0; n < flux_radii.size(); ++n) {
        if (!(flux_radii[n] > phydro->sphere_mask_radius &&
              flux_radii[n] < extent)) {
          Fatal(
              "each <problem>/flux_radii entry must lie between the mask "
              "radius and the distance from the origin to the nearest domain "
              "boundary (only a reflecting face at x2 = 0 or x3 = 0 counts as "
              "a symmetry plane)");
        }
        if (cylindrical) {
          meridional_grids.push_back(std::make_unique<MeridionalGrid>(
              pmbp, ntheta, flux_radii[n], flux_ninterp));
        } else {
          spherical_grids.push_back(std::make_unique<SphericalGrid>(
              pmbp, flux_nlev, flux_radii[n], flux_ninterp));
          spherical_grids.back()->FoldInterpolationCoordinates(symmetry_fold);
        }
        history_files.push_back(
            {HistoryFile::Kind::flux, "flux" + std::to_string(n),
             static_cast<int>(n), 0.0});
      }
    }

    if (has_volume) {
      const std::vector<Real> volume_radii = ParseRadii(pin, "volume_radii");
      for (std::size_t n = 0; n < volume_radii.size(); ++n) {
        if (!(volume_radii[n] > phydro->sphere_mask_radius &&
              volume_radii[n] <= extent)) {
          Fatal("each <problem>/volume_radii entry must exceed the mask radius "
                "and be at most the distance from the origin to the nearest "
                "domain boundary (only a reflecting face at x2 = 0 or x3 = 0 "
                "counts as a symmetry plane)");
        }
        history_files.push_back({HistoryFile::Kind::volume,
                                 "vol" + std::to_string(n), -1,
                                 volume_radii[n]});
      }
    }

    if (has_domain)
      history_files.push_back({HistoryFile::Kind::domain, "domain", -1, 0.0});

    for (const HistoryFile &file : history_files)
      user_hist_tags.push_back(file.tag);
    user_hist_func = BHLUserHistory;
  }

  if (global_variable::my_rank == 0) {
    if (cylindrical)
      PrintSetup(phydro, meridional_grids);
    else
      PrintSetup(phydro, spherical_grids);
  }

  if (restart)
    return;

  auto &indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nmb = pmbp->nmb_thispack;
  const int nhydro = phydro->nhydro;
  const int nscalars = phydro->nscalars;
  auto &w0 = phydro->w0;
  const WindTunnelData p = wind_tunnel;

  par_for(
      "bhl_wind_tunnel_init", DevExeSpace(), 0, nmb - 1, ks, ke, js, je, is, ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        w0(m, IDN, k, j, i) = p.dens_inf;
        w0(m, IVX, k, j, i) = p.v_inf;
        w0(m, IVY, k, j, i) = 0.0;
        w0(m, IVZ, k, j, i) = 0.0;
        if (p.is_ideal)
          w0(m, IEN, k, j, i) = p.eint_inf;
        for (int n = nhydro; n < nhydro + nscalars; ++n)
          w0(m, n, k, j, i) = 0.0;
      });

  phydro->peos->PrimToCons(w0, phydro->u0, is, ie, js, je, ks, ke);
}
