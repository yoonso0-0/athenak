//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file gr_bhl.cpp
//! \brief GR hydro BHL accretion onto a Kerr black hole (G = c = M = 1),
//! with the wind blowing toward -x, optionally inclined toward -z. The
//! coordinates are Cartesian KS, Cartesian harmonic (-DCARTESIAN_HARMONIC=ON),
//! or harmonic-sliced Cartesian KS (-DHARMONIC_SLICED_KS=ON).
//!
//! Documentation sits next to the code: the initial wind and the meaning of
//! v_inf at InitialVelocity, boundaries at BhlBoundary, optional cooling at
//! TargetTemperatureCooling, history output at BhlHistory, and mirror symmetry at
//! BhlParameters. Spatial indices i, j are mesh components; I, J, K are
//! Cartesian harmonic components (with HARMONIC_SLICED_KS), as in
//! cartesian_harmonic.hpp.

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
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "coordinates/axisymmetric.hpp"
#include "coordinates/symmetric_sums.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "geodesic-grid/meridional_grid.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "srcterms/srcterms.hpp"

namespace {

struct VolumeHistoryGroup {
  const char *tag_prefix;
  const char *labels[3];
};

// Group g owns columns 3g..3g+2 of VolumeSum. The optional cooling group
// contains three scalars; all other groups are spatial vectors.
enum VolumeGroupIndex {
  kGroupGr,
  kGroupNewtonian,
  kGroupDeltaT,
#if HARMONIC_SLICED_KS_ENABLED
  kGroupGrHarmonic,
  kGroupDeltaTHarmonic,
#endif
  kGroupCooling,
  kVolumeGroupCount
};

constexpr VolumeHistoryGroup kVolumeGroups[] = {
    {"gr-", {"Gr_x", "Gr_y", "Gr_z"}},
    {"newtonian-", {"Nw_x", "Nw_y", "Nw_z"}},
    {"delta_T-", {"dT^t_x", "dT^t_y", "dT^t_z"}},
#if HARMONIC_SLICED_KS_ENABLED
    {"gr_harmonic-", {"GrH_X", "GrH_Y", "GrH_Z"}},
    {"delta_T_harmonic-", {"dT^T_X", "dT^T_Y", "dT^T_Z"}},
#endif
    {"cooling-", {"Lcool", "Lloss", "Lheat"}},
};
static_assert(sizeof(kVolumeGroups) / sizeof(kVolumeGroups[0]) ==
                  kVolumeGroupCount,
              "kVolumeGroups must list one entry per VolumeGroupIndex");
using VolumeSum = array_sum::array_type<Real, 3 * kVolumeGroupCount>;

} // namespace

namespace Kokkos {
template <> struct reduction_identity<VolumeSum> {
  KOKKOS_FORCEINLINE_FUNCTION
  static VolumeSum sum() { return VolumeSum(); }
};
} // namespace Kokkos

namespace {

struct BhlParameters {
  // ux_inf and uz_inf are the coordinate u^x and u^z of the wind.
  Real rho_inf, eint_inf, ux_inf, uz_inf, wind_rmin;
  // Proper cooling time (0 = no cooling) and target eint/rho.
  Real cooling_tau, cooling_eps_target;
  Real volume_rmin;
  std::vector<Real> volume_radii;
  // In axisymmetry fold[] is zero and symmetry_factor is one.
  // Mirror symmetry: a reflecting face at z = 0 (zero inclination; any spin) or
  // y = 0 (a = 0) is a mirror plane. fold[d] is +1 (-1) if the mesh covers
  // x_d >= 0 (<= 0) with a reflecting face at x_d = 0, else 0. History values
  // are full-domain: spheres sample mirror images, volume sums are scaled by
  // symmetry_factor (2 or 4), and reflection-odd components are zero. Headers
  // record symmetry_factor.
  int fold[3];
  int symmetry_factor;
};
BhlParameters bhl;

// Copy of the conserved variables on BhlBoundary's source planes, so that
// recovering the source-plane primitives does not modify u0 (see BhlBoundary).
// Released by a Kokkos finalize hook so that the View does not outlive Kokkos.
DvceArray5D<Real> bhl_cons_scratch;

// Black hole mass in code units (G = c = M = 1).
constexpr Real kMass = 1.0;

// Boyer-Lindquist radius minus the Cartesian spheroidal radius. The shift is
// M in Cartesian harmonic coordinates and zero with Kerr-Schild spatial
// coordinates.
#if CARTESIAN_HARMONIC_ENABLED
constexpr Real kRShift = kMass;
#else
constexpr Real kRShift = 0.0;
#endif

void BhlBoundary(Mesh *pm);
void TargetTemperatureCooling(Mesh *pm, const Real bdt);
void BhlHistory(HistoryData *pdata, Mesh *pm);

// Number of volume history groups in use.
int NumVolumeGroups() {
  return bhl.cooling_tau > 0.0 ? kVolumeGroupCount : kGroupCooling;
}

[[noreturn]] void Fatal(const std::string &message) {
  std::cerr << "### FATAL ERROR in " << __FILE__ << std::endl
            << message << std::endl;
  std::exit(EXIT_FAILURE);
}

// Reject malformed values instead of silently converting them to zero (cooling off).
Real ParseCoolingParameter(const std::string &name, const std::string &value) {
  std::istringstream stream(value);
  Real result;
  char extra;
  if (!(stream >> result) || !std::isfinite(result) || (stream >> extra))
    Fatal("<problem>/" + name + " must be a finite number.");
  return result;
}

std::vector<Real> ParseRadii(const std::string &name, std::string list) {
  std::replace(list.begin(), list.end(), ',', ' ');
  std::istringstream stream(list);
  std::vector<Real> radii;
  while (true) {
    stream >> std::ws;
    if (stream.eof())
      break;
    Real r;
    if (!(stream >> r) || !std::isfinite(r) || r <= 0.0) {
      Fatal("<problem>/" + name + " must contain finite, positive radii.");
    }
    radii.push_back(r);
  }
  return radii;
}

// Recover u^mu and u_mu from AthenaK's primitive variable uu^i.
KOKKOS_INLINE_FUNCTION
void GetFourVelocity(const Real glower[][4], const Real gupper[][4],
                     const Real uu_prim[3], Real u_upper[4], Real u_lower[4]) {
  // (summed in the order of symmetric_sums.hpp, as in SingleP2C_IdealGRHyd())
  const Real q = SpatialNormSq(glower, uu_prim[0], uu_prim[1], uu_prim[2]);
  const Real lorentz = sqrt(1.0 + q);
  const Real alpha = sqrt(-1.0 / gupper[0][0]);

  u_upper[0] = lorentz / alpha;

  for (int i = 1; i < 4; ++i)
    u_upper[i] = uu_prim[i - 1] - alpha * lorentz * gupper[0][i];
  for (int i = 0; i < 4; ++i)
    u_lower[i] = LowerIndex(glower, u_upper, i);
}

// Primitive uu^i of the initial wind.
//
// For r_BL < wind_rmin, uu^i = 0: gas at rest in the normal frame (u^i != 0),
// which is a valid state on both sides of the horizon. The initial data also
// set density and internal energy to their floors there.
//
// For r_BL >= wind_rmin, the wind has u^i = (ux_inf, 0, uz_inf), and u^t
// follows from u^mu u_mu = -1. u^i is uniform in
// - the mesh coordinates, for KS and Cartesian harmonic;
// - Cartesian harmonic coordinates, for harmonic-sliced KS (pulled back to the
//   mesh below).
// The metric is flat at infinity, so the coordinate speed |dx^i/dt| =
// |u^i|/u^t tends to v_inf there. At finite r, the coordinate and
// local-observer speeds differ from v_inf at O(M/r).
//
// Returns false, also with uu^i = 0, where the wind u^i cannot be used:
// g_tt >= 0 (ergoregion: no unique future-directed u^t) or
// alpha*u^t > gamma_max. Callers keep rho_inf and eint_inf in these cells.
KOKKOS_INLINE_FUNCTION
bool InitialVelocity(const Real glower[][4], const Real gupper[][4],
                     const Real x, const Real y, const Real z, const Real r_BL,
                     const Real spin, const Real wind_inner_radius,
                     const Real ux_inf, const Real uz_inf,
                     const Real max_lorentz_factor, Real uu_prim[3]) {
  uu_prim[0] = uu_prim[1] = uu_prim[2] = 0.0;
  if (r_BL < wind_inner_radius)
    return true;
  const Real g_tt = glower[0][0];
  if (!(g_tt < 0.0))
    return false;

  Real u[3] = {0.0, 0.0, 0.0};
#if HARMONIC_SLICED_KS_ENABLED
  // The uniform wind has u^Y = 0 in Cartesian harmonic coordinates; express it
  // in the mesh basis using u^i = (dx^i/dX^I) u^I.
  Real jacobian[3][3];
  cartesian_harmonic::SpatialJacobianAtKS(x, y, z, r_BL, spin, kMass, jacobian);
  for (int i = 0; i < 3; ++i)
    u[i] = jacobian[i][0] * ux_inf + jacobian[i][2] * uz_inf;
#else
  (void)x;
  (void)y;
  (void)z;
  (void)spin;
  u[0] = ux_inf;
  u[2] = uz_inf;
#endif

  // Solve g_tt (u^t)^2 + b u^t + c = 0 with
  //    b = 2 g_ti u^i
  //    c = g_ij u^i u^j + 1
  // with the spatial sums in the order of symmetric_sums.hpp
  const Real b = 2.0 * SpatialSum(glower[0][1] * u[0], glower[0][2] * u[1],
                                  glower[0][3] * u[2]);
  const Real c = SpatialNormSq(glower, u[0], u[1], u[2]) + 1.0;
  const Real alpha2 = -1.0 / gupper[0][0];

  // future-directed (positive) root, given g_tt < 0
  const Real ut = (b + sqrt(SQR(b) - 4.0 * g_tt * c)) / (-2.0 * g_tt);
  if (!(sqrt(alpha2) * ut <= max_lorentz_factor))
    return false;
  for (int d = 0; d < 3; ++d)
    uu_prim[d] = u[d] + alpha2 * ut * gupper[0][d + 1];
  return true;
}
} // namespace

//----------------------------------------------------------------------------------------
// Set parameters and callbacks on both fresh starts and restarts.
void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  // Validate the fluid, metric, and excision configuration.
  auto *pmbp = pmy_mesh_->pmb_pack;
  if (!pmbp->pcoord->is_general_relativistic || pmbp->phydro == nullptr ||
      pmbp->pmhd != nullptr || pmbp->prad != nullptr || pmbp->pz4c != nullptr) {
    Fatal("gr_bhl requires fixed-metric GR hydro, without MHD or radiation.");
  }
  const auto *psrc = pmbp->phydro->psrc;
  if (psrc != nullptr && (psrc->rel_cooling || psrc->ism_cooling)) {
    Fatal("gr_bhl does not support <hydro_srcterms>/rel_cooling or "
          "ism_cooling. Use <problem>/cooling_tau for GR cooling.");
  }
  const auto &coord = pmbp->pcoord->coord_data;
  const auto eos = pmbp->phydro->peos->eos_data;
  if (!eos.is_ideal || !std::isfinite(eos.gamma) || eos.gamma <= 1.0 ||
      eos.gamma > 2.0) {
    Fatal("gr_bhl requires an ideal-gas internal-energy EOS with 1 < gamma <= "
          "2.");
  }
  if (coord.is_minkowski || !coord.bh_excise || !std::isfinite(coord.bh_spin) ||
      std::abs(coord.bh_spin) > 1.0) {
    Fatal("gr_bhl requires a Kerr metric with |a| <= 1 and excise=true.");
  }
  // Boyer-Lindquist outer horizon r_+ = M + R_+, R_+ = sqrt(M^2 - a^2)
  const Real horizon = 1.0 + std::sqrt(1.0 - SQR(coord.bh_spin));
  if (!std::isfinite(coord.rexcise) || coord.rexcise <= 0.0 ||
      coord.rexcise > horizon || !std::isfinite(coord.dexcise) ||
      !std::isfinite(coord.pexcise) || coord.dexcise <= 0.0 ||
      coord.pexcise <= 0.0) {
    Fatal("Require 0 < r_excise <= r_horizon and positive excision "
          "density/pressure.");
  }

  // Asymptotic wind: rho_inf, v_inf (speed relative to the hole at infinity),
  // cs_inf (relativistic sound speed), and wind_inclination (degrees from the
  // equator toward -z, default 0).
  bhl.rho_inf = pin->GetReal("problem", "rho_inf");
  const Real v_inf = pin->GetReal("problem", "v_inf");
  const Real cs_inf = pin->GetReal("problem", "cs_inf");
  const Real gm1 = eos.gamma - 1.0;
  if (!std::isfinite(bhl.rho_inf) || bhl.rho_inf <= 0.0 ||
      !std::isfinite(v_inf) || v_inf < 0.0 || v_inf >= 1.0 ||
      !std::isfinite(cs_inf) || cs_inf <= 0.0 || SQR(cs_inf) >= gm1) {
    Fatal("Require rho_inf > 0, 0 <= v_inf < 1, and 0 < cs_inf^2 < gamma-1.");
  }
  bhl.eint_inf = bhl.rho_inf * SQR(cs_inf) / (eos.gamma * (gm1 - SQR(cs_inf)));
  // Optional cooling toward the temperature at which the adiabatic sound speed
  // is cooling_cs_target, by default that of the wind (see TargetTemperatureCooling).
  bhl.cooling_tau = ParseCoolingParameter(
      "cooling_tau", pin->GetOrAddString("problem", "cooling_tau", "0"));
  if (bhl.cooling_tau < 0.0)
    Fatal("<problem>/cooling_tau must be nonnegative (0 disables cooling).");
  // Recompute derived defaults on restart. GetOrAddReal would store rounded values.
  const Real cs_target = pin->DoesParameterExist("problem", "cooling_cs_target")
      ? ParseCoolingParameter("cooling_cs_target",
                              pin->GetString("problem", "cooling_cs_target"))
      : cs_inf;
  const Real cs2 = SQR(cs_target);
  if (cs_target <= 0.0 || cs2 <= 0.0 || cs2 >= gm1)
    Fatal("Require cooling_cs_target > 0 and cooling_cs_target^2 < gamma-1.");
  const bool cooling = bhl.cooling_tau > 0.0;
  if (cooling) {
    bhl.cooling_eps_target = cs2 / (eos.gamma * (gm1 - cs2));
    user_srcs = true;
    user_srcs_func = TargetTemperatureCooling;
  }
  // Coordinate u^i of the wind, not the primitive uu^i (see InitialVelocity).
  const Real inclination =
      pin->GetOrAddReal("problem", "wind_inclination", 0.0);
  const Real incl_rad = inclination * M_PI / 180.0;
  const Real uwind = v_inf / std::sqrt(1.0 - SQR(v_inf));
  // Round a direction cosine that vanishes analytically to exactly zero.
  // In floating point cos(pi/2) is 6e-17, not 0. BhlBoundary picks the inflow
  // faces from the sign of each component, so at 90 degrees that residue made
  // outer_x1 an inflow face while inner_x1 and the x2 faces were outflow,
  // breaking the axisymmetry of a wind along the spin axis. The residue
  // also entered the initial data.
  Real cos_incl = std::cos(incl_rad), sin_incl = std::sin(incl_rad);
  constexpr Real kAxisTol = 1.0e-12;
  if (std::abs(cos_incl) < kAxisTol) {
    cos_incl = 0.0;
    sin_incl = std::copysign(1.0, sin_incl);
  }
  if (std::abs(sin_incl) < kAxisTol) {
    sin_incl = 0.0;
    cos_incl = std::copysign(1.0, cos_incl);
  }
  bhl.ux_inf = -uwind * cos_incl;
  bhl.uz_inf = -uwind * sin_incl;
  if (pmbp->pcoord->axisymmetric && bhl.uz_inf != 0.0)
    Fatal("Axisymmetric BHL requires the wind to be parallel to x1.");
  // An inclined wind breaks the z = 0 mirror symmetry.
  if (bhl.uz_inf != 0.0 && (pmy_mesh_->mesh_bcs[4] == BoundaryFlag::reflect ||
                            pmy_mesh_->mesh_bcs[5] == BoundaryFlag::reflect)) {
    Fatal("A reflecting x3 face (z = 0 mirror plane) requires "
          "wind_inclination = 0.");
  }
  // Also needed on restarts, by the volume history's initial-data subtraction.
  bhl.wind_rmin = pin->GetOrAddReal("problem", "wind_rmin", 3.0);
  user_bcs_func = BhlBoundary;
  user_hist_func = BhlHistory;

  // Register one history tag per flux surface or integration volume.
  spherical_grids.clear();
  meridional_grids.clear();
  user_hist_tags.clear();
  bhl.volume_radii.clear();
  if (user_hist) {
    const bool cylindrical = pmbp->pcoord->axisymmetric;
    if (!pmy_mesh_->three_d && !cylindrical)
      Fatal("Spherical BHL histories require 3D or axisymmetric GR hydro.");
    const int old_nlev = pin->GetOrAddInteger("problem", "sphere_nlev", 5);
    const int nlev = pin->GetOrAddInteger("problem", "flux_nlev", old_nlev);
    const int ninterp = pin->GetOrAddInteger("problem", "flux_ninterp", -1);
    if (nlev < 1 ||
        (ninterp != -1 &&
         (ninterp < 1 || ninterp > 2 * pmy_mesh_->mb_indcs.ng + 1))) {
      Fatal("Require flux_nlev >= 1 and flux_ninterp=-1 or 1..2*nghost+1.");
    }
    int ntheta = 0;
    if (cylindrical) {
      // Older slice inputs specified only the geodesic level. Keep their
      // angular resolution increasing linearly with that level.
      if (nlev > std::numeric_limits<int>::max() / 16)
        Fatal("flux_nlev is too large to derive flux_ntheta.");
      ntheta = pin->GetOrAddInteger("problem", "flux_ntheta", 16 * nlev);
      if (ntheta < 2)
        Fatal("Require flux_ntheta >= 2 for axisymmetric fluxes.");
    }
    const std::string flux_list =
        pin->GetOrAddString("problem", "flux_radii", "12, 24");
    std::vector<Real> flux_radii{horizon};
    const auto extra = ParseRadii("flux_radii", flux_list);
    flux_radii.insert(flux_radii.end(), extra.begin(), extra.end());
    // Transverse mirror planes; the wind axis x is never one. Spheres may cross
    // them, since points beyond are sampled at their mirror images.
    const auto &size = pmy_mesh_->mesh_size;
    const Real lo[3] = {size.x1min, size.x2min, size.x3min};
    const Real hi[3] = {size.x1max, size.x2max, size.x3max};
    Real extent_xy = std::numeric_limits<Real>::max(), extent_z = extent_xy;
    bhl.symmetry_factor = 1;
    for (int d = 0; d < 3; ++d) {
      const bool fold_lo = d > 0 && lo[d] == 0.0 &&
                           pmy_mesh_->mesh_bcs[2 * d] == BoundaryFlag::reflect;
      const bool fold_hi =
          d > 0 && hi[d] == 0.0 &&
          pmy_mesh_->mesh_bcs[2 * d + 1] == BoundaryFlag::reflect;
      bhl.fold[d] = fold_lo ? 1 : (fold_hi ? -1 : 0);
      bhl.symmetry_factor *= (bhl.fold[d] != 0) ? 2 : 1;
      Real &extent = (d < 2) ? extent_xy : extent_z;
      if (!fold_lo)
        extent = std::min(extent, -lo[d]);
      if (!fold_hi)
        extent = std::min(extent, hi[d]);
    }
    if (cylindrical) {
      // The quadrature and ring volumes already cover all azimuths.
      bhl.symmetry_factor = 1;
      bhl.fold[1] = bhl.fold[2] = 0;
      extent_z = extent_xy;
    }
    for (std::size_t n = 0; n < flux_radii.size(); ++n) {
      const Real r_BL = flux_radii[n];
      const Real r_spheroidal = r_BL - kRShift;
      if (std::hypot(r_spheroidal, coord.bh_spin) >= extent_xy ||
          r_spheroidal >= extent_z || r_BL < horizon) {
        Fatal("Flux spheres must lie at or outside the horizon and inside "
              "the full mesh.");
      }
      if (std::find(flux_radii.begin(), flux_radii.begin() + n, r_BL) !=
          flux_radii.begin() + n) {
        Fatal("flux_radii must not duplicate a surface, including the horizon "
              "(flux0).");
      }
      if (cylindrical) {
        meridional_grids.push_back(
            std::make_unique<MeridionalGrid>(pmbp, ntheta, r_spheroidal, ninterp));
      } else {
        spherical_grids.push_back(
            std::make_unique<SphericalGrid>(pmbp, nlev, r_spheroidal, ninterp));
        if (bhl.symmetry_factor > 1)
          spherical_grids.back()->FoldInterpolationCoordinates(bhl.fold);
      }
      user_hist_tags.push_back("flux" + std::to_string(n));
    }

    // Volume masks share an inner radius and may have a common outer cutoff.
    bhl.volume_rmin = pin->DoesParameterExist("problem", "volume_rmin")
                          ? pin->GetReal("problem", "volume_rmin")
                          : horizon;
    bhl.volume_radii =
        ParseRadii("volume_radii",
                   pin->GetOrAddString("problem", "volume_radii", flux_list));
    if (!std::isfinite(bhl.volume_rmin) || bhl.volume_rmin < horizon) {
      Fatal("volume_rmin must be finite and at or outside the horizon.");
    }
    const Real rmax = pin->GetOrAddReal(
        "problem", "volume_integral_rmax",
        bhl.volume_radii.empty() ? horizon
                                 : *std::max_element(bhl.volume_radii.begin(),
                                                     bhl.volume_radii.end()));
    if (!std::isfinite(rmax) || rmax <= bhl.volume_rmin) {
      Fatal(
          "volume_integral_rmax must be finite and greater than volume_rmin.");
    }
    for (std::size_t n = 0; n < bhl.volume_radii.size(); ++n) {
      bhl.volume_radii[n] = std::min(bhl.volume_radii[n], rmax);
      if (bhl.volume_radii[n] <= bhl.volume_rmin) {
        Fatal("Each volume radius must exceed volume_rmin after the outer "
              "cutoff.");
      }
      for (int g = 0; g < NumVolumeGroups(); ++g) {
        user_hist_tags.push_back(kVolumeGroups[g].tag_prefix +
                                 std::to_string(n));
      }
    }
  }

  if (global_variable::my_rank == 0) {
    std::cout << "GR BHL wind: rho_inf=" << bhl.rho_inf << " v_inf=" << v_inf
              << " cs_inf=" << cs_inf << " eint_inf=" << bhl.eint_inf
              << " inclination=" << inclination << " deg" << std::endl;
    if (cooling) {
      std::cout << "GR BHL cooling: tau=" << bhl.cooling_tau
                << " target eint/rho=" << bhl.cooling_eps_target << std::endl;
    }
  }
  if (restart)
    return;

  // Initialize active cells; excised cells use the prescribed floor state.
  const auto indcs = pmy_mesh_->mb_indcs;
  auto w0 = pmbp->phydro->w0;
  const int nhydro = pmbp->phydro->nhydro;
  const int nvars = nhydro + pmbp->phydro->nscalars;
  const Real rho_inf = bhl.rho_inf, eint_inf = bhl.eint_inf,
             ux_inf = bhl.ux_inf, uz_inf = bhl.uz_inf;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const auto excision = pmbp->pcoord->excision_floor;
  const auto size = pmbp->pmb->mb_size;
  const Real spin = coord.bh_spin;
  // Uniform wind outside wind_rmin; floor density and internal energy with
  // uu^i = 0 inside. See InitialVelocity.
  const Real gamma_max = eos.gamma_max;
  const Real wind_rmin = bhl.wind_rmin;
  const Real rho_floor = eos.dfloor, eint_floor = eos.pfloor / gm1;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nkji = nx3 * nx2 * nx1, nji = nx2 * nx1;
  int nfallback = 0;
  Kokkos::parallel_reduce(
      "bhl_initial_state",
      Kokkos::RangePolicy<>(DevExeSpace(), 0, pmbp->nmb_thispack * nkji),
      KOKKOS_LAMBDA(const int idx, int &nfb) {
        const int m = idx / nkji;
        const int k = (idx - m * nkji) / nji + ks;
        const int j = ((idx - m * nkji) % nji) / nx1 + js;
        const int i = idx % nx1 + is;
        const bool excised = excision(m, k, j, i);
        w0(m, IDN, k, j, i) = excised ? coord.dexcise : rho_inf;
        w0(m, IEN, k, j, i) = excised ? coord.pexcise / gm1 : eint_inf;
        Real uu[3] = {0.0, 0.0, 0.0};
        if (!excised) {
          const Real x = CellCenterX(i - is, nx1, size.d_view(m).x1min,
                                     size.d_view(m).x1max);
          const Real y = CellCenterX(j - js, nx2, size.d_view(m).x2min,
                                     size.d_view(m).x2max);
          const Real z = CellCenterX(k - ks, nx3, size.d_view(m).x3min,
                                     size.d_view(m).x3max);
          Real glower[4][4], gupper[4][4];
          ComputeMetricAndInverse(x, y, z, false, spin, glower, gupper);
          const Real r_BL = BoyerLindquistRadius(x, y, z, false, spin);
          if (r_BL < wind_rmin) {
            w0(m, IDN, k, j, i) = rho_floor;
            w0(m, IEN, k, j, i) = eint_floor;
          }
          if (!InitialVelocity(glower, gupper, x, y, z, r_BL, spin, wind_rmin,
                               ux_inf, uz_inf, gamma_max, uu)) {
            ++nfb;
          }
        }
        w0(m, IVX, k, j, i) = uu[0];
        w0(m, IVY, k, j, i) = uu[1];
        w0(m, IVZ, k, j, i) = uu[2];
        for (int n = nhydro; n < nvars; ++n)
          w0(m, n, k, j, i) = 0.0;
      },
      Kokkos::Sum<int>(nfallback));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &nfallback, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
#endif
  if (global_variable::my_rank == 0) {
    std::cout << "GR BHL init: " << nfallback
              << " cells outside wind_rmin cannot assign u^i (g_tt >= 0 or"
              << " Lorentz factor > gamma_max); they keep rho_inf and start at"
              << " rest in the normal frame (primitive uu^i = 0, not u^i = 0)"
              << std::endl;
  }
  pmbp->phydro->peos->PrimToCons(w0, pmbp->phydro->u0, is, indcs.ie, js,
                                 indcs.je, ks, indcs.ke);
}

namespace {

//----------------------------------------------------------------------------------------
// Ghost cells on inflow faces (outer_x1 unless the inclination is +-90 degrees,
// plus outer_x3 or inner_x3 for positive or negative inclination) hold the
// initial wind at the ghost cell centers, with InitialVelocity's wind_rmin and
// fallback. Other user faces use primitive diode outflow: copy the adjacent
// active state and clip inflowing normal velocity.
//
// Sweep each direction, including transverse ghosts, to fill faces, edges, and
// corners. Recover primitives on source planes, then convert user ghosts at
// their own locations.
void BhlBoundary(Mesh *pm) {
  auto *phydro = pm->pmb_pack->phydro;
  const auto indcs = pm->mb_indcs;
  const auto size = pm->pmb_pack->pmb->mb_size;
  const auto coord = pm->pmb_pack->pcoord->coord_data;
  const auto mb_bcs = pm->pmb_pack->pmb->mb_bcs;
  auto w0 = phydro->w0;
  auto u0 = phydro->u0;
  const int nhydro = phydro->nhydro;
  const int nvars = nhydro + phydro->nscalars;
  const Real gamma = phydro->peos->eos_data.gamma;
  const Real gamma_max = phydro->peos->eos_data.gamma_max;
  const Real rho_inf = bhl.rho_inf, eint_inf = bhl.eint_inf,
             ux_inf = bhl.ux_inf, uz_inf = bhl.uz_inf,
             wind_rmin = bhl.wind_rmin;
  // Coordinate u^i of the wind along each axis; it flows in through the inner
  // face where positive and through the outer face where negative.
  const Real uwind[3] = {ux_inf, 0.0, uz_inf};
  const int starts[3] = {indcs.is, indcs.js, indcs.ks};
  const int ends[3] = {indcs.ie, indcs.je, indcs.ke};
  const int ncells[3] = {indcs.nx1 + 2 * indcs.ng,
                         indcs.nx2 > 1 ? indcs.nx2 + 2 * indcs.ng : 1,
                         indcs.nx3 > 1 ? indcs.nx3 + 2 * indcs.ng : 1};
  const int ndim = pm->three_d ? 3 : (pm->two_d ? 2 : 1);

  // ConsToPrim also resets the conserved variables wherever a floor, the
  // velocity ceiling, a c2p failure or excision applies. The source-plane
  // refresh below covers those planes in every MeshBlock of the pack, not only
  // at physical boundaries, so running it on u0 would apply that reset a second
  // time (Hydro::ConToPrim follows) on the faces of interior MeshBlocks. The
  // reset is not bitwise idempotent, so a full-domain run differed at round-off
  // from the same problem with a reflecting face at the symmetry plane.
  // Recover the primitives from a copy of each plane instead, so that only w0
  // is refreshed.
  auto &uscr = bhl_cons_scratch;
  if (uscr.extent(0) != u0.extent(0) || uscr.extent(1) != u0.extent(1) ||
      uscr.extent(2) != u0.extent(2) || uscr.extent(3) != u0.extent(3) ||
      uscr.extent(4) != u0.extent(4)) {
    static bool hook_registered = false;
    if (!hook_registered) {
      Kokkos::push_finalize_hook(
          []() { bhl_cons_scratch = DvceArray5D<Real>(); });
      hook_registered = true;
    }
    uscr = DvceArray5D<Real>(
        Kokkos::view_alloc("bhl_cons_scratch", Kokkos::WithoutInitializing),
        u0.extent(0), u0.extent(1), u0.extent(2), u0.extent(3), u0.extent(4));
  }
  const int ncons = u0.extent_int(1);

  for (int dir = 0; dir < ndim; ++dir) {
    const int inner = 2 * dir, outer = inner + 1;
    if (pm->mesh_bcs[inner] != BoundaryFlag::user &&
        pm->mesh_bcs[outer] != BoundaryFlag::user)
      continue;
    // Transverse ghosts can adjoin another MeshBlock while still lying on this
    // physical boundary, so every sweep must include them.
    int lower[3] = {0, 0, 0};
    int upper[3] = {ncells[0] - 1, ncells[1] - 1, ncells[2] - 1};

    // Refresh both source planes before constructing the ghost states.
    for (int side = 0; side < 2; ++side) {
      if (pm->mesh_bcs[inner + side] != BoundaryFlag::user)
        continue;
      const int plane = side == 0 ? starts[dir] : ends[dir];
      lower[dir] = upper[dir] = plane;
      auto scr = uscr;
      par_for(
          "bhl_plane_copy", DevExeSpace(), 0, pm->pmb_pack->nmb_thispack - 1,
          lower[2], upper[2], lower[1], upper[1], lower[0], upper[0],
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
            for (int n = 0; n < ncons; ++n)
              scr(m, n, k, j, i) = u0(m, n, k, j, i);
          });
      phydro->peos->ConsToPrim(uscr, w0, false, lower[0], upper[0], lower[1],
                               upper[1], lower[2], upper[2]);
    }

    lower[dir] = 0;
    upper[dir] = ncells[dir] - 1;
    const int start = starts[dir], end = ends[dir];
    const bool inflow_lo = uwind[dir] > 0.0, inflow_hi = uwind[dir] < 0.0;
    par_for(
        "bhl_boundary", DevExeSpace(), 0, pm->pmb_pack->nmb_thispack - 1,
        lower[2], upper[2], lower[1], upper[1], lower[0], upper[0],
        KOKKOS_LAMBDA(int m, int k, int j, int i) {
          const int index = dir == 0 ? i : (dir == 1 ? j : k);
          if (index >= start && index <= end)
            return;
          const bool low = index < start;
          if (mb_bcs.d_view(m, low ? inner : outer) != BoundaryFlag::user)
            return;
          int si = i, sj = j, sk = k;
          if (dir == 0)
            si = low ? start : end;
          if (dir == 1)
            sj = low ? start : end;
          if (dir == 2)
            sk = low ? start : end;

          // The upstream wind and the densitized conserved variables use the
          // metric at the destination ghost cell.
          const Real x =
              CellCenterX(i - indcs.is, indcs.nx1, size.d_view(m).x1min,
                          size.d_view(m).x1max);
          const Real y =
              CellCenterX(j - indcs.js, indcs.nx2, size.d_view(m).x2min,
                          size.d_view(m).x2max);
          const Real z =
              CellCenterX(k - indcs.ks, indcs.nx3, size.d_view(m).x3min,
                          size.d_view(m).x3max);
          Real glower[4][4], gupper[4][4];
          ComputeMetricAndInverse(x, y, z, false, coord.bh_spin, glower,
                                  gupper);

          // Prescribe the initial-data state on the faces the wind flows
          // into; copy and clip the other boundary states.
          if (low ? inflow_lo : inflow_hi) {
            Real uu[3];
            InitialVelocity(glower, gupper, x, y, z,
                            BoyerLindquistRadius(x, y, z, false, coord.bh_spin),
                            coord.bh_spin, wind_rmin, ux_inf, uz_inf, gamma_max,
                            uu);
            w0(m, IDN, k, j, i) = rho_inf;
            w0(m, IEN, k, j, i) = eint_inf;
            w0(m, IVX, k, j, i) = uu[0];
            w0(m, IVY, k, j, i) = uu[1];
            w0(m, IVZ, k, j, i) = uu[2];
            for (int n = nhydro; n < nvars; ++n)
              w0(m, n, k, j, i) = 0.0;
          } else {
            for (int n = 0; n < nvars; ++n) {
              Real value = w0(m, n, sk, sj, si);
              if (n == IVX + dir)
                value = low ? fmin(0.0, value) : fmax(0.0, value);
              w0(m, n, k, j, i) = value;
            }
          }

          HydPrim1D w;
          w.d = w0(m, IDN, k, j, i);
          w.e = w0(m, IEN, k, j, i);
          w.vx = w0(m, IVX, k, j, i);
          w.vy = w0(m, IVY, k, j, i);
          w.vz = w0(m, IVZ, k, j, i);
          HydCons1D u;
          SingleP2C_IdealGRHyd(glower, gupper, w, gamma, u);
          const Real sqrt_mg = SqrtMinusDetMetric(glower, gupper);
          u0(m, IDN, k, j, i) = sqrt_mg * u.d;
          u0(m, IEN, k, j, i) = sqrt_mg * u.e;
          u0(m, IM1, k, j, i) = sqrt_mg * u.mx;
          u0(m, IM2, k, j, i) = sqrt_mg * u.my;
          u0(m, IM3, k, j, i) = sqrt_mg * u.mz;
          for (int n = nhydro; n < nvars; ++n)
            u0(m, n, k, j, i) = sqrt_mg * u.d * w0(m, n, k, j, i);
        });
  }
}

//----------------------------------------------------------------------------------------
// Fluid-frame cooling rate per unit volume, negative for heating:
//   (eint - eint_target)/tau = rho (T - T_target)/((gamma-1) tau), T = P/rho,
// with a uniform proper cooling time tau.
KOKKOS_INLINE_FUNCTION
Real CoolingRate(const Real rho, const Real eint, const Real tau,
                 const Real eps_target) {
  return (eint - rho * eps_target) / tau;
}

//----------------------------------------------------------------------------------------
// Cooling (T > T_target) and heating (T < T_target), isotropic in the fluid
// frame:
//   nabla_mu T^mu_nu = -CoolingRate u_nu.
// The evolved energy is sqrt(-g) (T^t_t + rho u^t), equal to -eint for gas at
// rest in flat space, so cooling raises it (u_t < 0).
//
// The source is explicit and does not limit the time step. A forward-Euler step,
// such as the first RK2 stage, overshoots T_target for dt > u^t tau, and RK2 is
// unstable for dt > 2 u^t tau. Check dt << tau before using a small tau.
void TargetTemperatureCooling(Mesh *pm, const Real bdt) {
  const auto indcs = pm->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const auto size = pm->pmb_pack->pmb->mb_size;
  const auto excision = pm->pmb_pack->pcoord->excision_floor;
  const Real spin = pm->pmb_pack->pcoord->coord_data.bh_spin;
  const auto w0 = pm->pmb_pack->phydro->w0;
  auto u0 = pm->pmb_pack->phydro->u0;
  const Real tau = bhl.cooling_tau, eps_target = bhl.cooling_eps_target;
  par_for(
      "bhl_cooling", DevExeSpace(), 0, pm->pmb_pack->nmb_thispack - 1, ks,
      indcs.ke, js, indcs.je, is, indcs.ie,
      KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
        if (excision(m, k, j, i))
          return;
        const Real x = CellCenterX(i - is, indcs.nx1, size.d_view(m).x1min,
                                   size.d_view(m).x1max);
        const Real y = CellCenterX(j - js, indcs.nx2, size.d_view(m).x2min,
                                   size.d_view(m).x2max);
        const Real z = CellCenterX(k - ks, indcs.nx3, size.d_view(m).x3min,
                                   size.d_view(m).x3max);
        Real glower[4][4], gupper[4][4];
        ComputeMetricAndInverse(x, y, z, false, spin, glower, gupper);
        const Real uu[3] = {w0(m, IVX, k, j, i), w0(m, IVY, k, j, i),
                            w0(m, IVZ, k, j, i)};
        Real u_upper[4], u_lower[4];
        GetFourVelocity(glower, gupper, uu, u_upper, u_lower);

        const Real loss = bdt * SqrtMinusDetMetric(glower, gupper) *
                          CoolingRate(w0(m, IDN, k, j, i), w0(m, IEN, k, j, i),
                                      tau, eps_target);
        u0(m, IEN, k, j, i) -= loss * u_lower[0];
        u0(m, IM1, k, j, i) -= loss * u_lower[1];
        u0(m, IM2, k, j, i) -= loss * u_lower[2];
        u0(m, IM3, k, j, i) -= loss * u_lower[3];
      });
}

//----------------------------------------------------------------------------------------
// F_i = (1/2) T^{mu nu} d_i g_{mu nu} for one spatial derivative dg = d_i g,
// with T^{mu nu} = rho h u^mu u^nu + P g^{mu nu} (enthalpy = rho h,
// pressure = P). The sum runs over mu <= nu: each off-diagonal term occurs
// twice, canceling the overall factor of 1/2.
KOKKOS_INLINE_FUNCTION
Real ContractVolumeSrcTerm(const Real u_upper[4], const Real gupper[][4],
                           const Real dg[][4], const Real enthalpy,
                           const Real pressure) {
  Real source = 0.0;
  for (int mu = 0; mu < 4; ++mu) {
    for (int nu = mu; nu < 4; ++nu) {
      // T^{mu nu}
      const Real stress =
          enthalpy * u_upper[mu] * u_upper[nu] + pressure * gupper[mu][nu];
      source += (mu == nu ? 0.5 : 1.0) * dg[mu][nu] * stress;
    }
  }
  return source;
}

//----------------------------------------------------------------------------------------
// Surface flux columns: one block of kFluxesPerChart per chart, in the same
// order.
constexpr int kFluxesPerChart = 6;
constexpr const char *kSurfaceLabels[] = {
    "mdot",  "edot",  "ldot",  "Pdot_x",  "Pdot_y",  "Pdot_z",
#if HARMONIC_SLICED_KS_ENABLED
    "mdotH", "edotH", "ldotH", "PdotH_X", "PdotH_Y", "PdotH_Z",
#endif
};
constexpr int kSurfaceColumns =
    sizeof(kSurfaceLabels) / sizeof(kSurfaceLabels[0]);
static_assert(kSurfaceColumns % kFluxesPerChart == 0,
              "kSurfaceLabels must hold whole per-chart blocks");

#if HARMONIC_SLICED_KS_ENABLED
// Map a KS-spatial position and u^mu to Cartesian harmonic coordinates with
// X = x - M n(x) (HarmonicPositionFromKS, the position map also used inside
// SpatialJacobianAtKS). Dual numbers differentiate X in the KS chart, so this
// applies dX/dx without using the Jacobian dx/dX of SpatialJacobianAtKS. Both
// charts share T, so u^T is unchanged.
KOKKOS_INLINE_FUNCTION
void PushToHarmonicCoords(const Real x_KS[3], const Real r_BL, const Real spin,
                          const Real u_upper[4], Real x_H[3],
                          Real u_upper_H[4]) {
  using cartesian_harmonic::Dual;
  Dual x_KS_dual[3], r_BL_dual, nhat[3], x_H_dual[3];
  cartesian_harmonic::MakeDualKSPosition(x_KS[0], x_KS[1], x_KS[2], r_BL, spin,
                                         x_KS_dual, r_BL_dual);
  cartesian_harmonic::HarmonicPositionFromKS(x_KS_dual[0], x_KS_dual[1],
                                             x_KS_dual[2], r_BL_dual, spin,
                                             kMass, nhat, x_H_dual);

  // u^I = (dX^I/dx^i) u^i
  u_upper_H[0] = u_upper[0];
  for (int i_H = 0; i_H < 3; ++i_H) {
    x_H[i_H] = x_H_dual[i_H].v;
    u_upper_H[i_H + 1] = 0.0;
    for (int i = 0; i < 3; ++i)
      u_upper_H[i_H + 1] += x_H_dual[i_H].d[i] * u_upper[i + 1];
  }
}
#endif

// Fluxes through one sphere of constant r_BL: the horizon (flux0),
// then flux_radii (flux1, ...; default "12, 24").
//
// With dW = (r_BL^2 + a^2 cos^2(theta)) dOmega,
//    mdot = -int rho u^r dW,
//    edot = int T^r_t dW,
//    ldot = int T^r_phi dW,
//    Pdot_i = int T^r_i dW,
// with mdot and edot positive for inflow, and ldot and Pdot_i outward.
//
// With HARMONIC_SLICED_KS, also
//   mdotH, edotH, ldotH: the same fluxes recomputed in Cartesian harmonic
//     coordinates. They should agree with mdot, edot, ldot since both charts
//     share T and the axial Killing vector.
//   PdotH_I = int T^r_i Lambda^i_I dW, along the harmonic translations
//     Lambda^i_I = dx^i/dX^I (SpatialJacobianAtKS).
//
// Angular sampling: flux_ntheta ring nodes in axisymmetry, flux_nlev in 3D.
// Spatial interpolation uses flux_ninterp points per active dimension.
template <typename Grid>
void SurfaceHistory(HistoryData *pdata, Mesh *pm, Grid &grid) {
  auto *phydro = pm->pmb_pack->phydro;
  constexpr bool cylindrical = std::is_same_v<Grid, MeridionalGrid>;
  const Real spin = pm->pmb_pack->pcoord->coord_data.bh_spin;
  const Real gamma = phydro->peos->eos_data.gamma;
  pdata->nhist = kSurfaceColumns;
  for (int n = 0; n < pdata->nhist; ++n)
    pdata->label[n] = kSurfaceLabels[n];
  pdata->symmetry_factor = bhl.symmetry_factor;

  // The flux surface has constant spheroidal radius in the mesh coordinates:
  //  * r_BL with KS spatial coordinates (KS and harmonic-sliced KS)
  //  * R = r_BL - M in Cartesian harmonic coordinates.
  const Real r_spheroidal = grid.radius;
  const Real r_BL = r_spheroidal + kRShift;
  pdata->header_params = {{"radius", r_BL},
                          {"nangles", static_cast<Real>(grid.nangles)},
                          {"flux_ninterp", static_cast<Real>(grid.ninterp)}};

  // Angles owned by another rank interpolate to zero and add nothing here;
  // the history writer sums the ranks.
  if constexpr (cylindrical)
    grid.InterpolateToArc(phydro->nhydro, phydro->w0);
  else
    grid.InterpolateToSphere(phydro->nhydro, phydro->w0);
  for (int n = 0; n < grid.nangles; ++n) {
    const Real rho = grid.interp_vals.h_view(n, IDN);
    const Real eint = grid.interp_vals.h_view(n, IEN);

    // The meridian lies in x3 = 0. Its weights already integrate around x1.
    Real x_cartesian[3];
    Real cos_theta = 0.0;
    Real dOmega;
    if constexpr (cylindrical) {
      x_cartesian[0] = grid.interp_coord(n, 0);
      x_cartesian[1] = grid.interp_coord(n, 1);
      x_cartesian[2] = 0.0;
      dOmega = grid.solid_angles(n);
    } else {
      dOmega = grid.solid_angles.h_view(n);
      // Recover the original point from the ingoing-Kerr angles. In a
      // reflected domain interp_coord may contain its mirror image.
      const Real theta = grid.polar_pos.h_view(n, 0);
      const Real phi = grid.polar_pos.h_view(n, 1);
      cos_theta = cos(theta);
      x_cartesian[0] = (r_spheroidal * cos(phi) - spin * sin(phi)) * sin(theta);
      x_cartesian[1] = (r_spheroidal * sin(phi) + spin * cos(phi)) * sin(theta);
      x_cartesian[2] = r_spheroidal * cos_theta;
    }

    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x_cartesian[0], x_cartesian[1], x_cartesian[2],
                            false, spin, glower, gupper);

    // Interpolate and compute the 4-velocity
    Real u_upper[4], u_lower[4];
    Real uu[3] = {grid.interp_vals.h_view(n, IVX),
                  grid.interp_vals.h_view(n, IVY),
                  grid.interp_vals.h_view(n, IVZ)};
    // For a point sampled at its mirror image, restore the velocity at
    // the original point by reversing the component normal to each mirror.
    // The wind axis x is never a mirror.
    for (int d = 1; d < 3; ++d) {
      if (bhl.fold[d] * x_cartesian[d] < 0.0)
        uu[d] = -uu[d];
    }
    GetFourVelocity(glower, gupper, uu, u_upper, u_lower);

    // Both quadratures supply the full solid-angle measure.
    const Real sqrtdet_dOmega = (SQR(r_BL) + SQR(spin * cos_theta)) * dOmega;

    const Real enthalpy = rho + gamma * eint;
    const Real pressure = (gamma - 1.0) * eint;

    // Equals dr_BL/dx_KS without any flag or using HARMONIC_SLICED_KS
    // Equals dR/dx_H if using CARTESIAN_HARMONIC
    // Either way ur below is u^{r_BL}, since R and r_BL differ by a constant.
    Real drsph_dx[3];
    cartesian_harmonic::SpheroidalRadiusGradient(x_cartesian[0], x_cartesian[1],
                                                 x_cartesian[2], r_spheroidal,
                                                 spin, drsph_dx);
    const Real ur = drsph_dx[0] * u_upper[1] + drsph_dx[1] * u_upper[2] +
                    drsph_dx[2] * u_upper[3];
    const Real u_phi =
        -x_cartesian[1] * u_lower[1] + x_cartesian[0] * u_lower[2];

    pdata->hdata[0] -= rho * ur * sqrtdet_dOmega;
    pdata->hdata[1] += enthalpy * ur * u_lower[0] * sqrtdet_dOmega;
    pdata->hdata[2] += enthalpy * ur * u_phi * sqrtdet_dOmega;

    // T^r_i = rho h u^r u_i + P dr/dx^i in the mesh basis.
    Real momentum_flux[3];
    for (int i = 0; i < 3; ++i) {
      momentum_flux[i] =
          enthalpy * ur * u_lower[i + 1] + pressure * drsph_dx[i];
      pdata->hdata[3 + i] += momentum_flux[i] * sqrtdet_dOmega;
    }
#if HARMONIC_SLICED_KS_ENABLED
    // T^r_I = Lambda^i_I T^r_i. Lambda varies over the sphere, so project the
    // full flux, including pressure, at each angular sample.

    // jacobian Lambda^i_I = dx_KS^i / dx_H^I
    Real jacobian[3][3];
    cartesian_harmonic::SpatialJacobianAtKS(x_cartesian[0], x_cartesian[1],
                                            x_cartesian[2], r_BL, spin, kMass,
                                            jacobian);
    for (int i_H = 0; i_H < 3; ++i_H) {
      Real momentum_flux_H = 0.0;
      for (int i = 0; i < 3; ++i)
        momentum_flux_H += jacobian[i][i_H] * momentum_flux[i];
      pdata->hdata[kFluxesPerChart + 3 + i_H] +=
          momentum_flux_H * sqrtdet_dOmega;
    }

    // Recompute mdot, edot and ldot in Cartesian harmonic coordinates, to check
    // the coordinate map and both metrics. Each step uses the harmonic version:
    //  - position x_H and velocity u^I = (dx_H^I/dx_KS^i) u^i,
    //  - u_I and u_T lowered with the Cartesian harmonic metric,
    //  - u^r from the gradient of R = r_BL - M.
    // u^r, u_T and u_phi equal the values above mathematically, so the fluxes
    // agree to round-off. rho, enthalpy and sqrtdet_dOmega are reused, not
    // checked.
    Real x_H[3], u_upper_H[4], glower_H[4][4];
    PushToHarmonicCoords(x_cartesian, r_BL, spin, u_upper, x_H, u_upper_H);
    cartesian_harmonic::LowerMetric(x_H[0], x_H[1], x_H[2], false, spin,
                                    glower_H);
    Real u_lower_H[4] = {0.0, 0.0, 0.0, 0.0};
    for (int mu = 0; mu < 4; ++mu) {
      for (int nu = 0; nu < 4; ++nu)
        u_lower_H[mu] += glower_H[mu][nu] * u_upper_H[nu];
    }
    // dR_dx_H[i_H] = dR/dX^I, gradient of R = r_BL - M at the harmonic position
    Real dR_dx_H[3];
    cartesian_harmonic::SpheroidalRadiusGradient(x_H[0], x_H[1], x_H[2],
                                                 r_BL - kMass, spin, dR_dx_H);
    const Real ur_H = dR_dx_H[0] * u_upper_H[1] + dR_dx_H[1] * u_upper_H[2] +
                      dR_dx_H[2] * u_upper_H[3];
    const Real u_phi_H = -x_H[1] * u_lower_H[1] + x_H[0] * u_lower_H[2];
    Real *fluxes_H = pdata->hdata + kFluxesPerChart;
    fluxes_H[0] -= rho * ur_H * sqrtdet_dOmega;
    fluxes_H[1] += enthalpy * ur_H * u_lower_H[0] * sqrtdet_dOmega;
    fluxes_H[2] += enthalpy * ur_H * u_phi_H * sqrtdet_dOmega;
#endif
  }
  if (cylindrical) {
    for (int n = 0; n < kSurfaceColumns; n += kFluxesPerChart) {
      pdata->hdata[n + 2] = 0.0;  // ldot about z
      pdata->hdata[n + 4] = pdata->hdata[n + 5] = 0.0;
    }
  }
}

//----------------------------------------------------------------------------------------
// Integrate every volume group over active cells with
// inner_radius < r_BL < outer_radius:
//   Gr_i = int sqrt(-g) (T^{mu nu}/2) d_i g_{mu nu} d^3x (GR force on the gas),
//   Nw_i = int rho x_i/|x|^3 d^3x (Newtonian force on the hole, so
//     Gr_i ~ -Nw_i in the Newtonian limit),
//   dT^t_i = int sqrt(-g) (T^t_i - T^t_i[initial data]) d^3x, with the initial
//     state re-evaluated on the current mesh.
// With HARMONIC_SLICED_KS, also
//   GrH_I: Gr_i with d_i g replaced by the Lie derivative of the mesh metric
//     along the harmonic translations xi_I = Lambda^i_I partial_i;
//   dT^T_I: dT^t_i projected onto xi_I.
// With cooling, also
//   Lcool = -int sqrt(-g) CoolingRate u_t d^3x (net Killing energy removed
//     from the gas per unit mesh time, in the same convention as edot).
//   Lloss and Lheat use max(CoolingRate, 0) and max(-CoolingRate, 0),
//     respectively, so Lcool = Lloss - Lheat.
void IntegrateVolumeHistory(Mesh *pm, const Real inner_radius,
                            const Real outer_radius, VolumeSum &sum) {
  const auto indcs = pm->mb_indcs;
  const auto size = pm->pmb_pack->pmb->mb_size;
  const Real spin = pm->pmb_pack->pcoord->coord_data.bh_spin;
  const Real gamma = pm->pmb_pack->phydro->peos->eos_data.gamma;
  const auto w0 = pm->pmb_pack->phydro->w0;
  const Real gamma_max = pm->pmb_pack->phydro->peos->eos_data.gamma_max;
  const Real rho_inf = bhl.rho_inf, eint_inf = bhl.eint_inf,
             ux_inf = bhl.ux_inf, uz_inf = bhl.uz_inf,
             wind_rmin = bhl.wind_rmin;
  const Real cooling_tau = bhl.cooling_tau,
             cooling_eps_target = bhl.cooling_eps_target;
  const int nji = indcs.nx2 * indcs.nx1;
  const bool cylindrical = pm->pmb_pack->pcoord->axisymmetric;
  const int nkji = indcs.nx3 * nji;
  Kokkos::parallel_reduce(
      "bhl_volume_history",
      Kokkos::RangePolicy<>(DevExeSpace(), 0,
                            pm->pmb_pack->nmb_thispack * nkji),
      KOKKOS_LAMBDA(const int idx, VolumeSum &accum) {
        const int m = idx / nkji;
        const int k = (idx - m * nkji) / nji + indcs.ks;
        const int j = ((idx - m * nkji) % nji) / indcs.nx1 + indcs.js;
        const int i = idx % indcs.nx1 + indcs.is;
        const Real x = CellCenterX(i - indcs.is, indcs.nx1,
                                   size.d_view(m).x1min, size.d_view(m).x1max);
        const Real y = CellCenterX(j - indcs.js, indcs.nx2,
                                   size.d_view(m).x2min, size.d_view(m).x2max);
        const Real z = CellCenterX(k - indcs.ks, indcs.nx3,
                                   size.d_view(m).x3min, size.d_view(m).x3max);
        const Real r_BL = BoyerLindquistRadius(x, y, z, false, spin);
        if (r_BL <= inner_radius || r_BL >= outer_radius)
          return;

        Real glower[4][4], gupper[4][4];
        ComputeMetricAndInverse(x, y, z, false, spin, glower, gupper);

        // Compute 4-velocity from prim variable
        const Real uu[3] = {w0(m, IVX, k, j, i), w0(m, IVY, k, j, i),
                            w0(m, IVZ, k, j, i)};
        Real u_upper[4], u_lower[4];
        GetFourVelocity(glower, gupper, uu, u_upper, u_lower);

        const auto &s = size.d_view(m);
        const Real vol = cylindrical ? axisymmetric::RingVolume(s, y)
                                     : s.dx1 * s.dx2 * s.dx3;
        const Real volume_weight = vol * SqrtMinusDetMetric(glower, gupper);

        const Real rho = w0(m, IDN, k, j, i);
        const Real eint = w0(m, IEN, k, j, i);
        const Real enthalpy = rho + gamma * eint;
        const Real pressure = (gamma - 1.0) * eint;

        // Below, p and q are the spatial indices i and j of the formulas, since
        // i, j, k are the cell indices here.

        // GR analog of the gravitational force: (1/2) T^{mu nu} d_i g_{mu nu}
        Real dg[3][4][4];
        Real volume_src_term[3];
        ComputeMetricDerivatives(x, y, z, false, spin, dg[0], dg[1], dg[2]);
        for (int p = 0; p < 3; ++p) {
          volume_src_term[p] =
              ContractVolumeSrcTerm(u_upper, gupper, dg[p], enthalpy, pressure);
          accum.the_array[3 * kGroupGr + p] +=
              volume_weight * volume_src_term[p];
        }

        // (approximate) Newtonian gravitational force:
        //    rho x_i/|x|^3 (without sqrt(-g))
        const Real pos[3] = {x, y, z};
        const Real rad2 = SQR(x) + SQR(y) + SQR(z);
        for (int p = 0; p < 3; ++p) {
          accum.the_array[3 * kGroupNewtonian + p] +=
              vol * rho * pos[p] / (rad2 * sqrt(rad2));
        }

        // Change in momentum density since the initial data:
        // T^t_i - T^t_i[initial data], with T^t_i = rho h u^t u_i.
        //
        // The initial state is rebuilt with rho_inf and eint_inf in every cell.
        // The initial data used floor values instead for r_BL < wind_rmin, but
        // uu^i = 0 there, so u_i = 0 and T^t_i[initial data] = 0 either way.
        // Excised cells need no treatment: they all lie at r_BL <= horizon.
        Real uu_init[3];
        InitialVelocity(glower, gupper, x, y, z, r_BL, spin, wind_rmin, ux_inf,
                        uz_inf, gamma_max, uu_init);

        Real u_upper_init[4], u_lower_init[4];
        GetFourVelocity(glower, gupper, uu_init, u_upper_init, u_lower_init);

        const Real enthalpy_init = rho_inf + gamma * eint_inf;

        Real delta_momentum[3];
        for (int p = 0; p < 3; ++p) {
          delta_momentum[p] =
              enthalpy * u_upper[0] * u_lower[p + 1] -
              enthalpy_init * u_upper_init[0] * u_lower_init[p + 1];
          accum.the_array[3 * kGroupDeltaT + p] +=
              volume_weight * delta_momentum[p];
        }

        if (cooling_tau > 0.0) {
          const Real rate =
              CoolingRate(rho, eint, cooling_tau, cooling_eps_target);
          // Split by the fluid-frame rate, even where u_t changes sign.
          const Real power = -volume_weight * rate * u_lower[0];
          accum.the_array[3 * kGroupCooling] += power;
          if (rate > 0.0)
            accum.the_array[3 * kGroupCooling + 1] += power;
          else
            accum.the_array[3 * kGroupCooling + 2] -= power;
        }

#if HARMONIC_SLICED_KS_ENABLED
        // Convert the source term and the momentum change above to Cartesian
        // harmonic coordinates X^I, with Lambda^i_I = dx_KS^i/dX^I:
        //
        //   T^T_I = Lambda^i_I T^T_i,
        //
        //   (1/2) T^{AB} d_I g_{AB}
        //     = Lambda^i_I (1/2) T^{mu nu} d_i g_{mu nu}
        //        + T^j_i d_j Lambda^i_I.
        //
        // In the code: i = p, j = q, I = i_H,
        //   Lambda^i_I     = jacobian[p][i_H].v,
        //   d_j Lambda^i_I = jacobian[p][i_H].d[q].
        cartesian_harmonic::Dual jacobian[3][3];
        cartesian_harmonic::SpatialJacobianAtKS(x, y, z, r_BL, spin, kMass,
                                                jacobian);
        for (int i_H = 0; i_H < 3; ++i_H) {
          Real volume_src_term_H = 0.0, delta_momentum_H = 0.0;

          for (int p = 0; p < 3; ++p) {
            const auto &lambda = jacobian[p][i_H];

            delta_momentum_H += lambda.v * delta_momentum[p];
            volume_src_term_H += lambda.v * volume_src_term[p];

            for (int q = 0; q < 3; ++q) {
              // T^q_p
              const Real Tmunu_mixed =
                  enthalpy * u_upper[q + 1] * u_lower[p + 1] +
                  (p == q ? pressure : 0.0);
              // T^q_p d_q Lambda^p_I
              volume_src_term_H += Tmunu_mixed * lambda.d[q];
            }
          }
          accum.the_array[3 * kGroupGrHarmonic + i_H] +=
              volume_weight * volume_src_term_H;
          accum.the_array[3 * kGroupDeltaTHarmonic + i_H] +=
              volume_weight * delta_momentum_H;
        }
#endif
      },
      sum);
}

// One group of volume N (tags gr-N, newtonian-N, delta_T-N, and with
// HARMONIC_SLICED_KS gr_harmonic-N, delta_T_harmonic-N; with cooling also
// cooling-N). The volumes are nested: volume_rmin
// (default horizon) < r_BL < volume_radii[N] (default flux_radii, capped by
// volume_integral_rmax).
void VolumeHistory(HistoryData *pdata, Mesh *pm, const int volume_tag) {
  const int volume = volume_tag / NumVolumeGroups();
  const int group = volume_tag % NumVolumeGroups();
  const Real rmin = bhl.volume_rmin, rmax = bhl.volume_radii[volume];

  // One integral yields every group of a volume. Reuse it while the volume and
  // cycle match; HistoryOutput loads a volume's tags consecutively, so each
  // volume is integrated once per output.
  static VolumeSum sum;
  static int cached_volume = -1, cached_cycle = -1;
  if (volume != cached_volume || pm->ncycle != cached_cycle) {
    IntegrateVolumeHistory(pm, rmin, rmax, sum);
    cached_volume = volume;
    cached_cycle = pm->ncycle;
  }

  pdata->symmetry_factor = bhl.symmetry_factor;
  pdata->header_params = {{"rin", rmin}, {"rout", rmax}};
  pdata->nhist = 3;
  for (int d = 0; d < 3; ++d) {
    pdata->label[d] = kVolumeGroups[group].labels[d];
    const bool vanishes = group != kGroupCooling &&
        (bhl.fold[d] != 0 || (pm->pmb_pack->pcoord->axisymmetric && d > 0));
    pdata->hdata[d] =
        vanishes ? 0.0 : bhl.symmetry_factor * sum.the_array[3 * group + d];
  }
}

//----------------------------------------------------------------------------------------
// History (user_hist=true, 3D or axisymmetric): one file
// <basename>.user.<tag>.hst per tag, with column labels that fit history.cpp's
// 10-character header field. The tags are all flux surfaces (SurfaceHistory),
// then each volume's groups (VolumeHistory). Radii in the input and in the
// headers are r_BL.
//
// Lower spatial indices i (Pdot_i, Gr_i, dT^t_i) are mesh-chart
// components at fixed mesh time, so these columns depend on the chart while
// mdot, edot and ldot do not. With HARMONIC_SLICED_KS, d_i at fixed T = d_i at
// fixed t_KS + (d_i t_KS) d_t, e.g.
// Pdot_i = Pdot_i[KS run] + int (d_i t_KS) T^r_t dW.
void BhlHistory(HistoryData *pdata, Mesh *pm) {
  static_assert(NHISTORY_VARIABLES >= kSurfaceColumns,
                "Too many BHL flux history columns");
  for (int n = 0; n < NHISTORY_VARIABLES; ++n)
    pdata->hdata[n] = 0.0;
  auto &arcs = pm->pgen->meridional_grids;
  auto &spheres = pm->pgen->spherical_grids;
  const int nflux = static_cast<int>(arcs.empty() ? spheres.size() : arcs.size());
  if (pdata->user_index >= nflux) {
    VolumeHistory(pdata, pm, pdata->user_index - nflux);
  } else if (!arcs.empty()) {
    SurfaceHistory(pdata, pm, *arcs[pdata->user_index]);
  } else {
    SurfaceHistory(pdata, pm, *spheres[pdata->user_index]);
  }
}
} // namespace
