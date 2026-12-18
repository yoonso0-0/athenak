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
//! Wind and the meaning of v_inf
//! -----------------------------
//! <problem> parameters rho_inf, v_inf, and cs_inf (relativistic sound speed)
//! set the wind. v_inf is the wind speed relative to the hole at infinity.
//! wind_inclination (degrees, default 0) tilts the wind from the equatorial
//! plane toward the spin axis: the wind blows toward -x and, for a positive
//! angle, toward -z. The initial data prescribe the coordinate components of
//! the 4-velocity,
//!   u^i = dx^i/dtau = -U (cos(incl), 0, sin(incl)),
//!   U = v_inf/sqrt(1 - v_inf^2),
//! uniform for r_BL >= wind_rmin (u^i = 0 inside), with u^t from
//! u^mu u_mu = -1, rho = rho_inf, eint from cs_inf, and passive scalars zero
//! (see InitialVelocity()). u^i is uniform in the mesh coordinates for KS and
//! Cartesian harmonic. With harmonic-sliced KS it is uniform in Cartesian
//! harmonic coordinates and pulled back to the KS spatial coordinates of the
//! mesh (see WindVelocity()). Far from the hole the metric is flat, so
//! u^t -> 1/sqrt(1 - v_inf^2) and |dx^i/dt| = |u^i|/u^t -> v_inf. At finite r
//! the coordinate speed and the speed seen by local observers differ from v_inf
//! at O(M/r); v_inf is exact only as r -> infinity.
//!
//! Why u^i and not AthenaK's primitive uu^i = u^i + alpha^2 u^t g^{ti}, the
//! velocity seen by the normal observers of the t = const slices:
//! - u^i does not depend on the time slicing. Changing t at fixed x^i leaves
//!   dx^i/dtau unchanged, so the spatial chart alone fixes the wind.
//! - uu^i does depend on the slicing. In KS, g^{ti} = O(M/r) and on the x axis
//!   (a = 0) uu^x - u^x = (2M/r) u^t/(1 + 2M/r), an offset independent of
//!   v_inf. At x = 32 that is about 0.06, against U = 0.204 for
//!   v_inf = 0.2. In both harmonic charts g^{ti} = O(M^2/r^2), so there the
//!   two choices nearly coincide.
//! - The Cartesian harmonic chart has different spatial coordinates
//!   (spheroidal radius r_BL - M instead of r_BL), so its uniform u^i is the
//!   same physical wind as the KS one only up to O(M/r) at finite r, and
//!   exactly at infinity. Harmonic-sliced KS uses the harmonic wind, so it
//!   starts from the same physical state as the Cartesian harmonic chart on
//!   the common T slice.
//!
//! Boundaries: the ghost cells of each user face that the wind flows into
//! (outer_x1, plus outer_x3 for a positive inclination or inner_x3 for a
//! negative one) hold this initial state evaluated at the ghost cell centers,
//! with the same wind_rmin and fallback rules, so the inflow continues the
//! initial data in every chart. Other faces use primitive diode outflow: copy
//! the adjacent active state and clip inflowing normal velocity.
//!
//! History (user_hist=true, 3D), one file <basename>.user.<tag>.hst per tag.
//! Column labels must fit history.cpp's 10-character header field.
//!   flux0, flux1, ...: horizon, then flux_radii (default "12, 24").
//!     mdot = -int rho*u^r dA, edot = int T^r_t dA, ldot = int T^r_phi dA,
//!     Pdot_i = int T^r_i dA.
//!     PdotH_i (HARMONIC_SLICED_KS=ON): Pdot_i in Cartesian harmonic
//!     components, T^r_j dx^j/dX^i, on the same sphere and T slice.
//!     mdotH, edotH, ldotH (HARMONIC_SLICED_KS=ON): evaluated independently
//!     in harmonic coordinates and expected to agree with mdot, edot, ldot.
//!   gr-N, newtonian-N, delta_T-N for shell index N, starting at 0:
//!     volume_rmin (default horizon) < r_BL < volume_radii[N]
//!     (default flux_radii, capped by volume_integral_rmax), active cells only.
//!     Gr_i = int sqrt(-g) (T^{mu nu}/2) d_i g_{mu nu} d^3x (GR force on gas),
//!     Nw_i = int rho*x_i/|x|^3 d^3x (Newtonian force on hole),
//!     dT^t_i = int sqrt(-g) (T^t_i - T^t_i[initial data]) d^3x, the initial
//!     state re-evaluated cell by cell on the current mesh.
//!   gr_harmonic-N (HARMONIC_SLICED_KS=ON) uses the same shell and fluid state
//!     as gr-N, with T^{mu nu} and d_i g_{mu nu} evaluated in the Cartesian
//!     harmonic chart on the common T slice.
//!   delta_T_harmonic-N (HARMONIC_SLICED_KS=ON) integrates the change in
//!     T^T_I from the same initial data in Cartesian harmonic coordinates.
//! Angular sampling: flux_nlev (default 5); interpolation: flux_ninterp
//! (default 2*nghost). All radii are Boyer-Lindquist radii r_BL. Surfaces of
//! constant r_BL are spheroids of radius rs = r_BL - r_shift built like
//! spherical KS ones from the Cartesian coordinates, with r_shift = M in the
//! Cartesian harmonic chart and 0 with Kerr-Schild spatial coordinates (KS and
//! harmonic-sliced KS), where sqrt(-g) of the Cartesian coordinates is also 1.
//!
//! Symmetry: a reflecting face at z = 0 (zero inclination only; any spin) or
//! y = 0 (a = 0 only) is a mirror plane. Spheres sample mirror images, volume
//! sums are scaled, and components odd under the reflection are zero, so all
//! values are full-domain.
//! The headers record symmetry_factor (2 or 4).

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "athena.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"

namespace {

struct VolumeHistoryGroup {
  const char *tag_prefix;
  const char *labels[3];
};

// Group g owns columns 3g..3g+2 of VolumeSum; kVolumeGroups lists the groups in
// this order.
enum VolumeGroupIndex {
  kGroupGr,
  kGroupNewtonian,
  kGroupDeltaT,
#if HARMONIC_SLICED_KS_ENABLED
  kGroupHarmonic,
  kGroupDeltaTHarmonic,
#endif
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
  Real volume_rmin;
  std::vector<Real> volume_radii;
  // +1 (-1) if the mesh covers x_d >= 0 (<= 0) with a reflecting face at
  // x_d = 0
  int fold[3];
  int symmetry_factor;
};
BhlParameters bhl;

// Copy of the conserved variables on BhlBoundary's source planes, so that
// recovering the source-plane primitives does not modify u0 (see BhlBoundary).
// Released by a Kokkos finalize hook so that the View does not outlive Kokkos.
DvceArray5D<Real> bhl_cons_scratch;

// Boyer-Lindquist radius minus the Cartesian spheroidal radius. The shift is
// M in the Cartesian harmonic chart and zero with Kerr-Schild spatial
// coordinates.
#if CARTESIAN_HARMONIC_ENABLED
constexpr Real kRShift = 1.0;
#else
constexpr Real kRShift = 0.0;
#endif

void BhlBoundary(Mesh *pm);
void BhlHistory(HistoryData *pdata, Mesh *pm);

[[noreturn]] void Fatal(const std::string &message) {
  std::cerr << "### FATAL ERROR in " << __FILE__ << std::endl
            << message << std::endl;
  std::exit(EXIT_FAILURE);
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

// Recover u^mu and u_mu from AthenaK's projected spatial primitive uu^i.
KOKKOS_INLINE_FUNCTION
void FourVelocity(const Real glower[][4], const Real gupper[][4],
                  const Real uu[3], Real u[4], Real ucov[4]) {
  Real q = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j)
      q += glower[i + 1][j + 1] * uu[i] * uu[j];
  }
  const Real alpha = sqrt(-1.0 / gupper[0][0]);
  const Real lorentz = sqrt(1.0 + q);
  u[0] = lorentz / alpha;
  for (int i = 1; i < 4; ++i)
    u[i] = uu[i - 1] - alpha * lorentz * gupper[0][i];
  for (int i = 0; i < 4; ++i) {
    ucov[i] = 0.0;
    for (int j = 0; j < 4; ++j)
      ucov[i] += glower[i][j] * u[j];
  }
}

// Coordinate u^i of the wind at mesh point (x, y, z), with r_bl its
// Boyer-Lindquist radius. In KS and in the Cartesian harmonic chart the wind
// is uniform in the mesh coordinates, u^i = (ux_inf, 0, uz_inf).
// With HARMONIC_SLICED_KS the wind is uniform in the Cartesian harmonic chart
// instead, u^I = (ux_inf, 0, uz_inf), and is pulled back to the Kerr-Schild
// spatial coordinates of the mesh. The charts share the time T and are related
// by x^p = X^p + M n^p (see cartesian_harmonic.hpp), so
//   u^p = Lambda^p_I u^I,   Lambda^p_I = dx^p/dX^I = delta^p_I + M d_I n^p,
// at the harmonic position X^p = x^p - M n^p of the cell, while u^T is
// unchanged and follows from normalization in either chart.
KOKKOS_INLINE_FUNCTION
void WindVelocity(const Real x, const Real y, const Real z, const Real r_bl,
                  const Real a, const Real ux_inf, const Real uz_inf,
                  Real u[3]) {
  u[0] = ux_inf;
  u[1] = 0.0;
  u[2] = uz_inf;
#if HARMONIC_SLICED_KS_ENABLED
  using cartesian_harmonic::Dual;
  using cartesian_harmonic::MakeDual;
  constexpr Real mass = 1.0;
  // n^p from the KS position, then the harmonic position, seeded so that
  // d[I] carries d/dX^I.
  const Real r2_a2 = SQR(r_bl) + SQR(a);
  const Dual x_harm = MakeDual(x - mass * (r_bl * x + a * y) / r2_a2, 1.0,
                               0.0, 0.0);
  const Dual y_harm = MakeDual(y - mass * (r_bl * y - a * x) / r2_a2, 0.0,
                               1.0, 0.0);
  const Dual z_harm = MakeDual((r_bl - mass) * z / r_bl, 0.0, 0.0, 1.0);
  // n^p in harmonic variables (cartesian_harmonic.hpp), with its gradient.
  const Dual rsph = cartesian_harmonic::Radius(x_harm, y_harm, z_harm, a);
  const Dual rsph2_a2 = rsph * rsph + SQR(a);
  const Dual nhat[3] = {(rsph * x_harm + a * y_harm) / rsph2_a2,
                        (rsph * y_harm - a * x_harm) / rsph2_a2,
                        z_harm / rsph};
  const Real u_harm[3] = {ux_inf, 0.0, uz_inf};
  for (int p = 0; p < 3; ++p) {
    for (int i = 0; i < 3; ++i)
      u[p] += mass * nhat[p].d[i] * u_harm[i];
  }
#else
  (void)x;
  (void)y;
  (void)z;
  (void)r_bl;
  (void)a;
#endif
}

// Initial-data velocity of an active or upstream-ghost cell at (x, y, z), as
// defined in the file header: the wind's coordinate 4-velocity u^i (see
// WindVelocity()) for r_BL >= wind_rmin and u^i = 0 inside, u^t from
// normalization, converted to the primitive uu^i = u^i + alpha^2 u^t g^{ti}.
// Returns false with uu^i = 0 where g_tt >= 0 (ergoregion: no unique
// future-directed u^t) or alpha*u^t > gamma_max; the density there is dfloor
// instead of rho_inf.
KOKKOS_INLINE_FUNCTION
bool InitialVelocity(const Real glower[][4], const Real gupper[][4],
                     const Real x, const Real y, const Real z, const Real r_bl,
                     const Real spin, const Real wind_rmin, const Real ux_inf,
                     const Real uz_inf, const Real gamma_max, Real uu[3]) {
  Real u[3] = {0.0, 0.0, 0.0};
  if (r_bl >= wind_rmin)
    WindVelocity(x, y, z, r_bl, spin, ux_inf, uz_inf, u);
  // g_tt (u^t)^2 + 2 g_ti u^i u^t + g_ij u^i u^j + 1 = 0
  const Real a = glower[0][0],
             b = 2.0 * (glower[0][1] * u[0] + glower[0][2] * u[1] +
                        glower[0][3] * u[2]),
             c = glower[1][1] * SQR(u[0]) + glower[2][2] * SQR(u[1]) +
                 glower[3][3] * SQR(u[2]) +
                 2.0 * (glower[1][2] * u[0] * u[1] +
                        glower[1][3] * u[0] * u[2] +
                        glower[2][3] * u[1] * u[2]) +
                 1.0;
  const Real alpha2 = -1.0 / gupper[0][0];
  const Real ut =
      (a < 0.0) ? (b + sqrt(SQR(b) - 4.0 * a * c)) / (-2.0 * a) : 0.0;
  uu[0] = uu[1] = uu[2] = 0.0;
  if (!(a < 0.0 && sqrt(alpha2) * ut <= gamma_max))
    return false;
  for (int d = 0; d < 3; ++d)
    uu[d] = u[d] + alpha2 * ut * gupper[0][d + 1];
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
  const Real horizon = 1.0 + std::sqrt(1.0 - SQR(coord.bh_spin));
  if (!std::isfinite(coord.rexcise) || coord.rexcise <= 0.0 ||
      coord.rexcise > horizon || !std::isfinite(coord.dexcise) ||
      !std::isfinite(coord.pexcise) || coord.dexcise <= 0.0 ||
      coord.pexcise <= 0.0) {
    Fatal("Require 0 < r_excise <= r_horizon and positive excision "
          "density/pressure.");
  }

  // Derive the internal energy and projected velocity of the asymptotic wind.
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
  // Coordinate u^i of the wind, not the primitive uu^i (see the file header).
  const Real inclination =
      pin->GetOrAddReal("problem", "wind_inclination", 0.0);
  const Real incl_rad = inclination * M_PI / 180.0;
  const Real uwind = v_inf / std::sqrt(1.0 - SQR(v_inf));
  bhl.ux_inf = -uwind * std::cos(incl_rad);
  bhl.uz_inf = -uwind * std::sin(incl_rad);
  // An inclined wind breaks the z = 0 mirror symmetry.
  if (bhl.uz_inf != 0.0 &&
      (pmy_mesh_->mesh_bcs[4] == BoundaryFlag::reflect ||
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
  user_hist_tags.clear();
  bhl.volume_radii.clear();
  if (user_hist) {
    if (!pmy_mesh_->three_d)
      Fatal("Spherical BHL history diagnostics require 3D.");
    const int old_nlev = pin->GetOrAddInteger("problem", "sphere_nlev", 5);
    const int nlev = pin->GetOrAddInteger("problem", "flux_nlev", old_nlev);
    const int ninterp = pin->GetOrAddInteger("problem", "flux_ninterp", -1);
    if (nlev < 1 ||
        (ninterp != -1 &&
         (ninterp < 1 || ninterp > 2 * pmy_mesh_->mb_indcs.ng + 1))) {
      Fatal("Require flux_nlev >= 1 and flux_ninterp=-1 or 1..2*nghost+1.");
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
    for (std::size_t n = 0; n < flux_radii.size(); ++n) {
      const Real radius = flux_radii[n], rs = radius - kRShift;
      if (std::hypot(rs, coord.bh_spin) >= extent_xy || rs >= extent_z ||
          radius < horizon) {
        Fatal("Flux spheres must lie at or outside the horizon and inside "
              "the full mesh.");
      }
      if (std::find(flux_radii.begin(), flux_radii.begin() + n, radius) !=
          flux_radii.begin() + n) {
        Fatal("flux_radii must not duplicate a surface, including the horizon "
              "(flux0).");
      }
      spherical_grids.push_back(
          std::make_unique<SphericalGrid>(pmbp, nlev, rs, ninterp));
      if (bhl.symmetry_factor > 1)
        spherical_grids.back()->FoldInterpolationCoordinates(bhl.fold);
      user_hist_tags.push_back("flux" + std::to_string(n));
    }

    // Volume masks share an inner radius and may have a common outer cutoff.
    bhl.volume_rmin = pin->GetOrAddReal("problem", "volume_rmin", horizon);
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
      for (const auto &group : kVolumeGroups) {
        user_hist_tags.push_back(group.tag_prefix + std::to_string(n));
      }
    }
  }

  if (global_variable::my_rank == 0) {
    std::cout << "GR BHL wind: rho_inf=" << bhl.rho_inf << " v_inf=" << v_inf
              << " cs_inf=" << cs_inf << " eint_inf=" << bhl.eint_inf
              << " inclination=" << inclination << " deg" << std::endl;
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
  // Uniform wind outside wind_rmin; see InitialVelocity for the fallback.
  const Real dfloor = eos.dfloor;
  const Real gamma_max = eos.gamma_max;
  const Real wind_rmin = bhl.wind_rmin;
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
          if (!InitialVelocity(glower, gupper, x, y, z,
                               BoyerLindquistRadius(x, y, z, false, spin),
                               spin, wind_rmin, ux_inf, uz_inf, gamma_max,
                               uu)) {
            w0(m, IDN, k, j, i) = dfloor;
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
              << " active cells with g_tt >= 0 or Lorentz factor > gamma_max"
              << " get uu^i = 0 and rho = dfloor" << std::endl;
  }
  pmbp->phydro->peos->PrimToCons(w0, pmbp->phydro->u0, is, indcs.ie, js,
                                 indcs.je, ks, indcs.ke);
}

namespace {

//----------------------------------------------------------------------------------------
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
  const Real dfloor = phydro->peos->eos_data.dfloor;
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
            const bool wind = InitialVelocity(
                glower, gupper, x, y, z,
                BoyerLindquistRadius(x, y, z, false, coord.bh_spin),
                coord.bh_spin, wind_rmin, ux_inf, uz_inf, gamma_max, uu);
            w0(m, IDN, k, j, i) = wind ? rho_inf : dfloor;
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
// Contract the symmetric stress with one spatial metric derivative. Each
// off-diagonal term occurs twice, canceling the overall factor of 1/2.
KOKKOS_INLINE_FUNCTION
Real MetricForce(const Real u[4], const Real gupper[][4], const Real dg[][4],
                 const Real enthalpy, const Real pressure) {
  Real source = 0.0;
  for (int mu = 0; mu < 4; ++mu) {
    for (int nu = mu; nu < 4; ++nu) {
      const Real stress = enthalpy * u[mu] * u[nu] + pressure * gupper[mu][nu];
      source += (mu == nu ? 0.5 : 1.0) * dg[mu][nu] * stress;
    }
  }
  return source;
}

#if HARMONIC_SLICED_KS_ENABLED
// Map an event and its four-velocity from harmonic-sliced KS to Cartesian
// harmonic coordinates. Both charts have T = t_KS - 2M ln[(r-r_-)/(2M)]
// outside the horizon. The spatial map is X^i = x^i - M n^i, with
// n^x + i n^y = (x + i y)/(r + i a) and n^z = z/r. Apply its Jacobian by
// differentiating n^i along u^j. The charts share theta and phi, and the
// spheroidal radius of X^i is r - M.
KOKKOS_INLINE_FUNCTION
void ToHarmonic(const Real x, const Real y, const Real z, const Real r_bl,
                const Real a, const Real u[4], Real pos_harm[3],
                Real u_harm[4]) {
  constexpr Real mass = 1.0;
  const Real r = r_bl; // CKS spheroidal radius, equal to r_BL in this chart
  const Real r2_a2 = SQR(r) + SQR(a);
  const Real nhat[3] = {(r * x + a * y) / r2_a2, (r * y - a * x) / r2_a2,
                        z / r};
  const Real sigma = SQR(r) + SQR(a * nhat[2]);
  const Real ur =
      (r * (x * u[1] + y * u[2]) + (r + SQR(a) / r) * z * u[3]) / sigma;
  const Real dn_dtau[3] = {
      (r * u[1] + a * u[2] + (x - 2.0 * r * nhat[0]) * ur) / r2_a2,
      (r * u[2] - a * u[1] + (y - 2.0 * r * nhat[1]) * ur) / r2_a2,
      (u[3] - nhat[2] * ur) / r};
  u_harm[0] = u[0];
  for (int d = 0; d < 3; ++d)
    u_harm[d + 1] = u[d + 1] - mass * dn_dtau[d];
  pos_harm[0] = x - mass * nhat[0];
  pos_harm[1] = y - mass * nhat[1];
  pos_harm[2] = (r - mass) * nhat[2];
}

// Evaluate both states at the same event in the stationary harmonic metric.
KOKKOS_INLINE_FUNCTION
void HarmonicVolumeTerms(const Real x, const Real y, const Real z,
                         const Real r_bl, const Real a, const Real u[4],
                         const Real enthalpy, const Real pressure,
                         const Real u_bg[4], const Real enthalpy_bg,
                         Real force[3], Real delta_p[3]) {
  Real pos_harm[3], u_harm[4], u_harm_bg[4];
  ToHarmonic(x, y, z, r_bl, a, u, pos_harm, u_harm);
  ToHarmonic(x, y, z, r_bl, a, u_bg, pos_harm, u_harm_bg);
  Real glower[4][4], gupper[4][4], dg[3][4][4];
  cartesian_harmonic::ComputeMetricAndInverse(
      pos_harm[0], pos_harm[1], pos_harm[2], false, a, glower, gupper);
  cartesian_harmonic::ComputeMetricDerivatives(
      pos_harm[0], pos_harm[1], pos_harm[2], false, a, dg[0], dg[1], dg[2]);
  for (int d = 0; d < 3; ++d) {
    force[d] = MetricForce(u_harm, gupper, dg[d], enthalpy, pressure);
    // T^T_I = rho h u^T u_I since the pressure term is diagonal.
    Real u_i = 0.0, u_i_bg = 0.0;
    for (int mu = 0; mu < 4; ++mu) {
      u_i += glower[d + 1][mu] * u_harm[mu];
      u_i_bg += glower[d + 1][mu] * u_harm_bg[mu];
    }
    delta_p[d] = enthalpy * u_harm[0] * u_i -
                 enthalpy_bg * u_harm_bg[0] * u_i_bg;
  }
}
#endif

//----------------------------------------------------------------------------------------
// Integrate mass, energy, angular momentum, and Cartesian momentum fluxes on
// one sphere in the mesh chart and, for HARMONIC_SLICED_KS, in harmonic
// coordinates.
constexpr const char *kSurfaceLabels[] = {
    "mdot",    "edot",    "ldot",    "Pdot_x", "Pdot_y", "Pdot_z",
#if HARMONIC_SLICED_KS_ENABLED
    "PdotH_X", "PdotH_Y", "PdotH_Z", "mdotH",  "edotH",  "ldotH",
#endif
};
constexpr int kSurfaceColumns =
    sizeof(kSurfaceLabels) / sizeof(kSurfaceLabels[0]);

void SurfaceHistory(HistoryData *pdata, Mesh *pm) {
  auto *phydro = pm->pmb_pack->phydro;
  auto &grid = *pm->pgen->spherical_grids[pdata->user_index];
  const Real spin = pm->pmb_pack->pcoord->coord_data.bh_spin;
  const Real gamma = phydro->peos->eos_data.gamma;
  pdata->nhist = kSurfaceColumns;
  for (int n = 0; n < pdata->nhist; ++n)
    pdata->label[n] = kSurfaceLabels[n];
  pdata->symmetry_factor = bhl.symmetry_factor;
  pdata->header_params = {{"radius", grid.radius + kRShift},
                          {"nangles", static_cast<Real>(grid.nangles)},
                          {"flux_ninterp", static_cast<Real>(grid.ninterp)}};

  grid.InterpolateToSphere(phydro->nhydro, phydro->w0);
  const Real r = grid.radius; // spheroidal radius rs
  for (int n = 0; n < grid.nangles; ++n) {
    const Real rho = grid.interp_vals.h_view(n, IDN);
    const Real eint = grid.interp_vals.h_view(n, IEN);
    // A folded point was sampled at its mirror image: use the original
    // position and flip the velocity normal to each mirror plane crossed.
    const Real theta = grid.polar_pos.h_view(n, 0);
    const Real phi = grid.polar_pos.h_view(n, 1);
    const Real cos_theta = cos(theta);
    const Real pos[3] = {(r * cos(phi) - spin * sin(phi)) * sin(theta),
                         (r * sin(phi) + spin * cos(phi)) * sin(theta),
                         r * cos_theta};
    const Real x = pos[0], y = pos[1], z = pos[2];
    Real uu[3] = {grid.interp_vals.h_view(n, IVX),
                  grid.interp_vals.h_view(n, IVY),
                  grid.interp_vals.h_view(n, IVZ)};
    for (int d = 1; d < 3; ++d) {
      if (bhl.fold[d] * pos[d] < 0.0)
        uu[d] = -uu[d];
    }
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x, y, z, false, spin, glower, gupper);
    Real u[4], ucov[4];
    FourVelocity(glower, gupper, uu, u, ucov);

    // Both charts share the flux measure on the same T slice since
    // sqrt(-g_harm) ((r-M)^2 + a^2 cos^2 theta) = r^2 + a^2 cos^2 theta.
    const Real area = SqrtMinusDetMetric(glower, gupper) *
                      (SQR(r) + SQR(spin * cos_theta)) *
                      grid.solid_angles.h_view(n);
    const Real enthalpy = rho + gamma * eint, pressure = (gamma - 1.0) * eint;
    // Project in each chart separately. The constant radial shift gives
    // dr_BL = drs, while the Cartesian components of the gradient differ.
    auto add_flux = [&](Real rs, const Real xyz[3], const Real vel[4],
                        const Real cov[4], Real *rates, Real *momentum) {
      // Use the known polar angle to avoid cancellation near r_BL = M.
      const Real sigma = SQR(rs) + SQR(spin * cos_theta);
      const Real dr[3] = {rs * xyz[0] / sigma, rs * xyz[1] / sigma,
                          (SQR(rs) + SQR(spin)) * cos_theta / sigma};
      const Real ur = dr[0] * vel[1] + dr[1] * vel[2] + dr[2] * vel[3];
      rates[0] -= rho * ur * area;
      rates[1] += enthalpy * ur * cov[0] * area;
      rates[2] += enthalpy * ur * (-xyz[1] * cov[1] + xyz[0] * cov[2]) * area;
      for (int d = 0; d < 3; ++d)
        momentum[d] += (enthalpy * ur * cov[d + 1] + pressure * dr[d]) * area;
    };
    add_flux(r, pos, u, ucov, pdata->hdata, pdata->hdata + 3);
#if HARMONIC_SLICED_KS_ENABLED
    Real pos_harm[3], u_harm[4], glower_harm[4][4], gupper_harm[4][4];
    ToHarmonic(x, y, z, r, spin, u, pos_harm, u_harm);
    cartesian_harmonic::ComputeMetricAndInverse(pos_harm[0], pos_harm[1],
                                                pos_harm[2], false, spin,
                                                glower_harm, gupper_harm);
    Real ucov_harm[4] = {};
    for (int mu = 0; mu < 4; ++mu)
      for (int nu = 0; nu < 4; ++nu)
        ucov_harm[mu] += glower_harm[mu][nu] * u_harm[nu];
    // Keep the original PdotH columns before the three new rates.
    add_flux(r - 1.0, pos_harm, u_harm, ucov_harm, pdata->hdata + 9,
             pdata->hdata + 6);
#endif
  }
}

//----------------------------------------------------------------------------------------
// Integrate GR forces, Newtonian force estimates, momentum relative to the
// initial data, and (HARMONIC_SLICED_KS) the harmonic GR force and momentum change over
// one radial mask, for every group at once.
void IntegrateVolumeHistory(Mesh *pm, const Real rmin, const Real rmax,
                            VolumeSum &sum) {
  const auto indcs = pm->mb_indcs;
  const auto size = pm->pmb_pack->pmb->mb_size;
  const Real spin = pm->pmb_pack->pcoord->coord_data.bh_spin;
  const Real gamma = pm->pmb_pack->phydro->peos->eos_data.gamma;
  const auto w0 = pm->pmb_pack->phydro->w0;
  const Real dfloor = pm->pmb_pack->phydro->peos->eos_data.dfloor;
  const Real gamma_max = pm->pmb_pack->phydro->peos->eos_data.gamma_max;
  const Real rho_inf = bhl.rho_inf, eint_inf = bhl.eint_inf,
             ux_inf = bhl.ux_inf, uz_inf = bhl.uz_inf,
             wind_rmin = bhl.wind_rmin;
  const int nji = indcs.nx2 * indcs.nx1;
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
        const Real r_bl = BoyerLindquistRadius(x, y, z, false, spin);
        if (r_bl <= rmin || r_bl >= rmax)
          return;

        Real glower[4][4], gupper[4][4];
        ComputeMetricAndInverse(x, y, z, false, spin, glower, gupper);
        const Real uu[3] = {w0(m, IVX, k, j, i), w0(m, IVY, k, j, i),
                            w0(m, IVZ, k, j, i)};
        Real u[4], ucov[4];
        FourVelocity(glower, gupper, uu, u, ucov);
        const Real rho = w0(m, IDN, k, j, i), eint = w0(m, IEN, k, j, i);
        const Real enthalpy = rho + gamma * eint,
                   pressure = (gamma - 1.0) * eint;
        Real dg[3][4][4];
        ComputeMetricDerivatives(x, y, z, false, spin, dg[0], dg[1], dg[2]);
        const Real vol =
            size.d_view(m).dx1 * size.d_view(m).dx2 * size.d_view(m).dx3;
        const Real sqrt_mg = SqrtMinusDetMetric(glower, gupper);
        const Real rad2 = SQR(x) + SQR(y) + SQR(z);
        const Real pos[3] = {x, y, z};
        // Initial-data state of this cell (never excised: r_BL > horizon).
        Real uu_bg[3], u_bg[4], ucov_bg[4];
        const Real rho_bg = InitialVelocity(glower, gupper, x, y, z, r_bl, spin,
                                            wind_rmin, ux_inf, uz_inf,
                                            gamma_max, uu_bg)
                                ? rho_inf
                                : dfloor;
        FourVelocity(glower, gupper, uu_bg, u_bg, ucov_bg);
        const Real enthalpy_bg = rho_bg + gamma * eint_inf;
        for (int d = 0; d < 3; ++d) {
          accum.the_array[3 * kGroupGr + d] +=
              vol * sqrt_mg * MetricForce(u, gupper, dg[d], enthalpy, pressure);
          accum.the_array[3 * kGroupNewtonian + d] +=
              vol * rho * pos[d] / (rad2 * sqrt(rad2));
          accum.the_array[3 * kGroupDeltaT + d] +=
              vol * sqrt_mg *
              (enthalpy * u[0] * ucov[d + 1] -
               enthalpy_bg * u_bg[0] * ucov_bg[d + 1]);
        }
#if HARMONIC_SLICED_KS_ENABLED
        Real harmonic_force[3], harmonic_delta_p[3];
        HarmonicVolumeTerms(x, y, z, r_bl, spin, u, enthalpy, pressure, u_bg,
                            enthalpy_bg, harmonic_force, harmonic_delta_p);
        // sqrt(-g_harm) |det(dX/dx)| = sqrt(-g_sliced) = 1 on the common T
        // slice.
        for (int d = 0; d < 3; ++d) {
          accum.the_array[3 * kGroupHarmonic + d] += vol * harmonic_force[d];
          accum.the_array[3 * kGroupDeltaTHarmonic + d] +=
              vol * harmonic_delta_p[d];
        }
#endif
      },
      sum);
}

void VolumeHistory(HistoryData *pdata, Mesh *pm, const int volume_tag) {
  const int shell = volume_tag / kVolumeGroupCount;
  const int group = volume_tag % kVolumeGroupCount;
  const Real rmin = bhl.volume_rmin, rmax = bhl.volume_radii[shell];

  // One integral yields every group of a shell. Reuse it while the shell and
  // cycle match; HistoryOutput loads a shell's tags consecutively, so each
  // shell is integrated once per output.
  static VolumeSum sum;
  static int cached_shell = -1, cached_cycle = -1;
  if (shell != cached_shell || pm->ncycle != cached_cycle) {
    IntegrateVolumeHistory(pm, rmin, rmax, sum);
    cached_shell = shell;
    cached_cycle = pm->ncycle;
  }

  pdata->nhist = 3;
  pdata->symmetry_factor = bhl.symmetry_factor;
  pdata->header_params = {{"rin", rmin}, {"rout", rmax}};
  for (int d = 0; d < 3; ++d) {
    pdata->label[d] = kVolumeGroups[group].labels[d];
    pdata->hdata[d] = (bhl.fold[d] != 0)
                          ? 0.0
                          : bhl.symmetry_factor * sum.the_array[3 * group + d];
  }
}

//----------------------------------------------------------------------------------------
// The tag order is all flux surfaces followed by the diagnostics for each
// shell.
void BhlHistory(HistoryData *pdata, Mesh *pm) {
  static_assert(NHISTORY_VARIABLES >= kSurfaceColumns,
                "Too many BHL flux history columns");
  for (int n = 0; n < NHISTORY_VARIABLES; ++n)
    pdata->hdata[n] = 0.0;
  const int nflux = static_cast<int>(pm->pgen->spherical_grids.size());
  if (pdata->user_index < nflux) {
    SurfaceHistory(pdata, pm);
  } else {
    VolumeHistory(pdata, pm, pdata->user_index - nflux);
  }
}
} // namespace
