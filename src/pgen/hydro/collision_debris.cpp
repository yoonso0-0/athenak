//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file collision_debris.cpp
//! \brief Accretion of stellar-collision debris onto a Kerr black hole: GR
//! hydro in Cartesian Kerr-Schild coordinates. Adapted from
//! fluids/gr_torus.cpp.
//! Units: G = c = M_BH = 1 (lengths in r_g, times in t_g).
//!
//! Initial data: fitting formulas for the ejecta of a stellar collision at
//! x_coll, evaluated t_minus_tcoll after the collision. With r = |x - x_coll|,
//! the peak expansion speed vr_peak = 5.5 v_rel and the edge of the
//! homologous flow r_peak = vr_peak * t_minus_tcoll:
//!   - velocity:   v_coll everywhere, plus v^r = vr_peak * r / r_peak inside
//!                 r_peak
//!   - density:    uniform core inside r_break_rho = 0.09 r_peak, falling as
//!                 r^-8 outside
//!   - energy:     rho * u, with u the fitted specific internal energy of gas
//!                 plus photons (see MakeDebrisFit)
//!   - the fitted temperature is only printed in the startup report
//!   - background: at rest on the <hydro> floors wherever the debris density
//!                 is at or below dfloor (r >= r_dfloor)
//!
//! <problem> options for the initial data:
//!   - collision_type: main_sequence (default) or giant picks the u and T
//!                 fits; giant also needs the stellar radii R1, R2 [R_sun]
//!   - tfloor_kelvin (optional): temperature floor in K; overrides
//!                 <hydro>/tfloor
//! Requires <hydro>/eos = lte_gas_rad (gas plus trapped blackbody photons),
//! because the fitted u includes the photons.
//!
//! Flux diagnostics (<problem>/user_hist = true):
//!   - one history file <basename>.user.flux<n>.hst per surface: flux0 on the
//!     outer horizon, then flux1, flux2, ... at each flux_radii entry
//!     (comma-separated, default "12, 24")
//!   - flux_nlev:    angular sampling, 10*nlev^2+2 points (default 5)
//!   - flux_ninterp: interpolation points per axis (default -1 = 2*nghost)
//!   - each header records radius, nangles, and flux_ninterp
//!
//! Volume diagnostics (<problem>/user_hist = true):
//!   - one history file <basename>.user.volume.hst with mass, energy, and eint
//!     summed over the cells outside the outer horizon (see VolumeIntegrals)
//!   - the header records r_min, the outer horizon radius
//!
//! Global diagnostics (<problem>/user_hist = true):
//!   - one history file <basename>.user.global.hst with L_z and eint over
//!     the same region as the volume file, and their bound (_b) and unbound
//!     (_ub) parts, which skip density-floored cells (see GlobalIntegrals)
//!
//! Equatorial symmetry: with a reflecting boundary at z = 0 the mesh may cover
//! only the upper or the lower half. The flux surfaces then still integrate
//! the full sphere, the volume and global integrals are doubled to the full
//! domain, and the headers record symmetry_factor=2.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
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
#include "eos/lte_gas_rad.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "globals.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "outputs/outputs.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "units/units.hpp"

namespace {
void NoInflowBoundary(Mesh *pm);
void UserHistory(HistoryData *pdata, Mesh *pm);
void AccretionFluxes(HistoryData *pdata, Mesh *pm);
void VolumeIntegrals(HistoryData *pdata, Mesh *pm);
void GlobalIntegrals(HistoryData *pdata, Mesh *pm);

void DebrisShockFlag(Mesh *pm, const Real bdt);

// Shock-flagged entropy scheme (<problem>/dual_energy): relative pressure jump
// p_max/p_min - 1 over a cell and its face neighbours above which a compressing
// cell (div u < 0) is flagged as shocked, and the gradient whose alignment with
// grad(rho) must also hold (<problem>/de_gradient; see ShockCompression).
Real de_delta = 0.1;
enum DeGradient {kNoGradient, kPressureGradient, kTemperatureGradient};
int de_gradient = kTemperatureGradient;
// The flag is set once per step, at its first stage; this is the step's ncycle.
int de_flag_cycle = -1;
// <problem>/de_diagnostic: scalar 1 carries the shock-test bits
// (DebrisShockFlag).
bool de_diagnostic = false;

// Equatorial fold of the flux surfaces: +1 (-1) maps every point onto the
// upper (lower) half-domain by reflection through z = 0; 0 means no fold.
// A nonzero fold also doubles the volume integrals to the full domain.
// The equatorial plane is the only reflection symmetry of a spinning Kerr
// metric.
int equatorial_fold = 0;

// Scratch conserved and primitive variables for NoInflowBoundary, so that it
// writes only the ghost zones of u0 on user faces. Released by a Kokkos finalize
// hook so that the Views do not outlive Kokkos.
DvceArray5D<Real> cons_scratch;
DvceArray5D<Real> prim_scratch;

[[noreturn]] void Fatal(const std::string &message) {
  std::cerr << "### FATAL ERROR in " << __FILE__ << std::endl
            << message << std::endl;
  std::exit(EXIT_FAILURE);
}

// Parse a comma-separated list of reals (same convention as bhl_wind_tunnel).
std::vector<Real> ParseRealList(const std::string &name, std::string list) {
  std::replace(list.begin(), list.end(), ',', ' ');
  std::istringstream stream(list);
  std::vector<Real> values;
  while (true) {
    stream >> std::ws;
    if (stream.eof())
      break;
    Real value;
    if (!(stream >> value)) {
      Fatal("<problem>/" + name +
            " must be a comma-separated list of numbers.");
    }
    values.push_back(value);
  }
  if (values.empty()) {
    Fatal("<problem>/" + name + " must be a comma-separated list of numbers.");
  }
  return values;
}

// Flux surface radii: the outer horizon first (flux0), then the flux_radii
// entries in order.
std::vector<Real> ParseFluxRadii(ParameterInput *pin, const Real r_horizon) {
  std::vector<Real> radii{r_horizon};
  const auto extra = ParseRealList(
      "flux_radii", pin->GetOrAddString("problem", "flux_radii", "12, 24"));
  radii.insert(radii.end(), extra.begin(), extra.end());
  return radii;
}

// Collision parameters in code units (G = c = M_BH = 1), except smbh_mass,
// which stays in solar masses as the physical scale.
struct DebrisParameters {
  Real smbh_mass;     // M_BH [M_sun]
  Real t_minus_tcoll; // time since the collision [t_g] (input in days)
  Real t_days;        // time since the collision [days], as input
  Real x_coll[3];     // collision site, Cartesian KS (x, y, z) [r_g]
  Real v_coll[3];     // center-of-mass velocity [c] (input in km/s)
  Real v_rel;         // relative velocity of the colliding stars [c]
                      // (input in km/s)
  Real vr_peak;       // peak homologous expansion speed, 5.5 v_rel [c]
  Real density_scale; // physical density of code density 1 [g/cm^3]
  Real m_total;       // debris mass parameter [density_scale r_g^3] (input
                      // M_sun); the profile holds 4/3 m_total
  Real b;             // collision parameter b; T and u scale as b/0.1
  Real mu;            // mean molecular weight
  bool giant;         // collision_type: giant (true) or main_sequence
  Real r1_rsun;       // stellar radius R1 [R_sun] (giant only)
  Real r2_rsun;       // stellar radius R2 [R_sun] (giant only)
  Real r_eff_rsun;    // sqrt(R1 R2) [R_sun] (giant only)
  // Inputs as given, for the startup report.
  Real v_coll_kms[3], v_rel_kms, m_total_msun;
  // Code pressure per code density per kelvin, k_B / (mu m_u c^2), so that
  // p_code = rho_code * T[K] * kelvin_to_code (density_scale cancels).
  Real kelvin_to_code;
};

// Code temperature T = p/rho per kelvin: k_B / (mu m_u c^2).
Real KelvinToCode(const Real mu) {
  using units::Units;
  return Units::k_boltzmann_cgs /
         (mu * Units::atomic_mass_unit_cgs * SQR(Units::speed_of_light_cgs));
}

DebrisParameters ReadDebrisParameters(ParameterInput *pin) {
  using units::Units;
  DebrisParameters debris{};
  debris.smbh_mass = pin->GetReal("problem", "smbh_mass");
  const Real t_days = pin->GetReal("problem", "t_minus_tcoll");
  const auto x_coll =
      ParseRealList("x_coll", pin->GetString("problem", "x_coll"));
  const auto v_kms =
      ParseRealList("v_coll", pin->GetString("problem", "v_coll"));
  if (!std::isfinite(debris.smbh_mass) || debris.smbh_mass <= 0.0 ||
      !std::isfinite(t_days) || t_days <= 0.0) {
    Fatal("<problem>/smbh_mass and t_minus_tcoll must be positive and "
          "finite.");
  }
  debris.t_days = t_days;
  if (x_coll.size() != 3) {
    Fatal("<problem>/x_coll must have exactly three components (r_g).");
  }
  for (int d = 0; d < 3; ++d) {
    if (!std::isfinite(x_coll[d]))
      Fatal("<problem>/x_coll must be finite.");
    debris.x_coll[d] = x_coll[d];
  }
  if (v_kms.size() != 3) {
    Fatal("<problem>/v_coll must have exactly three components (km/s).");
  }

  constexpr Real seconds_per_day = 86400.0;
  const Real c_kms = Units::speed_of_light_cgs / Units::km_s_cgs;
  const Real t_g = Units::grav_constant_cgs * debris.smbh_mass *
                   Units::msun_cgs / std::pow(Units::speed_of_light_cgs, 3);
  debris.t_minus_tcoll = t_days * seconds_per_day / t_g;
  Real v2 = 0.0;
  for (int d = 0; d < 3; ++d) {
    debris.v_coll_kms[d] = v_kms[d];
    debris.v_coll[d] = v_kms[d] / c_kms;
    v2 += SQR(debris.v_coll[d]);
  }
  if (!std::isfinite(v2) || v2 >= 1.0) {
    Fatal("<problem>/v_coll must be finite and subluminal.");
  }
  debris.v_rel_kms = pin->GetReal("problem", "v_rel");
  debris.v_rel = debris.v_rel_kms / c_kms;
  debris.vr_peak = 5.5 * debris.v_rel;
  if (!std::isfinite(debris.vr_peak) || debris.vr_peak <= 0.0 ||
      debris.vr_peak >= 1.0) {
    Fatal("<problem>/v_rel must be positive and finite, with "
          "vr_peak = 5.5 v_rel subluminal (km/s).");
  }
  debris.density_scale = pin->GetReal("problem", "density_scale");
  if (!std::isfinite(debris.density_scale) || debris.density_scale <= 0.0) {
    Fatal("<problem>/density_scale must be positive and finite (g/cm^3).");
  }
  const Real m_total_msun = pin->GetReal("problem", "M_total");
  debris.m_total_msun = m_total_msun;
  const Real r_g = t_g * Units::speed_of_light_cgs; // cm
  debris.m_total =
      m_total_msun * Units::msun_cgs / (debris.density_scale * r_g * r_g * r_g);
  if (!std::isfinite(debris.m_total) || debris.m_total <= 0.0) {
    Fatal("<problem>/M_total must be positive and finite (M_sun).");
  }
  debris.b = pin->GetReal("problem", "b");
  if (!std::isfinite(debris.b) || debris.b <= 0.0) {
    Fatal("<problem>/b must be positive and finite.");
  }
  debris.mu = pin->GetOrAddReal("problem", "mu", 0.6);
  if (!std::isfinite(debris.mu) || debris.mu <= 0.0) {
    Fatal("<problem>/mu must be positive and finite.");
  }
  debris.kelvin_to_code = KelvinToCode(debris.mu);
  const std::string type =
      pin->GetOrAddString("problem", "collision_type", "main_sequence");
  if (type != "main_sequence" && type != "giant") {
    Fatal("<problem>/collision_type must be main_sequence or giant.");
  }
  debris.giant = (type == "giant");
  if (debris.giant) {
    debris.r1_rsun = pin->GetReal("problem", "R1");
    debris.r2_rsun = pin->GetReal("problem", "R2");
    if (!std::isfinite(debris.r1_rsun) || debris.r1_rsun <= 0.0 ||
        !std::isfinite(debris.r2_rsun) || debris.r2_rsun <= 0.0) {
      Fatal("<problem>/R1 and R2 must be positive and finite (R_sun).");
    }
    debris.r_eff_rsun = std::sqrt(debris.r1_rsun * debris.r2_rsun);
  }
  return debris;
}

// Fitted specific internal energy u and temperature T of the debris. Each is
// a broken power law in r about its own break radius:
//
//   u(r) = u0 * (r / r_break_u)^chi                    [c^2]
//   T(r) = max(t_min, t0 * (r / r_break_T)^delta)      [K]
//
// chi, t0 and delta take their _in values for r < r_break and their _out
// values outside. u0, t0_in and t0_out already include the factor b/0.1.
struct DebrisFit {
  Real r_break_u;           // break radius of u [r_g]
  Real u0;                  // u at r_break_u [c^2]
  Real chi_in, chi_out;     // power-law index of u inside / outside
  Real r_break_T;           // break radius of T [r_g]
  Real t0_in, t0_out;       // T scale inside / outside [K]
  Real delta_in, delta_out; // power-law index of T inside / outside
  Real t_min;               // lower limit on T [K]
};

// Fit coefficients for each collision_type. Here t = t_minus_tcoll in days,
// v = v_rel / (1e4 km/s), R_eff = sqrt(R1 R2) in R_sun, and
// R_rho = r_break_rho. Every u0 and T0 is further multiplied by b/0.1.
//
//                 main_sequence                giant
//   r_break_u     0.9 R_rho                    1.5 R_rho
//   u0            1e13 erg/g * v^2.3           4.5e13 erg/g * R_eff / t
//   chi in / out  0.1 / 4.0                    -0.1 / 2.5
//
//   r_break_T     1.5 R_rho                    R_rho
//   T0 inside     2e4 K * v * t^-0.3           6.3e4 K * R_eff^0.3 / t
//   T0 outside    6.5e4 K * t^-0.7             same as inside
//   delta in/out  0 / -1.5                     -0.1 / -1.5
//   t_min         1e3 K                        1e4 K
//
// u is converted from erg/g to code units (c^2) by dividing by c^2 in cgs.
DebrisFit MakeDebrisFit(const DebrisParameters &debris,
                        const Real r_break_rho) {
  using units::Units;
  const Real b_factor = debris.b / 0.1;
  const Real erg_g_to_code = 1.0 / SQR(Units::speed_of_light_cgs);
  const Real t = debris.t_days;
  DebrisFit fit{};
  if (debris.giant) {
    const Real t0 = 6.3e4 * b_factor / t * std::pow(debris.r_eff_rsun, 0.3);
    fit.r_break_T = r_break_rho;
    fit.delta_in = -0.1;
    fit.delta_out = -1.5;
    fit.t0_in = t0;
    fit.t0_out = t0;
    fit.t_min = 1.0e4;
    fit.r_break_u = 1.5 * r_break_rho;
    fit.chi_in = -0.1;
    fit.chi_out = 2.5;
    fit.u0 = 4.5e13 * erg_g_to_code * b_factor / t * debris.r_eff_rsun;
  } else {
    const Real v4 = debris.v_rel_kms / 1.0e4;
    fit.r_break_T = 1.5 * r_break_rho;
    fit.delta_in = 0.0;
    fit.delta_out = -1.5;
    fit.t0_in = 2.0e4 * b_factor * std::pow(t, -0.3) * v4;
    fit.t0_out = 6.5e4 * b_factor * std::pow(t, -0.7);
    fit.t_min = 1.0e3;
    fit.r_break_u = 0.9 * r_break_rho;
    fit.chi_in = 0.1;
    fit.chi_out = 4.0;
    fit.u0 = 1.0e13 * erg_g_to_code * b_factor * std::pow(v4, 2.3);
  }
  return fit;
}

// (r / r_break)^p_in for r < r_break, (r / r_break)^p_out otherwise.
// The giant fits have negative inner indices, which diverge at r = 0, so
// r / r_break is held at 1e-3 or more.
KOKKOS_INLINE_FUNCTION
Real BrokenPowerLaw(const Real r, const Real r_break, const Real p_in,
                    const Real p_out) {
  const Real s = fmax(r / r_break, 1.0e-3);
  return pow(s, (s < 1.0) ? p_in : p_out);
}

// Fitted debris temperature [K] at distance r from the collision site.
Real DebrisTemperature(const Real r, const DebrisFit &fit) {
  const Real t0 = (r < fit.r_break_T) ? fit.t0_in : fit.t0_out;
  return std::fmax(fit.t_min, t0 * BrokenPowerLaw(r, fit.r_break_T,
                                                  fit.delta_in, fit.delta_out));
}

// Fitted debris specific internal energy [c^2] at distance r from the
// collision site.
KOKKOS_INLINE_FUNCTION
Real DebrisSpecificEnergy(const Real r, const DebrisFit &fit) {
  return fit.u0 * BrokenPowerLaw(r, fit.r_break_u, fit.chi_in, fit.chi_out);
}

} // namespace

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem()
//! \brief Enroll the boundary and flux diagnostics, print the startup report,
//! and set the debris initial data. Compile with
//! -D PROBLEM=hydro/collision_debris.

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr || pmbp->pmhd != nullptr ||
      pmbp->prad != nullptr) {
    std::cerr
        << "### FATAL ERROR in " << __FILE__ << std::endl
        << "collision_debris requires hydrodynamics without MHD or radiation."
        << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (!pmbp->pcoord->is_general_relativistic) {
    std::cerr << "### FATAL ERROR in " << __FILE__ << std::endl
              << "collision_debris requires general_rel = true in <coord> "
              << "and a fixed spacetime." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  const auto coord = pmbp->pcoord->coord_data;
  // <coord>/minkowski = true (flat metric, spin 0, no excision) is allowed
  // for testing.
  if (!std::isfinite(coord.bh_spin) || std::abs(coord.bh_spin) > 1.0) {
    std::cerr << "### FATAL ERROR in " << __FILE__ << std::endl
              << "collision_debris requires a Kerr metric with |a| <= 1 "
              << "or <coord>/minkowski = true." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  auto *phydro = pmbp->phydro;
  // Optional temperature floor in kelvin, converted with <problem>/mu;
  // overrides <hydro>/tfloor. Set on restarts too, since the EOS floors are
  // re-read from input.
  if (pin->DoesParameterExist("problem", "tfloor_kelvin")) {
    const Real mu = pin->GetOrAddReal("problem", "mu", 0.6);
    const Real t_kelvin = pin->GetReal("problem", "tfloor_kelvin");
    if (!(t_kelvin >= 0.0 && std::isfinite(t_kelvin))) {
      Fatal("<problem>/tfloor_kelvin must be finite and nonnegative.");
    }
    phydro->peos->eos_data.tfloor = t_kelvin * KelvinToCode(mu);
  }
  const auto eos = phydro->peos->eos_data;
  // The fitted u includes the trapped photons, so the EOS must too.
  if (!eos.is_lte_gas_rad || !std::isfinite(eos.gamma) || eos.gamma <= 1.0) {
    Fatal("collision_debris requires <hydro>/eos = lte_gas_rad with "
          "gamma > 1.");
  }

  // Callbacks and flux surfaces are set up on restarts too.
  user_bcs_func = NoInflowBoundary;
  user_hist_func = UserHistory;
  if (user_hist) {
    if (!pmy_mesh_->three_d) {
      Fatal("<problem>/user_hist requires a 3D mesh for spherical flux "
            "integrals.");
    }
    const int nlev = pin->GetOrAddInteger("problem", "flux_nlev", 5);
    if (nlev < 1)
      Fatal("<problem>/flux_nlev must be at least 1.");
    const int ninterp = pin->GetOrAddInteger("problem", "flux_ninterp", -1);
    if ((ninterp < 1 && ninterp != -1) ||
        ninterp > 2 * pmy_mesh_->mb_indcs.ng + 1) {
      Fatal("<problem>/flux_ninterp must be -1 (2*nghost) or lie between "
            "1 and 2*nghost+1.");
    }
    const Real r_horizon = 1.0 + std::sqrt(1.0 - SQR(coord.bh_spin));
    const auto radii = ParseFluxRadii(pin, r_horizon);
    const auto &size = pmy_mesh_->mesh_size;
    const bool reflect_lower =
        size.x3min == 0.0 &&
        pmy_mesh_->mesh_bcs[BoundaryFace::inner_x3] == BoundaryFlag::reflect;
    const bool reflect_upper =
        size.x3max == 0.0 &&
        pmy_mesh_->mesh_bcs[BoundaryFace::outer_x3] == BoundaryFlag::reflect;
    equatorial_fold = reflect_lower ? 1 : (reflect_upper ? -1 : 0);
    for (std::size_t n = 0; n < radii.size(); ++n) {
      const Real radius = radii[n];
      // A constant-r Kerr-Schild surface reaches sqrt(r^2 + a^2) in x and y.
      const Real equatorial_radius = std::hypot(radius, coord.bh_spin);
      if (!std::isfinite(radius) || radius <= 0.0 ||
          equatorial_radius >=
              std::min({-size.x1min, size.x1max, -size.x2min, size.x2max}) ||
          (!reflect_lower && radius >= -size.x3min) ||
          (!reflect_upper && radius >= size.x3max)) {
        Fatal("Each <problem>/flux_radii entry must be finite, positive, and "
              "its Kerr-Schild surface must fit inside the mesh, allowing "
              "reflection through an equatorial boundary at z=0.");
      }
      spherical_grids.push_back(
          std::make_unique<SphericalGrid>(pmbp, nlev, radius, ninterp));
      if (equatorial_fold != 0) {
        const int fold[3] = {0, 0, equatorial_fold};
        spherical_grids.back()->FoldInterpolationCoordinates(fold);
      }
      user_hist_tags.push_back("flux" + std::to_string(n));
    }
    // Volume and global integrals come after the flux files (see UserHistory).
    user_hist_tags.push_back("volume");
    user_hist_tags.push_back("global");
  }
  const bool dual_energy = pin->GetOrAddBoolean("problem", "dual_energy", false);
  de_delta = pin->GetOrAddReal("problem", "de_delta", 0.1);
  const std::string gradient =
      pin->GetOrAddString("problem", "de_gradient", "temperature");
  const Real de_eta = pin->GetOrAddReal("problem", "de_eta", 0.0);
  const bool de_fallback = pin->GetOrAddBoolean("problem", "de_fallback", false);
  const bool de_donor = pin->GetOrAddBoolean("problem", "de_donor", false);
  de_diagnostic = pin->GetOrAddBoolean("problem", "de_diagnostic", false);
  const int de_k = dual_energy ? 0 : -1;
  if (dual_energy) {
    if (gradient == "none") {
      de_gradient = kNoGradient;
    } else if (gradient == "pressure") {
      de_gradient = kPressureGradient;
    } else if (gradient == "temperature") {
      de_gradient = kTemperatureGradient;
    } else {
      Fatal("<problem>/de_gradient must be none, pressure, or temperature.");
    }
    if (!(de_delta >= 0.0 && std::isfinite(de_delta)))
      Fatal("<problem>/de_delta must be finite and nonnegative.");
    if (phydro->nscalars < de_k + 1)
      Fatal("<problem>/dual_energy needs <hydro>/nscalars >= 1.");
    if (de_diagnostic && phydro->nscalars < de_k + 2)
      Fatal("<problem>/de_diagnostic needs <hydro>/nscalars >= 2.");
    if (!std::isfinite(de_eta))
      Fatal("<problem>/de_eta must be finite.");
    if (!pmy_mesh_->three_d)
      Fatal("<problem>/dual_energy requires a 3D mesh.");
    if (pmy_mesh_->mb_indcs.ng < 4)
      Fatal("<problem>/dual_energy requires nghost >= 4.");
    if (user_srcs && user_srcs_func != nullptr &&
        user_srcs_func != DebrisShockFlag)
      Fatal("<problem>/dual_energy uses the user source-term hook.");
    phydro->peos->eos_data.de_scalar = de_k;
    phydro->peos->eos_data.de_eta = de_eta;
    phydro->peos->eos_data.de_fallback = de_fallback;
    phydro->peos->eos_data.de_donor = de_donor;
    user_srcs = true;
    user_srcs_func = DebrisShockFlag;
    const auto &ic = pmy_mesh_->mb_indcs;
    const int nmb = phydro->u0.extent_int(0);
    const int n3 = ic.nx3 + 2*ic.ng, n2 = ic.nx2 + 2*ic.ng, n1 = ic.nx1 + 2*ic.ng;
    Kokkos::realloc(phydro->de_eneq, nmb, n3, n2, n1);
    Kokkos::realloc(phydro->de_candidate, nmb, n3, n2, n1);
    // Until the first flagging: a new run starts on the energy equation, which
    // sets the scalar from the initial state. A restart keeps the scalar it
    // read: the energy equation would recompute it from E, magnifying round-off
    // by E/e.
    Kokkos::deep_copy(phydro->de_eneq, !restart);
  }

  if (restart)
    return;

  const DebrisParameters debris = ReadDebrisParameters(pin);
  // Debris scales [code units]:
  //   vr_peak     = 5.5 v_rel                   peak expansion speed
  //   r_peak      = vr_peak * t_minus_tcoll     edge of the homologous flow
  //   r_break_rho = 0.09 r_peak                 edge of the uniform core
  //   rho_core    = 5 M_total / (8 pi r_break_rho^3)
  //                                             core density; core plus r^-8
  //                                             tail hold 4/3 M_total
  // The u and T fits are set in MakeDebrisFit. Physical density is
  // rho * density_scale.
  const Real r_peak = debris.vr_peak * debris.t_minus_tcoll;
  const Real r_break_rho = 0.09 * r_peak;
  const Real rho_core =
      5.0 * debris.m_total / (8.0 * M_PI * r_break_rho * SQR(r_break_rho));
  const DebrisFit fit = MakeDebrisFit(debris, r_break_rho);

  // r_dfloor: distance from x_coll where the r^-8 tail falls to dfloor,
  //   r_dfloor = r_break_rho * (rho_core / dfloor)^(1/8),
  // or 0 if even the core is at or below dfloor. The run requires
  // r_dfloor >= r_peak, so the whole homologous flow is above the floor.
  const Real r_dfloor =
      (rho_core > eos.dfloor)
          ? r_break_rho * std::pow(rho_core / eos.dfloor, 0.125)
          : 0.0;
  const bool dfloor_inside_peak = r_dfloor < r_peak;
  // r_coll: distance of the collision site from the black hole. If
  // r_coll < r_dfloor, above-floor debris already covers the hole at t = 0.
  const Real r_coll = std::sqrt(SQR(debris.x_coll[0]) + SQR(debris.x_coll[1]) +
                                SQR(debris.x_coll[2]));
  const bool bh_inside_dfloor = r_coll < r_dfloor;

  // Startup report (rank 0):
  //   - inputs and derived debris scales
  //   - at r_dfloor, the debris temperature next to the temperature the
  //     <hydro> floors imply at dfloor
  //   - a fatal error if r_dfloor < r_peak, else a warning if
  //     r_coll < r_dfloor
  if (global_variable::my_rank == 0) {
    const Real theta_p =
        lte::TemperatureFromPressure(eos, eos.dfloor, eos.pfloor);
    const Real t_floor = fmax(theta_p, eos.tfloor) / debris.kelvin_to_code;
    // Temperature [K] the EOS assigns to debris of density rho at distance r,
    // from the fitted u (the initial data), to set beside the fitted T.
    auto lte_temperature = [&](const Real r, const Real rho) {
      return lte::Temperature(rho * DebrisSpecificEnergy(r, fit),
                              rho / (eos.gamma - 1.0), eos.arad) /
             debris.kelvin_to_code;
    };
    std::ostringstream msg;
    msg << std::scientific << std::setprecision(4);
    // One "label  value  unit" row with aligned columns.
    auto row = [&msg](const std::string &label, const Real value,
                      const std::string &unit) {
      msg << "  " << std::left << std::setw(34) << label << std::right
          << std::setw(12) << value;
      if (!unit.empty())
        msg << "  " << unit;
      msg << std::endl;
    };
    auto vec_row = [&msg](const std::string &label, const Real v[3],
                          const std::string &unit) {
      msg << "  " << std::left << std::setw(34) << label << std::right
          << std::setw(12) << v[0] << std::setw(12) << v[1] << std::setw(12)
          << v[2] << "  " << unit << std::endl;
    };
    auto section = [&msg](const std::string &title) {
      msg << std::endl << " " << title << std::endl;
    };
    const std::string rule(76, '-');
    msg << std::endl
        << rule << std::endl
        << " collision_debris: initial debris setup" << std::endl
        << rule << std::endl;
    section("Input parameters <problem>:");
    row("smbh_mass", debris.smbh_mass, "M_sun");
    row("t_minus_tcoll", debris.t_days, "days");
    vec_row("x_coll (x, y, z)", debris.x_coll, "r_g");
    vec_row("v_coll (x, y, z)", debris.v_coll_kms, "km/s");
    row("v_rel", debris.v_rel_kms, "km/s");
    row("M_total", debris.m_total_msun, "M_sun");
    row("density_scale", debris.density_scale, "g/cm^3");
    row("b", debris.b, "");
    row("mu", debris.mu, "");
    msg << "  " << std::left << std::setw(34) << "collision_type" << std::right
        << std::setw(12) << (debris.giant ? "giant" : "main_sequence")
        << std::endl;
    if (debris.giant) {
      row("R1", debris.r1_rsun, "R_sun");
      row("R2", debris.r2_rsun, "R_sun");
    }
    section("Derived debris scales (code units):");
    row("t_minus_tcoll", debris.t_minus_tcoll, "t_g");
    row("vr_peak = 5.5 * v_rel", debris.vr_peak, "c");
    row("r_peak = vr_peak * t_minus_tcoll", r_peak, "r_g");
    row("r_break_rho = 0.09 * r_peak", r_break_rho, "r_g");
    row("rho_core", rho_core, "");
    row("M_total", debris.m_total, "density_scale * r_g^3");
    if (debris.giant) {
      row("R_eff = sqrt(R1 R2)", debris.r_eff_rsun, "R_sun");
    }
    row("r_break_u", fit.r_break_u, "r_g");
    row("u0 (incl. b/0.1)", fit.u0, "c^2");
    row("chi inside r_break_u", fit.chi_in, "");
    row("chi outside r_break_u", fit.chi_out, "");
    row("r_break_T (report only)", fit.r_break_T, "r_g");
    row("T0 inside r_break_T (incl. b/0.1)", fit.t0_in, "K");
    row("T0 outside r_break_T", fit.t0_out, "K");
    row("T_min", fit.t_min, "K");
    row("LTE radiation constant", eos.arad, "code units");
    section("Fitted T beside the EOS temperature T_LTE(u):");
    for (const Real r : {0.5 * r_break_rho, r_break_rho, r_peak}) {
      const Real rho = (r < r_break_rho)
                           ? rho_core
                           : rho_core * std::pow(r_break_rho / r, 8.0);
      const Real t_fit = DebrisTemperature(r, fit);
      const Real t_lte = lte_temperature(r, rho);
      msg << "  r / r_break_rho = " << std::setw(11) << r / r_break_rho
          << ":  T fit " << std::setw(11) << t_fit << " K,  T_LTE(u) "
          << std::setw(11) << t_lte << " K" << std::endl;
    }
    section("<hydro> floors:");
    row("dfloor", eos.dfloor, "");
    row("pfloor", eos.pfloor, "");
    row("tfloor", eos.tfloor, "");
    if (rho_core > eos.dfloor) {
      const Real t_debris = lte_temperature(r_dfloor, eos.dfloor);
      section("Where the debris density falls to dfloor:");
      row("distance from x_coll, r_dfloor", r_dfloor, "r_g");
      row("  in units of r_break_rho", r_dfloor / r_break_rho, "");
      row("  in units of r_peak", r_dfloor / r_peak, "");
      row("|x_coll| / r_dfloor", r_coll / r_dfloor, "");
      row("debris temperature T_LTE(u)", t_debris, "K");
      row("  fitted T (report only)", DebrisTemperature(r_dfloor, fit), "K");
      row("floor temperature T_floor", t_floor, "K");
      row("T_floor / T_debris", t_floor / t_debris, "");
    } else {
      section("rho_core <= dfloor: the debris lies entirely on the density "
              "floor.");
      row("floor temperature T_floor", t_floor, "K");
    }
    msg << std::fixed << std::setprecision(2)
        << "  (T = p_gas mu m_u / (rho k_B), mu = " << debris.mu << ")" << std::endl
        << rule << std::endl
        << std::endl;
    std::cout << msg.str();
    if (dfloor_inside_peak) {
      std::cerr << std::scientific << std::setprecision(4)
                << "### FATAL ERROR in " << __FILE__ << std::endl
                << "The debris density reaches dfloor at r_dfloor = "
                << r_dfloor << " r_g from x_coll, inside r_peak = " << r_peak
                << " r_g." << std::endl
                << "Lower <hydro>/dfloor or <problem>/density_scale so that "
                << "r_dfloor >= r_peak." << std::endl;
    } else if (bh_inside_dfloor) {
      const std::string bar(76, '!');
      std::cout << std::scientific << std::setprecision(4) << bar << std::endl
                << "!!! WARNING: collision site is inside r_dfloor" << std::endl
                << "!!!   |x_coll| = " << r_coll
                << " r_g  <  r_dfloor = " << r_dfloor << " r_g" << std::endl
                << "!!!   The above-floor debris profile already covers the "
                << "black hole at t = 0," << std::endl
                << "!!!   so the initial data includes gas at and inside the "
                << "horizon." << std::endl
                << bar << std::endl
                << std::endl;
    }
  }
  if (dfloor_inside_peak) {
    // Let rank 0 finish printing before any rank exits; otherwise the MPI
    // launcher can kill it first and the report and error are lost.
    std::cout << std::flush;
    std::cerr << std::flush;
#if MPI_PARALLEL_ENABLED
    MPI_Barrier(MPI_COMM_WORLD);
#endif
    std::exit(EXIT_FAILURE);
  }

  const auto indcs = pmy_mesh_->mb_indcs;
  const int is = indcs.is, ie = indcs.ie;
  const int js = indcs.js, je = indcs.je;
  const int ks = indcs.ks, ke = indcs.ke;
  const int nhydro = phydro->nhydro;
  const int nvars = nhydro + phydro->nscalars;
  Real eint_excise = 0.0;
  if (coord.bh_excise) {
    eint_excise =
        lte::InternalEnergyFromPressure(eos, coord.dexcise, coord.pexcise);
  }
  const Real eint_background = lte::InternalEnergyFloor(eos, eos.dfloor);
  const auto &size = pmbp->pmb->mb_size;
  const auto &excised = pmbp->pcoord->excision_floor;
  auto &w0 = phydro->w0;

  par_for(
      "collision_debris_init", DevExeSpace(), 0, pmbp->nmb_thispack - 1, ks, ke,
      js, je, is, ie, KOKKOS_LAMBDA(int m, int k, int j, int i) {
        const Real x = CellCenterX(i - is, indcs.nx1, size.d_view(m).x1min,
                                   size.d_view(m).x1max);
        const Real y = CellCenterX(j - js, indcs.nx2, size.d_view(m).x2min,
                                   size.d_view(m).x2max);
        const Real z = CellCenterX(k - ks, indcs.nx3, size.d_view(m).x3min,
                                   size.d_view(m).x3max);
        // Background at rest: <coord> excision values in the excised region
        // (as in gr_torus), <hydro> floors elsewhere. eint is the internal
        // energy density (primitive IEN).
        Real rho, eint;
        const bool is_excised = coord.bh_excise && excised(m, k, j, i);
        if (is_excised) {
          rho = coord.dexcise;
          eint = eint_excise;
        } else {
          rho = eos.dfloor;
          eint = eint_background;
        }
        Real uu1 = 0.0, uu2 = 0.0, uu3 = 0.0;

        // Debris, with dx = x - x_coll and r = |dx| (coordinate distance):
        //   density   rho_debris = rho_core for r < r_break_rho,
        //             rho_core (r / r_break_rho)^-8 otherwise
        //   energy    eint = rho * u(r), u from DebrisSpecificEnergy
        //   velocity  v^i = v_coll^i + vr_peak dx^i / r_peak for r < r_peak,
        //             v_coll^i otherwise
        // Cells where rho_debris <= dfloor (r >= r_dfloor) keep the
        // background.
        const Real dx[3] = {x - debris.x_coll[0], y - debris.x_coll[1],
                            z - debris.x_coll[2]};
        const Real r = sqrt(SQR(dx[0]) + SQR(dx[1]) + SQR(dx[2]));
        Real rho_debris = rho_core;
        if (r >= r_break_rho) {
          const Real s2 = SQR(r_break_rho / r);
          rho_debris = rho_core * SQR(SQR(s2));
        }
        if (!is_excised && rho_debris > eos.dfloor) {
          rho = rho_debris;
          eint = fmax(lte::InternalEnergyFloor(eos, rho),
                      rho * DebrisSpecificEnergy(r, fit));
          // v^i is the normal-observer 3-velocity; the two terms add
          // linearly since both are << c. The primitive is u^i = W v^i with
          // W = 1 / sqrt(1 - gamma_ij v^i v^j).
          Real v[3];
          for (int d = 0; d < 3; ++d) {
            v[d] = debris.v_coll[d];
            if (r < r_peak)
              v[d] += debris.vr_peak * dx[d] / r_peak;
          }
          Real glower[4][4], gupper[4][4];
          ComputeMetricAndInverse(x, y, z, coord.is_minkowski, coord.bh_spin,
                                  glower, gupper);
          Real v2 = 0.0;
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b)
              v2 += glower[a + 1][b + 1] * v[a] * v[b];
          const Real lorentz = 1.0 / sqrt(1.0 - v2);
          uu1 = lorentz * v[0];
          uu2 = lorentz * v[1];
          uu3 = lorentz * v[2];
        }

        w0(m, IDN, k, j, i) = rho;
        w0(m, IEN, k, j, i) = eint;
        w0(m, IVX, k, j, i) = uu1;
        w0(m, IVY, k, j, i) = uu2;
        w0(m, IVZ, k, j, i) = uu3;
        for (int n = nhydro; n < nvars; ++n) {
          w0(m, n, k, j, i) = 0.0;
        }
        if (dual_energy) {
          w0(m, nhydro + de_k, k, j, i) = lte::EntropyScalar(eos, rho, eint);
        }
      });

  phydro->peos->PrimToCons(w0, phydro->u0, is, ie, js, je, ks, ke);
}

namespace {

//----------------------------------------------------------------------------------------
//! \brief Outflow ("diode") boundary: fill the ghost zones of each MeshBlock on a
//! user face from the primitives of its boundary layer (the last active cells),
//! clipping the normal-frame velocity normal to the face so that nothing flows in.
//! Only those ghost zones of u0 change. The boundary-layer primitives of the
//! current stage are recovered from a copy of u0 into scratch, so neither w0 nor
//! any active cell is modified (Hydro::ConToPrim follows and rebuilds w0 from u0),
//! and MeshBlocks off the face keep the ghost zones their neighbours filled.

void NoInflowBoundary(Mesh *pm) {
  auto *pmbp = pm->pmb_pack;
  auto *phydro = pmbp->phydro;
  const auto indcs = pm->mb_indcs;
  const int ng = indcs.ng;
  const int nc[3] = {indcs.nx1 + 2 * ng,
                     (indcs.nx2 > 1) ? indcs.nx2 + 2 * ng : 1,
                     (indcs.nx3 > 1) ? indcs.nx3 + 2 * ng : 1};
  const int start[3] = {indcs.is, indcs.js, indcs.ks};
  const int end[3] = {indcs.ie, indcs.je, indcs.ke};
  const auto &mb_bcs = pmbp->pmb->mb_bcs;
  const int nmb = pmbp->nmb_thispack;
  auto &u0 = phydro->u0;
  const int nvars = phydro->nhydro + phydro->nscalars;

  // Sweep the faces in x1, x2, x3 order. Each sweep includes the transverse
  // ghosts, so edges and corners are filled too.
  for (int axis = 0; axis < 3; ++axis) {
    if (axis > 0 && nc[axis] == 1)
      continue;
    for (int side = 0; side < 2; ++side) {
      const int face = 2 * axis + side;
      if (pm->mesh_bcs[face] != BoundaryFlag::user)
        continue;
      bool on_face = false;
      for (int m = 0; m < nmb && !on_face; ++m)
        on_face = (mb_bcs.h_view(m, face) == BoundaryFlag::user);
      if (!on_face)
        continue;

      if (cons_scratch.extent(0) != u0.extent(0) ||
          cons_scratch.extent(1) != u0.extent(1) ||
          cons_scratch.extent(2) != u0.extent(2) ||
          cons_scratch.extent(3) != u0.extent(3) ||
          cons_scratch.extent(4) != u0.extent(4)) {
        static bool hook_registered = false;
        if (!hook_registered) {
          Kokkos::push_finalize_hook([]() {
            cons_scratch = DvceArray5D<Real>();
            prim_scratch = DvceArray5D<Real>();
          });
          hook_registered = true;
        }
        cons_scratch = DvceArray5D<Real>(
            Kokkos::view_alloc("cons_scratch", Kokkos::WithoutInitializing),
            u0.extent(0), u0.extent(1), u0.extent(2), u0.extent(3), u0.extent(4));
        prim_scratch = DvceArray5D<Real>(
            Kokkos::view_alloc("prim_scratch", Kokkos::WithoutInitializing),
            u0.extent(0), u0.extent(1), u0.extent(2), u0.extent(3), u0.extent(4));
      }
      auto ucopy = cons_scratch;
      auto wcopy = prim_scratch;

      const int edge = (side == 0) ? start[axis] : end[axis];
      const int direction = (side == 0) ? -1 : 1;
      int lo[3] = {0, 0, 0};
      int hi[3] = {nc[0] - 1, nc[1] - 1, nc[2] - 1};

      // Recover the boundary-layer primitives from a copy of u0: ConsToPrim also
      // resets its input wherever a floor, the velocity ceiling, a c2p failure or
      // excision applies. Hydro::ConToPrim recovers these cells for the stage and
      // counts their events, so the event counters are left as they were.
      lo[axis] = hi[axis] = edge;
      par_for(
          "collision_debris_bl_copy", DevExeSpace(), 0, nmb - 1, lo[2], hi[2],
          lo[1], hi[1], lo[0], hi[0], KOKKOS_LAMBDA(int m, int k, int j, int i) {
            for (int n = 0; n < nvars; ++n)
              ucopy(m, n, k, j, i) = u0(m, n, k, j, i);
          });
      const EventCounters counters = pm->ecounter;
      phydro->peos->ConsToPrim(ucopy, wcopy, false, lo[0], hi[0], lo[1], hi[1],
                               lo[2], hi[2]);
      pm->ecounter = counters;

      // Fill the ghost primitives from the boundary layer.
      const int na = (axis == 0) ? nc[1] : nc[0];
      const int nb = (axis == 2) ? nc[1] : nc[2];
      par_for(
          "collision_debris_boundary", DevExeSpace(), 0, nmb - 1, 0, nvars - 1,
          0, nb - 1, 0, na - 1, KOKKOS_LAMBDA(int m, int n, int b, int a) {
            int src[3];
            src[0] = (axis == 0) ? edge : a;
            src[1] = (axis == 0) ? a : ((axis == 1) ? edge : b);
            src[2] = (axis == 2) ? edge : b;
            Real value = wcopy(m, n, src[2], src[1], src[0]);
            if (n == IVX + axis) {
              value = (side == 0) ? fmin(0.0, value) : fmax(0.0, value);
            }
            for (int g = 1; g <= ng; ++g) {
              int dst[3] = {src[0], src[1], src[2]};
              dst[axis] += direction * g;
              wcopy(m, n, dst[2], dst[1], dst[0]) = value;
            }
          });

      // Convert the ghost primitives in scratch, then commit them to u0 only in
      // MeshBlocks on the face.
      lo[axis] = (side == 0) ? edge - ng : edge + 1;
      hi[axis] = (side == 0) ? edge - 1 : edge + ng;
      phydro->peos->PrimToCons(wcopy, ucopy, lo[0], hi[0], lo[1], hi[1], lo[2],
                               hi[2]);
      par_for(
          "collision_debris_ghost_commit", DevExeSpace(), 0, nmb - 1, lo[2],
          hi[2], lo[1], hi[1], lo[0], hi[0],
          KOKKOS_LAMBDA(int m, int k, int j, int i) {
            if (mb_bcs.d_view(m, face) != BoundaryFlag::user)
              return;
            for (int n = 0; n < nvars; ++n)
              u0(m, n, k, j, i) = ucopy(m, n, k, j, i);
          });
    }
  }
}

//----------------------------------------------------------------------------------------
//! \brief Route each user history file: flux<n> for the spherical grids, then
//! the volume and global integrals.

void UserHistory(HistoryData *pdata, Mesh *pm) {
  const int ngrids = static_cast<int>(pm->pgen->spherical_grids.size());
  if (pdata->user_index < ngrids) {
    AccretionFluxes(pdata, pm);
  } else if (pdata->user_index == ngrids) {
    VolumeIntegrals(pdata, pm);
  } else {
    GlobalIntegrals(pdata, pm);
  }
}

//----------------------------------------------------------------------------------------
//! \brief Integrate hydro fluxes through a constant-r Kerr-Schild surface,
//! with dA = sqrt(-g) dtheta dphi = (r^2 + a^2 cos^2 theta) dOmega.
//! Signs match gr_torus:
//!   mdot = -int rho u^r dA       > 0 for inflow
//!   edot = -int T^r_t dA         energy, including rest mass
//!   ldot = +int T^r_phi dA       < 0 for prograde inflow
//! Folded surfaces still cover every angle of the full sphere, so the
//! integrals need no extra factor of two.

void AccretionFluxes(HistoryData *pdata, Mesh *pm) {
  auto *pmbp = pm->pmb_pack;
  auto *phydro = pmbp->phydro;
  const bool minkowski = pmbp->pcoord->coord_data.is_minkowski;
  const Real spin = pmbp->pcoord->coord_data.bh_spin;
  const auto eos = phydro->peos->eos_data;
  auto &grid = *pm->pgen->spherical_grids[pdata->user_index];
  constexpr int nflux = 3;
  static_assert(nflux <= NHISTORY_VARIABLES, "Too many accretion flux columns");
  pdata->nhist = nflux;
  pdata->label[0] = "mdot";
  pdata->label[1] = "edot";
  pdata->label[2] = "ldot";
  pdata->symmetry_factor = (equatorial_fold == 0) ? 1 : 2;
  pdata->header_params = {{"radius", grid.radius},
                          {"nangles", static_cast<Real>(grid.nangles)},
                          {"flux_ninterp", static_cast<Real>(grid.ninterp)}};
  for (int n = 0; n < NHISTORY_VARIABLES; ++n)
    pdata->hdata[n] = 0.0;
  grid.InterpolateToSphere(phydro->nhydro, phydro->w0);

  for (int n = 0; n < grid.nangles; ++n) {
    const Real r = grid.radius;
    const Real theta = grid.polar_pos.h_view(n, 0);
    const Real x = grid.interp_coord.h_view(n, 0);
    const Real y = grid.interp_coord.h_view(n, 1);
    // A folded point is interpolated at its mirror image. Evaluate the metric
    // and flux at the original point, and flip u^z, which is odd under the
    // reflection.
    const bool mirrored = equatorial_fold * std::cos(theta) < 0.0;
    const Real z_sample = grid.interp_coord.h_view(n, 2);
    const Real z = mirrored ? -z_sample : z_sample;
    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x, y, z, minkowski, spin, glower, gupper);

    Real rho = grid.interp_vals.h_view(n, IDN);
    Real eint = grid.interp_vals.h_view(n, IEN);
    if (eos.is_lte_gas_rad) {
      // Lagrange interpolation can undershoot near steep gradients.
      rho = fmax(rho, 0.0);
      eint = fmax(eint, 0.0);
    }
    const Real uu[3] = {
        grid.interp_vals.h_view(n, IVX), grid.interp_vals.h_view(n, IVY),
        (mirrored ? -1.0 : 1.0) * grid.interp_vals.h_view(n, IVZ)};
    Real q = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j)
        q += glower[i + 1][j + 1] * uu[i] * uu[j];
    }
    const Real alpha = std::sqrt(-1.0 / gupper[0][0]);
    const Real lorentz = std::sqrt(1.0 + q);
    Real u[4] = {lorentz / alpha, 0.0, 0.0, 0.0};
    for (int i = 1; i < 4; ++i)
      u[i] = uu[i - 1] - alpha * lorentz * gupper[0][i];
    Real ucov[4] = {};
    for (int i = 0; i < 4; ++i) {
      for (int j = 0; j < 4; ++j)
        ucov[i] += glower[i][j] * u[j];
    }

    const Real denom = 2.0 * SQR(r) - (SQR(x) + SQR(y) + SQR(z)) + SQR(spin);
    const Real ur =
        (r * x * u[1] + r * y * u[2] + (r + SQR(spin) / r) * z * u[3]) / denom;
    const Real u_phi = -y * ucov[1] + x * ucov[2];
    const Real area =
        (SQR(r) + SQR(spin * std::cos(theta))) * grid.solid_angles.h_view(n);
    const Real enthalpy = eos.is_lte_gas_rad
        ? lte::EnthalpyDensity(eos, rho, eint, lte::Pressure(eos, rho, eint))
        : rho + eos.gamma * eint;
    pdata->hdata[0] -= rho * ur * area;
    pdata->hdata[1] -= enthalpy * ur * ucov[0] * area;
    pdata->hdata[2] += enthalpy * ur * u_phi * area;
  }
}

//----------------------------------------------------------------------------------------
//! \brief Volume integrals written to <basename>.user.volume.hst.
//!
//! Region: every active cell whose center lies outside the outer horizon,
//!   r_KS > r_min = 1 + sqrt(1 - a^2)   (also applied with minkowski = true),
//! i.e. the region bounded by flux0. With the horizon resolved, mass changes
//! only through -mdot(flux0), the outer boundary, and floors. If the horizon
//! fits inside the central cells (dx >~ r_min), no cell is cut and accreted
//! gas stays in the sum.
//!
//! Columns (d^3x = dx dy dz, sqrt(-g) = 1 in Cartesian Kerr-Schild):
//!
//!   column   | quantity                   | integral           | per cell (x vol)
//!   ---------+----------------------------+--------------------+--------------------
//!   mass     | rest mass                  | int rho u^t d^3x   | u0(IDN)
//!   energy   | total energy, incl. rest   | -int T^t_t d^3x    | u0(IDN) - u0(IEN)
//!            | mass (same sign as edot)   |                    |
//!   eint     | internal energy density,  | int e u^t d^3x     | u0(IDN) e / rho
//!            | measured in fluid frame    | = int (e/rho) dM   |
//!
//!   rho = w0(IDN), e = w0(IEN). The conserved variables are u0(IDN) = rho u^t
//!   and u0(IEN) = T^t_t + rho u^t, so energy = -int T^t_t d^3x.
//!
//! Equatorial symmetry: on a half-domain mesh every column is doubled to the
//! full domain and the header records symmetry_factor=2.

void VolumeIntegrals(HistoryData *pdata, Mesh *pm) {
  auto *pmbp = pm->pmb_pack;
  auto *phydro = pmbp->phydro;
  const Real spin = pmbp->pcoord->coord_data.bh_spin;
  const Real r_min = 1.0 + std::sqrt(1.0 - SQR(spin));
  constexpr int nvol = 3;
  static_assert(nvol <= NHISTORY_VARIABLES, "Too many volume integral columns");
  pdata->nhist = nvol;
  pdata->label[0] = "mass";
  pdata->label[1] = "energy";
  pdata->label[2] = "eint";
  pdata->symmetry_factor = (equatorial_fold == 0) ? 1 : 2;
  pdata->header_params = {{"r_min", r_min}};

  auto &u0 = phydro->u0;
  auto &w0 = phydro->w0;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;
  const int nkji = nx3 * nx2 * nx1;
  const int nji = nx2 * nx1;
  const int nmkji = pmbp->nmb_thispack * nkji;

  array_sum::GlobalSum sum;
  Kokkos::parallel_reduce(
      "DebrisVolumeSums", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int idx, array_sum::GlobalSum &mb_sum) {
        // m, k, j, i, with k, j, i relative to the first active cell
        const int m = idx / nkji;
        const int k = (idx - m * nkji) / nji;
        const int j = (idx - m * nkji - k * nji) / nx1;
        const int i = idx - m * nkji - k * nji - j * nx1;
        array_sum::GlobalSum cell; // zero-initialized

        const auto &mb = size.d_view(m);
        const Real x = CellCenterX(i, nx1, mb.x1min, mb.x1max);
        const Real y = CellCenterX(j, nx2, mb.x2min, mb.x2max);
        const Real z = CellCenterX(k, nx3, mb.x3min, mb.x3max);
        // Kerr-Schild r at the cell center
        const Real r2 = SQR(x) + SQR(y) + SQR(z) - SQR(spin);
        const Real r_ks =
            sqrt(0.5 * (r2 + sqrt(SQR(r2) + 4.0 * SQR(spin * z))));
        if (r_ks > r_min) {
          const int kk = k + ks, jj = j + js, ii = i + is;
          const Real vol = mb.dx1 * mb.dx2 * mb.dx3;
          const Real dmass = vol * u0(m, IDN, kk, jj, ii);
          cell.the_array[0] = dmass;
          cell.the_array[1] = dmass - vol * u0(m, IEN, kk, jj, ii);
          cell.the_array[2] =
              dmass * w0(m, IEN, kk, jj, ii) / w0(m, IDN, kk, jj, ii);
        }
        mb_sum += cell;
      },
      Kokkos::Sum<array_sum::GlobalSum>(sum));

  // A half-domain mesh holds half of each integral.
  const Real factor = static_cast<Real>(pdata->symmetry_factor);
  for (int n = 0; n < nvol; ++n)
    pdata->hdata[n] = factor * sum.the_array[n];
}

//----------------------------------------------------------------------------------------
//! \brief Bound/unbound integrals written to <basename>.user.global.hst.
//!
//! Region: same as VolumeIntegrals (cell centers at r_KS > r_min). Columns
//! with a _b (bound) or _ub (unbound) postfix also skip density-floored cells,
//! rho <= dfloor: C2P floors, C2P failures, and the initial background all
//! leave rho = dfloor exactly. The header states this and records dfloor.
//!
//! Criteria, from the cell-centered primitives and metric:
//!   geodesic:  bound if -u_t < 1                                  (M_geo_b)
//!   Bernoulli: bound if -h u_t < 1, h = (rho + e + p) / rho     (all others)
//!   a cell at exactly 1 counts as unbound.
//!
//! Columns (d^3x = dx dy dz, sqrt(-g) = 1 in Cartesian Kerr-Schild):
//!
//!   column   | quantity                         | per cell (x vol)
//!   ---------+----------------------------------+------------------------------
//!   M_geo_b  | rest mass, geodesically bound    | u0(IDN)
//!   M_b      | rest mass, Bernoulli bound       | u0(IDN)
//!   M_ub     | rest mass, Bernoulli unbound     | u0(IDN)
//!   Lz       | int T^t_phi d^3x, all cells      | x u0(IM2) - y u0(IM1)
//!   Lz_b     | Lz, Bernoulli bound              |   (T^t_phi = x T^t_y - y T^t_x)
//!   Lz_ub    | Lz, Bernoulli unbound            |
//!   eint     | int e u^t d^3x, all cells        | u0(IDN) e / rho
//!   eint_b   | eint, Bernoulli bound            |
//!   eint_ub  | eint, Bernoulli unbound          |
//!
//! eint equals the volume file's eint; M_b + M_ub, Lz_b + Lz_ub, and
//! eint_b + eint_ub fall short of mass, Lz, and eint by the floored cells. Lz
//! has the sign of ldot: > 0 for prograde gas. Labels stay within the 10
//! characters the history header prints.
//!
//! Equatorial symmetry: every column is even under z -> -z, so a half-domain
//! mesh doubles each to the full domain and the header records
//! symmetry_factor=2.

void GlobalIntegrals(HistoryData *pdata, Mesh *pm) {
  auto *pmbp = pm->pmb_pack;
  auto *phydro = pmbp->phydro;
  const bool minkowski = pmbp->pcoord->coord_data.is_minkowski;
  const Real spin = pmbp->pcoord->coord_data.bh_spin;
  const auto eos = phydro->peos->eos_data;
  const Real dfloor = eos.dfloor;
  const Real r_min = 1.0 + std::sqrt(1.0 - SQR(spin));
  constexpr int nglob = 9;
  static_assert(nglob <= NHISTORY_VARIABLES,
                "Too many global integral columns");
  pdata->nhist = nglob;
  pdata->label[0] = "M_geo_b";
  pdata->label[1] = "M_b";
  pdata->label[2] = "M_ub";
  pdata->label[3] = "Lz";
  pdata->label[4] = "Lz_b";
  pdata->label[5] = "Lz_ub";
  pdata->label[6] = "eint";
  pdata->label[7] = "eint_b";
  pdata->label[8] = "eint_ub";
  pdata->symmetry_factor = (equatorial_fold == 0) ? 1 : 2;
  pdata->header_notes = {
      "_b/_ub: bound/unbound by -h u_t < 1 (M_geo_b: -u_t < 1); these "
      "columns ignore density-floored cells, rho <= dfloor"};
  pdata->header_params = {{"r_min", r_min}, {"dfloor", dfloor}};

  auto &u0 = phydro->u0;
  auto &w0 = phydro->w0;
  auto &size = pmbp->pmb->mb_size;
  auto &indcs = pm->mb_indcs;
  const int is = indcs.is, nx1 = indcs.nx1;
  const int js = indcs.js, nx2 = indcs.nx2;
  const int ks = indcs.ks, nx3 = indcs.nx3;
  const int nkji = nx3 * nx2 * nx1;
  const int nji = nx2 * nx1;
  const int nmkji = pmbp->nmb_thispack * nkji;

  array_sum::GlobalSum sum;
  Kokkos::parallel_reduce(
      "DebrisGlobalSums", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
      KOKKOS_LAMBDA(const int idx, array_sum::GlobalSum &mb_sum) {
        // m, k, j, i, with k, j, i relative to the first active cell
        const int m = idx / nkji;
        const int k = (idx - m * nkji) / nji;
        const int j = (idx - m * nkji - k * nji) / nx1;
        const int i = idx - m * nkji - k * nji - j * nx1;
        array_sum::GlobalSum cell; // zero-initialized

        const auto &mb = size.d_view(m);
        const Real x = CellCenterX(i, nx1, mb.x1min, mb.x1max);
        const Real y = CellCenterX(j, nx2, mb.x2min, mb.x2max);
        const Real z = CellCenterX(k, nx3, mb.x3min, mb.x3max);
        // Kerr-Schild r at the cell center
        const Real r2 = SQR(x) + SQR(y) + SQR(z) - SQR(spin);
        const Real r_ks =
            sqrt(0.5 * (r2 + sqrt(SQR(r2) + 4.0 * SQR(spin * z))));
        if (r_ks > r_min) {
          const int kk = k + ks, jj = j + js, ii = i + is;
          const Real rho = w0(m, IDN, kk, jj, ii);
          const Real eint = w0(m, IEN, kk, jj, ii);
          const Real uu[3] = {w0(m, IVX, kk, jj, ii), w0(m, IVY, kk, jj, ii),
                              w0(m, IVZ, kk, jj, ii)};

          // u_t from the primitive velocity and metric
          Real glower[4][4], gupper[4][4];
          ComputeMetricAndInverse(x, y, z, minkowski, spin, glower, gupper);
          Real q = 0.0;
          for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b)
              q += glower[a + 1][b + 1] * uu[a] * uu[b];
          }
          const Real alpha = sqrt(-1.0 / gupper[0][0]);
          const Real lorentz = sqrt(1.0 + q);
          Real u_t = glower[0][0] * lorentz / alpha;
          for (int a = 0; a < 3; ++a)
            u_t +=
                glower[0][a + 1] * (uu[a] - alpha * lorentz * gupper[0][a + 1]);
          const Real enthalpy = eos.is_lte_gas_rad
              ? lte::EnthalpyDensity(eos, rho, eint, lte::Pressure(eos, rho, eint))/rho
              : 1.0 + eos.gamma*eint/rho;
          // 0 for Bernoulli-bound gas, 1 for unbound
          const int unbound = (-enthalpy * u_t < 1.0) ? 0 : 1;
          // The density floor leaves rho = dfloor exactly; such cells enter
          // only the totals Lz and eint.
          const bool floored = !(rho > dfloor);

          const Real vol = mb.dx1 * mb.dx2 * mb.dx3;
          const Real dmass = vol * u0(m, IDN, kk, jj, ii);
          const Real dlz =
              vol * (x * u0(m, IM2, kk, jj, ii) - y * u0(m, IM1, kk, jj, ii));
          const Real deint = dmass * eint / rho;
          cell.the_array[3] = dlz;
          cell.the_array[6] = deint;
          if (!floored) {
            if (-u_t < 1.0)
              cell.the_array[0] = dmass;
            cell.the_array[1 + unbound] = dmass;
            cell.the_array[4 + unbound] = dlz;
            cell.the_array[7 + unbound] = deint;
          }
        }
        mb_sum += cell;
      },
      Kokkos::Sum<array_sum::GlobalSum>(sum));

  // A half-domain mesh holds half of each integral.
  const Real factor = static_cast<Real>(pdata->symmetry_factor);
  for (int n = 0; n < nglob; ++n)
    pdata->hdata[n] = factor * sum.the_array[n];
}

//----------------------------------------------------------------------------------------
//! \fn bool ShockCompression()
//! \brief Shock test for one cell from primitives w: the cell compresses
//! (div v < 0), the total pressure over the cell and its six face neighbours
//! satisfies p_max > dlim * p_min, and, unless gradient = kNoGradient, grad(rho)
//! does not point against grad(p) or grad(T) (Schaal & Springel 2015, criterion 2).
//! Across a shock p, T and rho all rise together; at a contact rho and T jump in
//! opposite directions at nearly uniform p. Gradients are centred differences.

KOKKOS_INLINE_FUNCTION
bool ShockCompression(const DvceArray5D<Real> &w, const int m, const int k,
                      const int j, const int i, const Real h1, const Real h2,
                      const Real h3, const Real dlim, const int gradient,
                      const EOS_Data &eos) {
  const Real div = (w(m,IVX,k,j,i+1) - w(m,IVX,k,j,i-1))*h1 +
                   (w(m,IVY,k,j+1,i) - w(m,IVY,k,j-1,i))*h2 +
                   (w(m,IVZ,k+1,j,i) - w(m,IVZ,k-1,j,i))*h3;
  if (!(div < 0.0)) return false;
  // stencil order: centre, then -/+ neighbours along x1, x2, x3
  const int di[7] = {0, -1, 1, 0, 0, 0, 0};
  const int dj[7] = {0, 0, 0, -1, 1, 0, 0};
  const int dk[7] = {0, 0, 0, 0, 0, -1, 1};
  Real d[7], q[7];
  Real pmin = std::numeric_limits<Real>::max(), pmax = 0.0;
  for (int n = 0; n < 7; ++n) {
    d[n] = w(m,IDN,k+dk[n],j+dj[n],i+di[n]);
    q[n] = lte::Pressure(eos, d[n], w(m,IEN,k+dk[n],j+dj[n],i+di[n]));
    pmin = fmin(pmin, q[n]);
    pmax = fmax(pmax, q[n]);
  }
  if (!(pmax > dlim*pmin)) return false;
  if (gradient == kNoGradient) return true;
  if (gradient == kTemperatureGradient) {
    for (int n = 1; n < 7; ++n) q[n] = lte::TemperatureFromPressure(eos, d[n], q[n]);
  }
  const Real grad_dot = (q[2] - q[1])*(d[2] - d[1])*h1*h1 +
                        (q[4] - q[3])*(d[4] - d[3])*h2*h2 +
                        (q[6] - q[5])*(d[6] - d[5])*h3*h3;
  return grad_dot >= 0.0;
}

//----------------------------------------------------------------------------------------
//! \fn int SupersonicTests()
//! \brief Diagnostic only (<problem>/de_diagnostic): the two shock tests of the
//! athenak-transients dual-energy scheme, for comparison with ShockCompression.
//! Bit 2: the cell converges faster than sound across its own stencil,
//! [sum_d (v_d(-1) - v_d(+1))]^2 > c_s^2. Bit 3: gas flows into the steady
//! structure the cell sits in faster than M_c c_s: along each axis that
//! converges across both stencil pairs, the structure moves at s = [rho
//! v]/[rho] between the cells two off, the inflow is the largest |v - s| in the
//! stencil, measured in M_c c_s of that cell, M_c = q + sqrt(q^2 + 1), q =
//! (Gamma_1 + 1)/4, and the squares are summed over the axes. Velocities are
//! u^i/W with W = sqrt(1 + |u|^2) (flat metric), so in Kerr-Schild they are
//! approximate.

KOKKOS_INLINE_FUNCTION
Real FlatVelocity(const DvceArray5D<Real> &w, const int m, const int k,
                  const int j, const int i, const int d) {
  const Real ux = w(m, IVX, k, j, i), uy = w(m, IVY, k, j, i),
             uz = w(m, IVZ, k, j, i);
  return w(m, IVX + d, k, j, i) / sqrt(1.0 + ux * ux + uy * uy + uz * uz);
}

KOKKOS_INLINE_FUNCTION
int SupersonicTests(const DvceArray5D<Real> &w, const int m, const int k,
                    const int j, const int i, const EOS_Data &eos) {
  const int di[3] = {1, 0, 0}, dj[3] = {0, 1, 0}, dk[3] = {0, 0, 1};
  int bits = 0;
  Real conv = 0.0;
  for (int d = 0; d < 3; ++d) {
    conv += FlatVelocity(w, m, k - dk[d], j - dj[d], i - di[d], d) -
            FlatVelocity(w, m, k + dk[d], j + dj[d], i + di[d], d);
  }
  const auto centre =
      lte::Thermodynamics(eos, w(m, IDN, k, j, i), w(m, IEN, k, j, i));
  if (conv > 0.0 && conv * conv > centre.sound_speed_sq)
    bits |= 4;

  Real ratio2 = 0.0;
  for (int d = 0; d < 3; ++d) {
    Real rho[5], vel[5];
    for (int o = 0; o < 5; ++o) {
      const int kk = k + (o - 2) * dk[d], jj = j + (o - 2) * dj[d],
                ii = i + (o - 2) * di[d];
      rho[o] = w(m, IDN, kk, jj, ii);
      vel[o] = FlatVelocity(w, m, kk, jj, ii, d);
    }
    // the axis converges across both stencil pairs
    if (!(vel[1] > vel[3] && vel[0] > vel[4]))
      continue;
    const Real drho = rho[0] - rho[4];
    const Real rounding = 2.0 * std::numeric_limits<Real>::epsilon() *
                          (fabs(rho[0] * vel[0]) + fabs(rho[4] * vel[4]));
    if (!(fabs(drho) * 0.1 * sqrt(centre.sound_speed_sq) > rounding))
      continue;
    const Real s = (rho[0] * vel[0] - rho[4] * vel[4]) / drho;
    // inflow: the largest |v - s| over the stencil (the upstream-most gas)
    Real inflow = 0.0;
    int up = 0;
    for (int o = 0; o < 5; ++o) {
      if (o != 2 && fabs(vel[o] - s) > inflow) {
        inflow = fabs(vel[o] - s);
        up = o;
      }
    }
    const int ku = k + (up - 2) * dk[d], ju = j + (up - 2) * dj[d],
              iu = i + (up - 2) * di[d];
    const auto st =
        lte::Thermodynamics(eos, w(m, IDN, ku, ju, iu), w(m, IEN, ku, ju, iu));
    if (!(st.pressure > 0.0 && st.sound_speed_sq > 0.0))
      continue;
    const Real gamma1 = st.sound_speed_sq * st.enthalpy / st.pressure;
    const Real q = 0.25 * (gamma1 + 1.0);
    const Real mach = q + sqrt(q * q + 1.0);
    ratio2 += SQR(inflow) / (mach * mach * st.sound_speed_sq);
  }
  if (ratio2 > 1.0)
    bits |= 8;
  return bits;
}

//----------------------------------------------------------------------------------------
//! \fn void DebrisShockFlag()
//! \brief User source-term hook for the shock-flagged entropy scheme: sets
//! Hydro::de_eneq (energy equation in ConsToPrim) once per step, at its first
//! stage, from the step-start primitives w0, and holds it through the step. (A
//! stage's E - E_kin misses the kinetic energy of the stage's velocity change;
//! that error cancels over a whole step, not where a cell switches between
//! stages.) A cell is flagged if it or one of its face neighbours satisfies
//! ShockCompression. The flag is set on the whole array including ghost zones,
//! which ConsToPrim also converts; the two outermost ghost layers, with no room
//! for the stencil, copy the flag of the nearest cell that has it. Adds no
//! source term.
//! With <problem>/de_diagnostic, scalar 1 holds at every stage the sum of
//! 1 (flagged), 2 (ShockCompression before widening), and 4 and 8 (the tests of
//! SupersonicTests).

void DebrisShockFlag(Mesh *pm, const Real bdt) {
  (void)bdt;
  MeshBlockPack *pmbp = pm->pmb_pack;
  auto &indcs = pm->mb_indcs;
  const int n1 = indcs.nx1 + 2 * indcs.ng;
  const int n2 = indcs.nx2 + 2 * indcs.ng;
  const int n3 = indcs.nx3 + 2 * indcs.ng;
  const int nmb = pmbp->nmb_thispack;
  auto &flag = pmbp->phydro->de_eneq;
  auto candidate = pmbp->phydro->de_candidate;
  const bool diagnostic = de_diagnostic;
  if (pm->ncycle != de_flag_cycle) {
    de_flag_cycle = pm->ncycle;
    auto &w0 = pmbp->phydro->w0;
    auto &size = pmbp->pmb->mb_size;
    const auto eos = pmbp->phydro->peos->eos_data;
    const Real dlim = 1.0 + de_delta;
    const int gradient = de_gradient;
    par_for(
        "debris_shock_candidates", DevExeSpace(), 0, nmb - 1, 1, n3 - 2, 1,
        n2 - 2, 1, n1 - 2, KOKKOS_LAMBDA(int m, int k, int j, int i) {
          const Real h1 = 0.5 / size.d_view(m).dx1;
          const Real h2 = 0.5 / size.d_view(m).dx2;
          const Real h3 = 0.5 / size.d_view(m).dx3;
          int bits =
              ShockCompression(w0, m, k, j, i, h1, h2, h3, dlim, gradient, eos)
                  ? 1
                  : 0;
          if (diagnostic && i >= 2 && i <= n1 - 3 && j >= 2 && j <= n2 - 3 &&
              k >= 2 && k <= n3 - 3) {
            bits |= SupersonicTests(w0, m, k, j, i, eos);
          }
          candidate(m, k, j, i) = bits;
        });
    par_for(
        "debris_shock_flag", DevExeSpace(), 0, nmb - 1, 0, n3 - 1, 0, n2 - 1, 0,
        n1 - 1,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
          const int ic = i < 2 ? 2 : (i > n1 - 3 ? n1 - 3 : i);
          const int jc = j < 2 ? 2 : (j > n2 - 3 ? n2 - 3 : j);
          const int kc = k < 2 ? 2 : (k > n3 - 3 ? n3 - 3 : k);
          flag(m, k, j, i) =
              ((candidate(m, kc, jc, ic) | candidate(m, kc, jc, ic - 1) |
                candidate(m, kc, jc, ic + 1) | candidate(m, kc, jc - 1, ic) |
                candidate(m, kc, jc + 1, ic) | candidate(m, kc - 1, jc, ic) |
                candidate(m, kc + 1, jc, ic)) &
               1) != 0;
        });
  }
  if (diagnostic) {
    // Written into the updated conserved state before this stage's ConsToPrim,
    // so the primitive holds the code exactly (except where a density floor
    // binds).
    auto &u0 = pmbp->phydro->u0;
    const int slot = pmbp->phydro->nhydro + 1;
    par_for(
        "debris_shock_diagnostic", DevExeSpace(), 0, nmb - 1, 0, n3 - 1, 0,
        n2 - 1, 0, n1 - 1,
        KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
          const bool inner = i >= 1 && i <= n1 - 2 && j >= 1 && j <= n2 - 2 &&
                             k >= 1 && k <= n3 - 2;
          const int bits = inner ? candidate(m, k, j, i) : 0;
          const Real code =
              (flag(m, k, j, i) ? 1 : 0) + 2 * (bits & 1) + (bits & 12);
          u0(m, slot, k, j, i) = u0(m, IDN, k, j, i) * code;
        });
  }
}

} // namespace
