//========================================================================================
// AthenaK astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file lane_emden.cpp
//! \brief Analytic n=1 Newtonian polytrope in its own fixed gravitational field, with an
//! optional tidal field from a point-mass companion on a circular equatorial orbit.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "athena.hpp"
#include "bvals/bvals.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mesh/mesh.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"
#include "srcterms/srcterms.hpp"

namespace {

struct StarParameters {
  Real radius;
  Real four_pi_g_rho_c;
  Real gm_over_radius;
};

StarParameters star;

// Companion of mass M' at d(t) = a (cos(omega t), sin(omega t), 0). The star stays at
// the origin, so working in its (accelerating) frame removes the companion's pull there:
// g = -GM' [(x - d)/|x - d|^3 + d/a^3].
struct CompanionParameters {
  Real gm;  // GM'
  Real separation;
  Real omega;
  Real stage_offset[3];  // (t_stage - t)/dt at each explicit RK stage
};

CompanionParameters companion;

// The source hook gets no stage index, so count its calls within each cycle.
Real StageTime(const Mesh *pm) {
  static int last_cycle = -1, stage = 0;
  stage = (pm->ncycle == last_cycle) ? stage + 1 : 0;
  last_cycle = pm->ncycle;
  return pm->time + companion.stage_offset[stage] * pm->dt;
}

bool AxisCoversStar(Real lower, Real upper, BoundaryFlag inner_bc,
                    BoundaryFlag outer_bc, Real radius, bool mirror_ok) {
  // A reflecting face at the origin stands in for the mirrored half of the star.
  const bool covers_negative =
      lower <= -radius ||
      (mirror_ok && lower == 0.0 && inner_bc == BoundaryFlag::reflect);
  const bool covers_positive =
      upper >= radius ||
      (mirror_ok && upper == 0.0 && outer_bc == BoundaryFlag::reflect);
  return covers_negative && covers_positive;
}

KOKKOS_INLINE_FUNCTION
Real PotentialDepth(Real r, Real radius) {
  // (Phi(R) - Phi(r))/(GM/R). Inside R this is the Lane-Emden theta = sin(xi)/xi.
  if (r >= radius)
    return radius / r - 1.0;
  const Real xi = M_PI * (r / radius);
  return (xi == 0.0) ? 1.0 : Kokkos::sin(xi) / xi;
}

KOKKOS_INLINE_FUNCTION
Real AccelerationOverRadius(Real r, const StarParameters &s) {
  // Returns g/r, i.e. g = -G M(<r) x/r^3, with M(<r) from the analytic polytrope
  // (the atmosphere's mass is neglected).
  if (r >= s.radius) {
    const Real radius_over_r = s.radius / r;
    return -(s.gm_over_radius / r / r) * radius_over_r;
  }
  const Real xi = M_PI * (r / s.radius);
  if (xi < 0.1) {
    // Evaluate (sin(xi) - xi cos(xi))/xi^3 without cancellation at the origin.
    const Real xi2 = SQR(xi);
    return -s.four_pi_g_rho_c *
           (1.0 / 3.0 -
            xi2 * (1.0 / 30.0 - xi2 * (1.0 / 840.0 - xi2 / 45360.0)));
  }
  return -s.four_pi_g_rho_c * (Kokkos::sin(xi) - xi * Kokkos::cos(xi)) /
         (SQR(xi) * xi);
}

void ApplyGravity(Mesh *pm, const Real bdt) {
  auto *pmbp = pm->pmb_pack;
  const auto indcs = pm->mb_indcs;
  const auto size = pmbp->pmb->mb_size;
  const auto u0 = pmbp->phydro->u0;
  const auto w0 = pmbp->phydro->w0;
  const auto s = star;
  const auto c = companion;
  Real dx = 0.0, dy = 0.0, gm_over_a3 = 0.0;
  if (c.gm > 0.0) {
    const Real phase = c.omega * StageTime(pm);
    dx = c.separation * std::cos(phase);
    dy = c.separation * std::sin(phase);
    gm_over_a3 = c.gm / (SQR(c.separation) * c.separation);
  }

  par_for(
      "lane_emden_gravity", DevExeSpace(), 0, pmbp->nmb_thispack - 1, indcs.ks,
      indcs.ke, indcs.js, indcs.je, indcs.is, indcs.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        const auto &mb = size.d_view(m);
        const Real x = CellCenterX(i - indcs.is, indcs.nx1, mb.x1min, mb.x1max);
        const Real y = CellCenterX(j - indcs.js, indcs.nx2, mb.x2min, mb.x2max);
        const Real z = CellCenterX(k - indcs.ks, indcs.nx3, mb.x3min, mb.x3max);
        const Real r = Kokkos::sqrt(SQR(x) + SQR(y) + SQR(z));

        const Real g_over_r = AccelerationOverRadius(r, s);
        Real gx = g_over_r * x, gy = g_over_r * y, gz = g_over_r * z;
        if (c.gm > 0.0) {
          const Real sx = x - dx, sy = y - dy;
          const Real s2 = SQR(sx) + SQR(sy) + SQR(z);
          const Real gm_over_s3 = c.gm / (s2 * Kokkos::sqrt(s2));
          gx -= gm_over_s3 * sx + gm_over_a3 * dx;
          gy -= gm_over_s3 * sy + gm_over_a3 * dy;
          gz -= gm_over_s3 * z;
        }

        // u0 is already partly updated this stage, so take rho and v from w0.
        const Real rho_dt = bdt * w0(m, IDN, k, j, i);
        u0(m, IM1, k, j, i) += rho_dt * gx;
        u0(m, IM2, k, j, i) += rho_dt * gy;
        u0(m, IM3, k, j, i) += rho_dt * gz;
        u0(m, IEN, k, j, i) +=
            rho_dt * (gx * w0(m, IVX, k, j, i) + gy * w0(m, IVY, k, j, i) +
                      gz * w0(m, IVZ, k, j, i));
      });
}

} // namespace

void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  auto *pmbp = pmy_mesh_->pmb_pack;
  auto *phydro = pmbp->phydro;
  if (phydro == nullptr || pmbp->pmhd != nullptr || !pmy_mesh_->three_d ||
      pmbp->pcoord->is_special_relativistic ||
      pmbp->pcoord->is_general_relativistic ||
      pmbp->pcoord->is_dynamical_relativistic ||
      !phydro->peos->eos_data.is_ideal) {
    std::cerr << "lane_emden requires 3D Newtonian hydrodynamics with an "
                 "ideal-gas EOS.\n";
    std::exit(EXIT_FAILURE);
  }
  if (pmbp->pgrav != nullptr ||
      (phydro->psrc != nullptr && phydro->psrc->self_gravity)) {
    std::cerr
        << "lane_emden supplies fixed gravity. Remove the <gravity> block and "
        << "disable <hydro_srcterms>/self_gravity.\n";
    std::exit(EXIT_FAILURE);
  }

  const Real radius = pin->GetOrAddReal("problem", "radius", 1.0);
  const Real rho_c = pin->GetOrAddReal("problem", "central_density", 1.0);
  const Real grav = pin->GetOrAddReal("problem", "gravitational_constant", 1.0);
  const Real p_fraction =
      pin->GetOrAddReal("problem", "atmosphere_pressure_fraction", 1.e-6);
  const Real temperature_fraction =
      pin->GetOrAddReal("problem", "atmosphere_temperature_fraction", 0.5);
  // Companion mass in units of the star's, separation in units of R.
  const Real mass_ratio = pin->GetOrAddReal("problem", "companion_mass_ratio", 0.0);
  const Real separation =
      radius * pin->GetOrAddReal("problem", "companion_separation", 4.0);
  const Real gamma = phydro->peos->eos_data.gamma;
  if (!std::isfinite(radius) || radius <= 0.0 || !std::isfinite(rho_c) ||
      rho_c <= 0.0 || !std::isfinite(grav) || grav <= 0.0 ||
      !std::isfinite(gamma) || gamma <= 1.0 ||
      !(p_fraction > 0.0 && p_fraction < 1.0)) {
    std::cerr
        << "lane_emden requires finite positive radius, central_density and "
        << "gravitational_constant, gamma > 1, and "
           "atmosphere_pressure_fraction "
        << "between zero and one.\n";
    std::exit(EXIT_FAILURE);
  }
  if (!std::isfinite(temperature_fraction) || temperature_fraction <= 0.0) {
    std::cerr << "lane_emden requires a finite positive "
                 "atmosphere_temperature_fraction.\n";
    std::exit(EXIT_FAILURE);
  }
  const auto &box = pmy_mesh_->mesh_size;
  const auto &bc = pmy_mesh_->mesh_bcs;
  // The orbit breaks the x and y mirror symmetries but keeps z -> -z.
  const bool xy_mirror_ok = !(mass_ratio > 0.0);
  if (!AxisCoversStar(box.x1min, box.x1max, bc[inner_x1], bc[outer_x1], radius,
                      xy_mirror_ok) ||
      !AxisCoversStar(box.x2min, box.x2max, bc[inner_x2], bc[outer_x2], radius,
                      xy_mirror_ok) ||
      !AxisCoversStar(box.x3min, box.x3max, bc[inner_x3], bc[outer_x3], radius,
                      true)) {
    std::cerr
        << "lane_emden needs each axis to extend beyond the stellar surface "
           "or have a reflecting face at the origin on that side (z only with "
           "a companion).\n";
    std::exit(EXIT_FAILURE);
  }

  // M = 4 rho_c R^3/pi and P_c = (GM/R) rho_c/2 for n=1.
  const Real gm_over_radius = (4.0 / M_PI) * grav * rho_c * SQR(radius);
  star = {radius, static_cast<Real>(4.0 * M_PI * grav * rho_c), gm_over_radius};

  // Keplerian circular orbit, omega^2 = G (M + M')/a^3.
  const Real gm_companion = mass_ratio * gm_over_radius * radius;
  companion = {gm_companion, separation,
               std::sqrt((gm_over_radius * radius + gm_companion) /
                         (SQR(separation) * separation)),
               {0.0, 0.0, 0.0}};
  if (mass_ratio > 0.0) {
    const std::string integrator = pin->GetOrAddString("time", "integrator", "rk2");
    if (integrator == "rk2") {
      companion.stage_offset[1] = 1.0;
    } else if (integrator == "rk3") {
      companion.stage_offset[1] = 1.0;
      companion.stage_offset[2] = 0.5;
    } else if (integrator != "rk1") {
      std::cerr << "lane_emden companion supports only rk1, rk2 and rk3.\n";
      std::exit(EXIT_FAILURE);
    }
  }

  user_srcs = true;
  user_srcs_func = ApplyGravity;

  // At an origin symmetry plane, the initial coordinate normal to the face is odd.
  // Register this on restart too, before the hydro ghost zones are filled.
  const Real face_position[6] = {box.x1min, box.x1max, box.x2min, box.x2max,
                                box.x3min, box.x3max};
  for (int face = inner_x1; face <= outer_x3; ++face) {
    const int scalar = 1 + face / 2;
    if (scalar < phydro->nscalars && bc[face] == BoundaryFlag::reflect &&
        face_position[face] == 0.0) {
      phydro->pbval_u->hydro_reflect_odd[face] = phydro->nhydro + scalar;
    }
  }
  if (restart)
    return;

  const Real p_c = 0.5 * gm_over_radius * rho_c;
  const Real theta_match = std::sqrt(p_fraction);
  const Real p_match = p_c * p_fraction;
  const Real atmosphere_temperature = temperature_fraction * gm_over_radius;
  const Real inv_gm1 = 1.0 / (gamma - 1.0);
  const auto indcs = pmy_mesh_->mb_indcs;
  const auto size = pmbp->pmb->mb_size;
  const auto u0 = phydro->u0;
  const int nhydro = phydro->nhydro;
  const int nvar = nhydro + phydro->nscalars;

  par_for(
      "lane_emden_init", DevExeSpace(), 0, pmbp->nmb_thispack - 1, indcs.ks,
      indcs.ke, indcs.js, indcs.je, indcs.is, indcs.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        const auto &mb = size.d_view(m);
        const Real x = CellCenterX(i - indcs.is, indcs.nx1, mb.x1min, mb.x1max);
        const Real y = CellCenterX(j - indcs.js, indcs.nx2, mb.x2min, mb.x2max);
        const Real z = CellCenterX(k - indcs.ks, indcs.nx3, mb.x3min, mb.x3max);
        const Real r = Kokkos::sqrt(SQR(x) + SQR(y) + SQR(z));
        const Real depth = PotentialDepth(r, radius);

        Real rho, pressure;
        if (depth > theta_match) {
          rho = rho_c * depth;
          pressure = p_c * SQR(depth);
        } else {
          // Isothermal hydrostatic atmosphere, P/rho = atmosphere_temperature.
          // P is continuous at the switch; rho jumps unless the temperatures match.
          pressure = p_match *
                     Kokkos::exp((depth - theta_match) / temperature_fraction);
          rho = pressure / atmosphere_temperature;
        }
        u0(m, IDN, k, j, i) = rho;
        u0(m, IM1, k, j, i) = 0.0;
        u0(m, IM2, k, j, i) = 0.0;
        u0(m, IM3, k, j, i) = 0.0;
        u0(m, IEN, k, j, i) = pressure * inv_gm1;
        // Passive scalars 0-3 tag each cell with its initial r, x, y, z; the rest are 0.
        const Real tag[4] = {r, x, y, z};
        for (int n = nhydro; n < nvar; ++n) {
          u0(m, n, k, j, i) = (n - nhydro < 4) ? rho * tag[n - nhydro] : 0.0;
        }
      });
}
