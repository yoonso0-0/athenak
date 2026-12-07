//========================================================================================
// AthenaK astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file lane_emden.cpp
//! \brief Analytic n=1 Newtonian polytrope in its fixed gravitational field.

#include <cmath>
#include <cstdlib>
#include <iostream>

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

bool AxisCoversStar(Real lower, Real upper, BoundaryFlag inner_bc,
                    BoundaryFlag outer_bc, Real radius) {
  // A reflecting face at the origin stands in for the mirrored half of the star.
  const bool covers_negative =
      lower <= -radius || (lower == 0.0 && inner_bc == BoundaryFlag::reflect);
  const bool covers_positive =
      upper >= radius || (upper == 0.0 && outer_bc == BoundaryFlag::reflect);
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

  par_for(
      "lane_emden_gravity", DevExeSpace(), 0, pmbp->nmb_thispack - 1, indcs.ks,
      indcs.ke, indcs.js, indcs.je, indcs.is, indcs.ie,
      KOKKOS_LAMBDA(int m, int k, int j, int i) {
        const auto &mb = size.d_view(m);
        const Real x = CellCenterX(i - indcs.is, indcs.nx1, mb.x1min, mb.x1max);
        const Real y = CellCenterX(j - indcs.js, indcs.nx2, mb.x2min, mb.x2max);
        const Real z = CellCenterX(k - indcs.ks, indcs.nx3, mb.x3min, mb.x3max);
        const Real r = Kokkos::sqrt(SQR(x) + SQR(y) + SQR(z));

        // u0 is already partly updated this stage, so take rho and v from w0.
        const Real impulse =
            bdt * w0(m, IDN, k, j, i) * AccelerationOverRadius(r, s);
        u0(m, IM1, k, j, i) += impulse * x;
        u0(m, IM2, k, j, i) += impulse * y;
        u0(m, IM3, k, j, i) += impulse * z;
        u0(m, IEN, k, j, i) +=
            impulse * (x * w0(m, IVX, k, j, i) + y * w0(m, IVY, k, j, i) +
                       z * w0(m, IVZ, k, j, i));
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
  if (!AxisCoversStar(box.x1min, box.x1max, bc[inner_x1], bc[outer_x1],
                      radius) ||
      !AxisCoversStar(box.x2min, box.x2max, bc[inner_x2], bc[outer_x2],
                      radius) ||
      !AxisCoversStar(box.x3min, box.x3max, bc[inner_x3], bc[outer_x3],
                      radius)) {
    std::cerr
        << "lane_emden needs each axis to extend beyond the stellar surface "
           "or have a reflecting face at the origin on that side.\n";
    std::exit(EXIT_FAILURE);
  }

  // M = 4 rho_c R^3/pi and P_c = (GM/R) rho_c/2 for n=1.
  const Real gm_over_radius = (4.0 / M_PI) * grav * rho_c * SQR(radius);
  star = {radius, static_cast<Real>(4.0 * M_PI * grav * rho_c), gm_over_radius};
  user_srcs = true;
  user_srcs_func = ApplyGravity;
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
  const int nvar = phydro->nhydro + phydro->nscalars;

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
        for (int n = IEN + 1; n < nvar; ++n) {
          u0(m, n, k, j, i) = 0.0;
        }
      });
}
