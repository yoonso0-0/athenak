#ifndef EOS_LTE_C2P_HYD_HPP_
#define EOS_LTE_C2P_HYD_HPP_
//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <limits>

#include "eos/eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "eos/lte_gas_rad.hpp"

namespace lte {

// k = |S|/(D+tau). Evaluate Galeazzi et al. (2013), Eq. C16, using the
// minimum of epsilon at v=k. The rationalized difference avoids cancellation
// between the bulk kinetic terms when the gas is cold or strongly boosted.
KOKKOS_INLINE_FUNCTION
Real EnergyAboveMinimum(const Real z, const Real z_k, const Real w_k,
                        const Real norm, const Real w) {
  const Real dz = z_k - z;
  return norm * (dz / (w * w_k + z * z_k + 1.0)) * dz;
}

KOKKOS_INLINE_FUNCTION
Real VelocityResidual(const Real x, const Real d, const Real z_k,
                      const Real w_k, const Real norm, const Real eps_min,
                      const EOS_Data &eos) {
  const Real z = x * z_k;
  const Real w = hypot(static_cast<Real>(1.0), z);
  const Real rho = d / w;
  const Real delta_eps = EnergyAboveMinimum(z, z_k, w_k, norm, w);
  const Real p = Pressure(eos, rho, rho * (eps_min + delta_eps));
  // 1 + eps_min = norm. This form also gives a nonnegative residual at x=1
  // when a cold state's enthalpy rounds to its rest-mass contribution.
  return (x - 1.0) + x * ((delta_eps + p / rho) / norm);
}

// D, S^i and tau here are measured by the normal observer. s2 is S_i S^i
// in the spatial metric, and the primitive velocity is W v^i.
KOKKOS_INLINE_FUNCTION
bool Recover(const HydCons1D &u, const Real s2, const EOS_Data &eos,
             HydPrim1D &w, bool &dfloor_used, bool &efloor_used,
             int &iter_used) {
  if (!Kokkos::isfinite(u.d) || !Kokkos::isfinite(u.e) ||
      !Kokkos::isfinite(s2)) {
    return false;
  }
  const Real d = fmax(u.d, eos.dfloor);
  dfloor_used = u.d < eos.dfloor;
  // Roundoff in S_i S^i can go slightly negative for nearly zero momentum.
  const Real s = sqrt(fmax(s2, static_cast<Real>(0.0)));
  const Real r = s / d;
  const Real q = u.e / d;
  if (!Kokkos::isfinite(r) || !Kokkos::isfinite(q)) {
    return false;
  }

  const Real w_cold = hypot(static_cast<Real>(1.0), r);
  const Real q_cold = r * (r / (1.0 + w_cold));
  // The pressureless state at this D and S has the minimum allowed tau.
  const Real gap = fmax(q - q_cold, 0.0);
  if (q < q_cold) {
    efloor_used = true;
  }

  // norm = sqrt((1+q)^2-r^2) after the cold bound above.
  const Real energy_sum = 2.0 * w_cold + gap;
  const Real norm = hypot(static_cast<Real>(1.0), sqrt(gap) * sqrt(energy_sum));
  const Real eps_min = gap * (energy_sum / (norm + 1.0));
  const Real z_k = r / norm;
  const Real w_k = hypot(static_cast<Real>(1.0), z_k);
  if (!Kokkos::isfinite(eps_min)) {
    return false;
  }

  Real x = 1.0;
  if (z_k > 0.0 && gap > 0.0) {
    // Bracket v by k/(1+max(p/e)) and k. Solve for x=z/z_k so the
    // tolerance has the same meaning for small and large momenta.
    const Real a_max = fmax(eos.gamma - 1.0, static_cast<Real>(1.0 / 3.0));
    Real lo =
        1.0 / hypot(static_cast<Real>(1.0), sqrt(a_max * (2.0 + a_max)) * w_k);
    Real hi = 1.0;
    Real flo = VelocityResidual(lo, d, z_k, w_k, norm, eps_min, eos);
    Real fhi = VelocityResidual(hi, d, z_k, w_k, norm, eps_min, eos);
    if (!Kokkos::isfinite(flo) || !Kokkos::isfinite(fhi)) {
      return false;
    }
    constexpr Real roundoff = 2.0 * std::numeric_limits<Real>::epsilon();
    const Real tol = fmax(eos.c2p_tol, roundoff);
    // At the root the unscaled slope is 1-v^2*c_s^2. Since c_s^2 <= a_max,
    // tighten the residual criterion for nearly luminal sound speeds.
    const Real residual_tol = fmax(roundoff, (1.0 - a_max) * tol);
    if (fabs(flo) <= residual_tol) {
      x = lo;
    } else if (fabs(fhi) > residual_tol) {
      // Roundoff can move a root just below the analytic lower bound.
      if (flo > 0.0) {
        lo = 0.0;
        flo = -1.0;
      }
      // Illinois false position, with bisection if interpolation rounds to an
      // endpoint.
      int last_side = 0;
      for (iter_used = 0; iter_used < eos.c2p_max_iter; ++iter_used) {
        x = lo + (hi - lo) * ((-flo) / (fhi - flo));
        if (!(x > lo && x < hi)) {
          x = 0.5 * (lo + hi);
        }
        const Real f = VelocityResidual(x, d, z_k, w_k, norm, eps_min, eos);
        if (!Kokkos::isfinite(f)) {
          return false;
        }
        if (fabs(f) <= residual_tol || hi - lo <= tol * x) {
          break;
        }
        if (f > 0.0) {
          hi = x;
          fhi = f;
          if (last_side == 1) {
            flo *= 0.5;
          }
          last_side = 1;
        } else {
          lo = x;
          flo = f;
          if (last_side == -1) {
            fhi *= 0.5;
          }
          last_side = -1;
        }
      }
      if (iter_used == eos.c2p_max_iter) {
        return false;
      }
    }
  }

  const Real z = x * z_k;
  const Real lor = hypot(static_cast<Real>(1.0), z);
  const Real rho = d / lor;
  w.d = fmax(rho, eos.dfloor);
  dfloor_used = dfloor_used || rho < eos.dfloor;
  w.e = w.d * (eps_min + EnergyAboveMinimum(z, z_k, w_k, norm, lor));
  if (!Kokkos::isfinite(w.e)) {
    return false;
  }
  if (!ClearlyAboveEnergyFloor(eos, w.d, w.e)) {
    const Real efloor = InternalEnergyFloor(eos, w.d);
    if (w.e < efloor) {
      w.e = efloor;
      efloor_used = true;
    }
  }
  const Real direction_scale = (s > 0.0) ? z / s : 0.0;
  w.vx = direction_scale * u.mx;
  w.vy = direction_scale * u.my;
  w.vz = direction_scale * u.mz;
  return true;
}

// GR stored energy is this metric-dependent offset minus normal-frame tau.
KOKKOS_INLINE_FUNCTION
Real GREnergyOffset(const HydCons1D &u, const Real gupper[][4],
                    const Real alpha) {
  const Real alpha_sq = -1.0 / gupper[0][0];
  const Real one_minus_alpha = (-gupper[0][0] - 1.0) * alpha_sq / (1.0 + alpha);
  return one_minus_alpha * u.d +
         alpha_sq *
             (gupper[0][1] * u.mx + gupper[0][2] * u.my + gupper[0][3] * u.mz);
}

KOKKOS_INLINE_FUNCTION
void SingleP2C_GRHyd(const Real glower[][4], const Real gupper[][4],
                     const HydPrim1D &w, const EOS_Data &eos, HydCons1D &u) {
  // The normal has zero covariant spatial components. Lower the primitive
  // velocity with the spatial metric directly, without canceling shift terms.
  const Real ux =
      glower[1][1] * w.vx + glower[1][2] * w.vy + glower[1][3] * w.vz;
  const Real uy =
      glower[2][1] * w.vx + glower[2][2] * w.vy + glower[2][3] * w.vz;
  const Real uz =
      glower[3][1] * w.vx + glower[3][2] * w.vy + glower[3][3] * w.vz;
  const Real z2 = w.vx * ux + w.vy * uy + w.vz * uz;
  const Real lor = sqrt(1.0 + z2);
  const Real alpha = sqrt(-1.0 / gupper[0][0]);
  const Real u0 = lor / alpha;
  const Real p = Pressure(eos, w.d, w.e);
  const Real h_u0 = EnthalpyDensity(eos, w.d, w.e, p) * u0;
  u.d = w.d * u0;
  u.mx = h_u0 * ux;
  u.my = h_u0 * uy;
  u.mz = h_u0 * uz;

  // Form the normal-frame energy minus rest mass first, using W-1 = z^2/(W+1).
  const Real tau = w.e + z2 * (w.e + p + w.d * (lor / (lor + 1.0)));
  u.e = GREnergyOffset(u, gupper, alpha) - tau;
}

KOKKOS_INLINE_FUNCTION
void SingleC2P_GRHyd(const HydCons1D &u, Real glower[][4], Real gupper[][4],
                     const EOS_Data &eos, HydPrim1D &w, bool &dfloor_used,
                     bool &efloor_used, bool &c2p_failure, int &iter_used,
                     Real *tau = nullptr) {
  HydCons1D u_normal;
  Real s2;
  TransformToSRHyd(u, glower, gupper, s2, u_normal);
  // Evaluate tau directly from the rest-mass-subtracted GR energy. This
  // preserves the thermal contribution in the nearly flat, cold limit.
  const Real alpha = sqrt(-1.0 / gupper[0][0]);
  u_normal.e = GREnergyOffset(u, gupper, alpha) - u.e;
  if (tau != nullptr) *tau = u_normal.e;
  if (!Recover(u_normal, s2, eos, w, dfloor_used, efloor_used, iter_used)) {
    w = {eos.dfloor, 0.0, 0.0, 0.0, InternalEnergyFloor(eos, eos.dfloor)};
    c2p_failure = true;
  }
}

// At fixed entropy, solve z*h(rho,s) = |S|/D with rho = D/W in the
// normal frame. Its derivative h*(1-v^2*c_s^2) is positive for a causal EOS.
KOKKOS_INLINE_FUNCTION
bool RecoverFromEntropy(const HydCons1D &u, Real glower[][4], Real gupper[][4],
                        const EOS_Data &eos, const Real entropy, HydPrim1D &w,
                        bool &dfloor_used, bool &efloor_used, int &iterations) {
  HydCons1D normal;
  Real s2;
  TransformToSRHyd(u, glower, gupper, s2, normal);
  const Real q = sqrt(fmax(s2, static_cast<Real>(0.0))) / normal.d;
  if (!Kokkos::isfinite(q) || !(normal.d > 0.0)) return false;
  const Real tol = fmax(eos.c2p_tol, 4.0 * std::numeric_limits<Real>::epsilon());
  Real lo = 0.0, hi = q, z = 0.0;
  for (iterations = 0; iterations < eos.c2p_max_iter; ++iterations) {
    const Real lor = hypot(static_cast<Real>(1.0), z);
    const Real rho = normal.d / lor;
    const Real e = EnergyFromEntropy(eos, rho, entropy);
    if (!Kokkos::isfinite(e) || !(e >= 0.0)) return false;
    const auto state = Thermodynamics(eos, rho, e);
    const Real h = state.enthalpy / rho;
    const Real f = z - q / h;
    if (!Kokkos::isfinite(h) || !Kokkos::isfinite(f)) return false;
    if (fabs(f) <= tol * z) {
      w.d = fmax(rho, eos.dfloor);
      dfloor_used = rho < eos.dfloor;
      w.e = dfloor_used ? EnergyFromEntropy(eos, w.d, entropy) : e;
      const Real emin = eos.is_lte_gas_rad ? InternalEnergyFloor(eos, w.d) :
          fmax(eos.IdealEintFloor(w.d), eos.sfloor * pow(w.d, eos.gamma)/(eos.gamma-1.0));
      efloor_used = w.e < emin;
      w.e = fmax(w.e, emin);
      const Real scale = (1.0 / h) / normal.d;
      w.vx = normal.mx * scale;
      w.vy = normal.my * scale;
      w.vz = normal.mz * scale;
      return true;
    }
    if (f > 0.0) hi = z;
    else lo = z;
    const Real next = z - f / (1.0 - SQR(z / lor) * state.sound_speed_sq);
    z = (next > lo && next <= hi) ? next : 0.5 * (lo + hi);
  }
  return false;
}

} // namespace lte

#endif // EOS_LTE_C2P_HYD_HPP_
