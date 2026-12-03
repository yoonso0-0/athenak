#ifndef EOS_LTE_GAS_RAD_HPP_
#define EOS_LTE_GAS_RAD_HPP_
//========================================================================================
// AthenaK astrophysical fluid dynamics & numerical relativity code
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include <cmath>
#include <limits>

#include "eos/eos.hpp"

namespace lte {

// Invert y = a*T + b*T^4. The smaller of the pure-gas and pure-radiation
// temperatures bounds T from above. In scaled units the coefficients are in
// [0,1] and at least one is unity, so the root is in [0.72, 1]. From x=1,
// three Halley steps reach the root to roundoff for every coefficient ratio;
// a fixed count avoids a data-dependent exit.
KOKKOS_INLINE_FUNCTION
Real Temperature(const Real y, const Real a, const Real b) {
  if (y <= 0.0) {
    return 0.0;
  }
  if (b == 0.0) {
    return y / a;
  }
  const Real t_gas = y / a;
  const Real t_rad = sqrt(sqrt(y)) / sqrt(sqrt(b));
  const Real t_max = fmin(t_gas, t_rad);
  if (t_max == 0.0) {
    return 0.0;
  }
  const Real gas = t_max / t_gas;
  const Real rad = SQR(SQR(t_max / t_rad));
  Real x = 1.0;
  for (int n = 0; n < 3; ++n) {
    const Real rad_x2 = rad * x * x;
    const Real f = x * (gas + rad_x2 * x) - 1.0;
    const Real df = gas + 4.0 * rad_x2 * x;
    // Halley step; f''/2 = 6*rad*x^2.
    x -= f * df / (df * df - 6.0 * f * rad_x2);
  }
  return t_max * x;
}

KOKKOS_INLINE_FUNCTION
Real RadiationEnergy(const Real arad, const Real temperature) {
  const Real scaled = sqrt(sqrt(arad)) * temperature;
  const Real scaled_sq = SQR(scaled);
  return SQR(scaled_sq);
}

// With gamma=4/3, gas and photons both have p=e/3.
KOKKOS_INLINE_FUNCTION
bool UsesGammaLawPressure(const EOS_Data &eos) {
  return eos.arad == 0.0 || eos.gamma == static_cast<Real>(4.0 / 3.0);
}

KOKKOS_INLINE_FUNCTION
Real Pressure(const EOS_Data &eos, const Real d, const Real eint) {
  if (UsesGammaLawPressure(eos)) {
    return eos.IdealGasPressure(eint);
  }
  const Real t = Temperature(eint, d / (eos.gamma - 1.0), eos.arad);
  return d * t + RadiationEnergy(eos.arad, t) / 3.0;
}

KOKKOS_INLINE_FUNCTION
Real EnthalpyDensity(const EOS_Data &eos, const Real d, const Real eint,
                     const Real p) {
  return UsesGammaLawPressure(eos) ? (d + eos.gamma * eint) : (d + eint + p);
}

KOKKOS_INLINE_FUNCTION
Real TemperatureFromPressure(const EOS_Data &eos, const Real d, const Real p) {
  return Temperature(p, d, eos.arad / 3.0);
}

KOKKOS_INLINE_FUNCTION
Real InternalEnergyFromTemperature(const EOS_Data &eos, const Real d,
                                   const Real t) {
  return d * t / (eos.gamma - 1.0) + RadiationEnergy(eos.arad, t);
}

KOKKOS_INLINE_FUNCTION
Real InternalEnergyFromPressure(const EOS_Data &eos, const Real d,
                                const Real p) {
  if (UsesGammaLawPressure(eos)) {
    return p / (eos.gamma - 1.0);
  }
  return InternalEnergyFromTemperature(eos, d,
                                       TemperatureFromPressure(eos, d, p));
}

KOKKOS_INLINE_FUNCTION
Real InternalEnergyFloor(const EOS_Data &eos, const Real d) {
  return fmax(InternalEnergyFromPressure(eos, d, eos.pfloor),
              InternalEnergyFromTemperature(eos, d, eos.tfloor));
}

// Sufficient test for eint >= InternalEnergyFloor(d) without a temperature
// solve: p >= min(gamma-1, 1/3)*eint, and the temperature-floor energy is
// explicit. The gamma-law case keeps the direct comparison.
KOKKOS_INLINE_FUNCTION
bool ClearlyAboveEnergyFloor(const EOS_Data &eos, const Real d,
                             const Real eint) {
  return !UsesGammaLawPressure(eos) &&
         eint * fmin(eos.gamma - 1.0, static_cast<Real>(1.0 / 3.0)) >=
             eos.pfloor &&
         eint >= InternalEnergyFromTemperature(eos, d, eos.tfloor);
}

KOKKOS_INLINE_FUNCTION
void ApplyFloors(const EOS_Data &eos, Real &d, Real &eint) {
  d = fmax(d, eos.dfloor);
  if (!ClearlyAboveEnergyFloor(eos, d, eint)) {
    eint = fmax(eint, InternalEnergyFloor(eos, d));
  }
}

struct ThermodynamicState {
  Real pressure, enthalpy, sound_speed_sq;
};

KOKKOS_INLINE_FUNCTION
ThermodynamicState Thermodynamics(const EOS_Data &eos, const Real d,
                                  const Real eint) {
  const Real gm1 = eos.gamma - 1.0;
  if (UsesGammaLawPressure(eos)) {
    const Real p = eos.IdealGasPressure(eint);
    const Real h = d + (eos.gamma / gm1) * p;
    const Real cs2 = eos.gamma * p / (d + eos.gamma * p / gm1);
    return {p, h, cs2};
  }
  const Real t = Temperature(eint, d / gm1, eos.arad);
  const Real pg = d * t;
  const Real er = RadiationEnergy(eos.arad, t);
  const Real p = pg + er / 3.0;
  const Real h = d + eint + p;
  // Relativistic adiabatic derivative of the LTE mixture (Johnson 2009, Sec.
  // 3).
  const Real pg_h = pg / h;
  const Real er_h = er / h;
  const Real dp_dln_t = pg_h + (4.0 / 3.0) * er_h;
  const Real de_dln_t = pg_h / gm1 + 4.0 * er_h;
  const Real cs2 =
      (de_dln_t > 0.0) ? pg_h + dp_dln_t * (dp_dln_t / de_dln_t) : 0.0;
  return {p, h, cs2};
}

// Gamma-law states carry K = p/rho^gamma, including LTE with gamma=4/3.
// Otherwise carry s/R with unit reference density and temperature (Johnson 2009).
KOKKOS_INLINE_FUNCTION
Real EntropyScalar(const EOS_Data &eos, const Real rho, const Real e) {
  const Real gm1 = eos.gamma - 1.0;
  if (UsesGammaLawPressure(eos)) return gm1 * e / pow(rho, eos.gamma);
  const Real t = Temperature(e, rho / gm1, eos.arad);
  return log(t) / gm1 - log(rho) + (4.0 / 3.0) * (eos.arad * t) * t * t / rho;
}

KOKKOS_INLINE_FUNCTION
bool ValidEntropy(const EOS_Data &eos, const Real entropy) {
  return Kokkos::isfinite(entropy) && (!UsesGammaLawPressure(eos) || entropy > 0.0);
}

KOKKOS_INLINE_FUNCTION
Real EnergyFromEntropy(const EOS_Data &eos, const Real rho, const Real entropy) {
  const Real gm1 = eos.gamma - 1.0;
  if (UsesGammaLawPressure(eos)) return entropy * pow(rho, eos.gamma) / gm1;

  // x = 4*(gamma-1)*a*T^3/rho obeys log(x) + x = b. Newton in log(x)
  // avoids exponentiating the (potentially radiation-dominated) entropy.
  const Real lr = log(rho);
  const Real la = log(4.0 * gm1) + log(eos.arad);
  const Real b = la + (3.0 * gm1 - 1.0) * lr + 3.0 * gm1 * entropy;
  Real y = b > 1.0 ? log(b) : b;
  for (int n = 0; n < 8; ++n) {
    const Real x = exp(y);
    const Real dy = ((y - b) + x) / (1.0 + x);
    y -= dy;
    if (fabs(dy) <= 2.0 * std::numeric_limits<Real>::epsilon() *
                    fmax(1.0, fabs(y))) break;
  }
  return InternalEnergyFromTemperature(eos, rho, exp((y + lr - la) / 3.0));
}

} // namespace lte

#endif // EOS_LTE_GAS_RAD_HPP_
