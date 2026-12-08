#ifndef HYDRO_HYDROSTATIC_HPP_
#define HYDRO_HYDROSTATIC_HPP_
//========================================================================================
// AthenaK astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================

#include "eos/eos.hpp"
#include "hydro.hpp"
#include "mesh/mesh.hpp"

namespace hydro {

// Logarithmic primitive deviations keep the restored density and energy positive,
// including where the reference density changes sharply across a face.
KOKKOS_INLINE_FUNCTION
HydPrim1D RestoreHydrostaticState(const DvceArray5D<Real> &w, const EOS_Data &eos,
                                const HydrostaticState &ref, int ivx, int m,
                                int k, int j, int i) {
  const int ivy = IVX + (ivx - IVX + 1) % 3;
  const int ivz = IVX + (ivx - IVX + 2) % 3;
  const Real density = fmax(ref.density*Kokkos::exp(w(m, IDN, k, j, i)), eos.dfloor);
  const Real energy = fmax(ref.internal_energy*Kokkos::exp(w(m, IEN, k, j, i)),
                           eos.pfloor/(eos.gamma - 1.0));
  return {density, w(m, ivx, k, j, i), w(m, ivy, k, j, i), w(m, ivz, k, j, i), energy};
}

// At exact equilibrium the residual flux is identically zero. Detect it before
// the Riemann solve to avoid roundoff from the solver's intermediate states.
KOKKOS_INLINE_FUNCTION
bool AtHydrostaticState(const HydPrim1D &w, const HydrostaticState &ref) {
  return w.d == ref.density && w.e == ref.internal_energy &&
         w.vx == 0.0 && w.vy == 0.0 && w.vz == 0.0;
}

// Discrete time derivative of gas energy from the static gravitational field.
// Since d rho/dt = -div(F_mass), adding this term to -div(F_gas) evolves
// E_gas + rho*Phi_cell with the conservative flux F_gas + Phi_face*F_mass.
KOKKOS_INLINE_FUNCTION
Real HydrostaticWork(const HydrostaticReference &ref, const DvceFaceFld5D<Real> &flux,
                      const RegionSize &size, int m, int k, int j, int i) {
  const Real phi = ref.cell(m, k, j, i).state.potential;
  const auto &x = flux.x1f;
  const auto &y = flux.x2f;
  const auto &z = flux.x3f;
  const auto &px = ref.face[0];
  const auto &py = ref.face[1];
  const auto &pz = ref.face[2];
  return ((phi - px(m,k,j,i+1).potential)*x(m,IDN,k,j,i+1) -
          (phi - px(m,k,j,i  ).potential)*x(m,IDN,k,j,i  ))/size.dx1 +
         ((phi - py(m,k,j+1,i).potential)*y(m,IDN,k,j+1,i) -
          (phi - py(m,k,j  ,i).potential)*y(m,IDN,k,j  ,i))/size.dx2 +
         ((phi - pz(m,k+1,j,i).potential)*z(m,IDN,k+1,j,i) -
          (phi - pz(m,k  ,j,i).potential)*z(m,IDN,k  ,j,i))/size.dx3;
}

KOKKOS_INLINE_FUNCTION
Real HydrostaticSource(const HydrostaticReference &ref, const DvceFaceFld5D<Real> &flux,
                       const RegionSize &size, const DvceArray5D<Real> &w,
                       int n, int m, int k, int j, int i) {
  if (n == IEN) return HydrostaticWork(ref, flux, size, m, k, j, i);
  if (n >= IM1 && n <= IM3) {
    const auto &cell = ref.cell(m, k, j, i);
    return (w(m,IDN,k,j,i) - cell.state.density) * cell.acceleration[n - IM1];
  }
  return 0.0;
}

// SSP RK1-3 have gam0 + gam1 = 1. This form keeps an unchanged state exact.
// Share the stage arithmetic with the first-order flux correction predictor.
KOKKOS_INLINE_FUNCTION
Real HydrostaticStage(Real initial, Real current, Real gam0, Real beta_dt,
                      Real divf, Real source) {
  return initial + gam0*(current - initial) - beta_dt*(divf - source);
}

}  // namespace hydro
#endif  // HYDRO_HYDROSTATIC_HPP_
