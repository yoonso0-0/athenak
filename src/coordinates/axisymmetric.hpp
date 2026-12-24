#ifndef COORDINATES_AXISYMMETRIC_HPP_
#define COORDINATES_AXISYMMETRIC_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file axisymmetric.hpp
//! \brief Annular volume, flux-difference and restriction weights on an (x1,R) mesh.

#include <cmath>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"

// Finite volumes on the x3=0, x2=R half-plane. State and Riemann fluxes
// are per unit volume and area, respectively, as in Cartesian hydro.
namespace axisymmetric {

KOKKOS_INLINE_FUNCTION
Real RingVolume(const RegionSize &s, Real radius) {
  return 2.0*M_PI*radius*s.dx1*s.dx2;
}

// Annular centroid, including signed ghost rings. The axis is a face.
KOKKOS_INLINE_FUNCTION
Real Centroid(Real center, Real dr) {
  return center + dr*dr/(12.0*center);
}

// Radial reconstruction is last on a slice, so its face states remain
// available for source quadrature through the end of the RK stage.
struct RadialStates {
  bool ppm;
  DvceArray5D<Real> wl, wr;
};

// The radial momentum equation has a +p/R source for zero swirl. Subtract
// the radial mean pressure from both fluxes before weighting by radius
// to cancel constant pressure.
// js is the first active row. Extend R with sign for FOFC ghosts.
KOKKOS_INLINE_FUNCTION
Real FluxDifference(const RegionSize &s, const EOS_Data &eos,
                    const DvceArray5D<Real> &w, const DvceArray5D<Real> &flux,
                    const RadialStates &states, int m, int n, int j, int i, int js) {
  const Real r = s.x2min + (j-js)*s.dx2;
  Real p = 0.0;
  if (n == IM2) {
    p = eos.is_ideal ? eos.IdealGasPressure(w(m,IEN,0,j,i))
                     : SQR(eos.iso_cs)*w(m,IDN,0,j,i);
    if (s.x2min == 0.0 && (j == js || j == js-1)) {
      // For p(R) = p_axis + a R^2 the first ring's volume mean is
      // p_axis + a dx2^2/2, but the source needs p_axis + a dx2^2/3.
      // The reflected momentum flux estimates p_axis even during impact.
      // Some solvers give negative normal stress in a strong rarefaction.
      const Real p_axis = fmax(0.0, flux(m,IM2,0,js,i));
      p += (p_axis - p)/3.0;
    } else if (states.ppm) {
      // Simpson integration of the limited parabola (Mignone 2014,
      // Eqs. 43, 47, 67). Convert the volume mean to a radial mean
      // using the two face pressures reconstructed from this cell.
      const int v = eos.is_ideal ? IEN : IDN;
      const Real scale = eos.is_ideal ? eos.gamma-1.0 : SQR(eos.iso_cs);
      const Real dp = scale*(states.wr(m,v,0,j,i) - states.wl(m,v,0,j+1,i));
      p += dp*s.dx2/(12.0*(r+0.5*s.dx2));
    }
  }
  const Real lower = flux(m,n,0,j,i) - p;
  const Real upper = flux(m,n,0,j+1,i) - p;
  return ((r+s.dx2)*upper - r*lower)/(r+0.5*s.dx2);
}

// Average adjacent radial rows with the annular volume (or x-face area)
// weights. R_c is the center of the coarse annulus. The constant x width
// cancels, as does 2*pi. Use the difference to preserve a constant exactly.
KOKKOS_INLINE_FUNCTION
Real Average(const RegionSize &s, int fine_j, Real lower, Real upper) {
  const Real rc = s.x2min + (fine_j + 1)*s.dx2;
  return lower + (0.5 + 0.25*s.dx2/rc)*(upper - lower);
}

KOKKOS_INLINE_FUNCTION
Real Restrict(const DvceArray5D<Real> &u, const RegionSize &s,
              int m, int n, int j, int i, int js) {
  const Real lower = 0.5*(u(m,n,0,j,i) + u(m,n,0,j,i+1));
  const Real upper = 0.5*(u(m,n,0,j+1,i) + u(m,n,0,j+1,i+1));
  return Average(s, j-js, lower, upper);
}

}  // namespace axisymmetric
#endif  // COORDINATES_AXISYMMETRIC_HPP_
