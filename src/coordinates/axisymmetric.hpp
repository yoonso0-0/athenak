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

// Axisymmetric finite volumes on the z=0, y=R half-plane. Store the same
// sqrt(-g_cart) U and F as in 3D. Apply the cylindrical Jacobian only in
// integrations, so reconstruction and primitive recovery stay Cartesian.
namespace axisymmetric {

KOKKOS_INLINE_FUNCTION
Real RingVolume(const RegionSize &s, Real radius) {
  return 2.0*M_PI*radius*s.dx1*s.dx2;
}

// (R_+ F_+ - R_- F_-)/R_c. The inner face at the axis has zero area.
// j is relative to the first active row. Extend R with sign for FOFC ghosts.
KOKKOS_INLINE_FUNCTION
Real FluxDifference(const RegionSize &s, int j, Real lower, Real upper) {
  const Real r = s.x2min + j*s.dx2;
  // Ignore the zero-area face even if its metric at the BH origin is singular.
  const Real inner = (r == 0.0) ? 0.0 : r*lower;
  const Real outer = (r + s.dx2 == 0.0) ? 0.0 : (r + s.dx2)*upper;
  return (outer - inner)/(r + 0.5*s.dx2);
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
