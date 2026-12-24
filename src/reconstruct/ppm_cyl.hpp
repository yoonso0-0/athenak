#ifndef RECONSTRUCT_PPM_CYL_HPP_
#define RECONSTRUCT_PPM_CYL_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ppm_cyl.hpp
//! \brief Radial PPM4 on uniform cylindrical annuli. Mignone (2014), JCP 270, 784.

#include <cmath>

#include "athena.hpp"

namespace axisymmetric {

// Eq. (B.6). Face radius in units of dR, with b and c adjacent to the face.
// Use differences so a constant is reproduced exactly. At R=0 pair the
// reflected cells explicitly so an odd velocity gives exactly zero.
KOKKOS_INLINE_FUNCTION
Real PPMFace(Real x, Real a, Real b, Real c, Real d) {
  if (x == 0.0) return 0.5*(b+c) + 0.125*((b-a)+(c-d));
  const Real den = (120.0*x*x - 360.0)*x*x + 96.0;
  const Real wa = -(2*x-3)*(((5*x+8)*x-3)*x-4);
  const Real wc =  (2*x+1)*(((35*x-24)*x-93)*x+60);
  const Real wd = -(2*x+3)*(((5*x-8)*x-3)*x+4);
  return b + (wa*(a-b) + wc*(c-b) + wd*(d-b))/den;
}

// x is the signed inner face index, including reflected ghost rings.
// Clamp to adjacent means, then enforce monotonicity of the parabola
// with annular mean c (Eqs. 45-48, h+ = 3+g, h- = 3-g).
KOKKOS_INLINE_FUNCTION
void RadialPPM4(Real x, Real a, Real b, Real c, Real d, Real e,
                Real &inner, Real &outer) {
  inner = fmin(fmax(PPMFace(x, a,b,c,d), fmin(b,c)), fmax(b,c));
  outer = fmin(fmax(PPMFace(x+1, b,c,d,e), fmin(c,d)), fmax(c,d));
  const Real g = 1.0/(2*x+1);
  const Real dl = inner-c;
  const Real dr = outer-c;
  if (dl*dr >= 0.0) {
    inner = outer = c;
  } else if ((2+g)*fabs(dr) > (4-g)*fabs(dl)) {
    outer = c - (4-g)/(2+g)*dl;
  } else if ((2-g)*fabs(dl) > (4+g)*fabs(dr)) {
    inner = c - (4+g)/(2-g)*dr;
  }
}

}  // namespace axisymmetric
#endif  // RECONSTRUCT_PPM_CYL_HPP_
