#ifndef COORDINATES_SYMMETRIC_SUMS_HPP_
#define COORDINATES_SYMMETRIC_SUMS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file symmetric_sums.hpp
//! \brief Spatial sums and metric contractions evaluated in an order that the mesh
//! symmetries map onto itself.
//!
//! A reflection of an axis only changes signs, which floating-point arithmetic
//! reproduces exactly in any order. A rotation by 90 degrees about z also swaps the x
//! and y labels, x' = -y and y' = x, and so reorders sums over spatial indices and the
//! factors of products. These helpers add the x and y terms first and then the z term,
//! and they multiply the factors that carry spatial indices before a scalar factor. The
//! swap then maps every operation onto itself up to commuting its two operands, so the
//! result at the rotated point equals the rotated result bitwise. This requires the
//! code to be compiled without floating-point contraction (FMA), which would round a
//! product differently depending on which operand position it occupies.

#include "athena.hpp"

//----------------------------------------------------------------------------------------
//! \fn Real SpatialSum
//! \brief a1 + a2 + a3, with the x and y terms added first

KOKKOS_INLINE_FUNCTION
Real SpatialSum(const Real a1, const Real a2, const Real a3) {
  return (a1 + a2) + a3;
}

//----------------------------------------------------------------------------------------
//! \fn Real SpatialNormSq
//! \brief g_ij v^i v^j for the spatial block of the 4x4 metric g

KOKKOS_INLINE_FUNCTION
Real SpatialNormSq(const Real g[][4], const Real v1, const Real v2, const Real v3) {
  return ((g[1][1]*(v1*v1) + g[2][2]*(v2*v2)) + g[3][3]*(v3*v3))
       + 2.0*(g[1][2]*(v1*v2) + (g[1][3]*(v1*v3) + g[2][3]*(v2*v3)));
}

//----------------------------------------------------------------------------------------
//! \fn Real SpatialMetricDet
//! \brief determinant of the spatial block of the 4x4 metric g, with the terms the x-y
//! swap exchanges added first. Equal to adm::SpatialDet() up to roundoff, which sums the
//! same terms in an order that the swap does not preserve.

KOKKOS_INLINE_FUNCTION
Real SpatialMetricDet(const Real g[][4]) {
  return ((g[1][1]*g[2][2] - SQR(g[1][2]))*g[3][3]
          - (SQR(g[1][3])*g[2][2] + SQR(g[2][3])*g[1][1]))
       + 2.0*(g[1][2]*(g[1][3]*g[2][3]));
}

//----------------------------------------------------------------------------------------
//! \fn Real LowerIndex
//! \brief g_{mu nu} v^nu for the 4-vector v: the time term, then the spatial sum

KOKKOS_INLINE_FUNCTION
Real LowerIndex(const Real g[][4], const Real v[4], const int mu) {
  return g[mu][0]*v[0] + SpatialSum(g[mu][1]*v[1], g[mu][2]*v[2], g[mu][3]*v[3]);
}

//----------------------------------------------------------------------------------------
//! \fn Real GeodesicSource
//! \brief 0.5 d_k g_{mu nu} T^{mu nu} for the symmetric 4x4 arrays dg = d_k g and tt,
//! with the terms the x-y swap exchanges (01/02, 13/23, 11/22) added in pairs

KOKKOS_INLINE_FUNCTION
Real GeodesicSource(const Real dg[][4], const Real tt[][4]) {
  Real s_t = (0.5*(dg[0][0]*tt[0][0]) + dg[0][3]*tt[0][3]) + 0.5*(dg[3][3]*tt[3][3]);
  Real s_xy = (dg[0][1]*tt[0][1] + dg[0][2]*tt[0][2])
            + (dg[1][3]*tt[1][3] + dg[2][3]*tt[2][3]);
  Real s_pl = 0.5*(dg[1][1]*tt[1][1] + dg[2][2]*tt[2][2]) + dg[1][2]*tt[1][2];
  return (s_t + s_xy) + s_pl;
}

#endif // COORDINATES_SYMMETRIC_SUMS_HPP_
