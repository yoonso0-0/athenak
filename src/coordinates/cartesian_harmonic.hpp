#ifndef COORDINATES_CARTESIAN_HARMONIC_HPP_
#define COORDINATES_CARTESIAN_HARMONIC_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cartesian_harmonic.hpp
//! \brief Kerr metric (M = 1) in horizon-penetrating Cartesian harmonic
//! coordinates of Cook & Scheel (1997, PRD 56, 4775).
//
//
// COORDINATES
// -----------
// Cartesian Kerr-Schild (CKS) coordinates (t_KS, x, y, z) are
//    x + iy = (r + ia) e^{i phi} sin(theta),
//    z = r cos(theta).
//
// The harmonic coordinates (T, X, Y, Z) replace the Boyer-Lindquist r by the
// shifted spheroidal radius R = r - M and shift the time as:
//    X + iY = (R + ia) e^{i phi} sin(theta),
//    Z = R cos(theta),
//    T = t_KS - 2M ln((r - r_-)/(2M))  or
//      = t_KS - 2M ln((R + R_+)/(2M))  where R_+ = sqrt(M^2 - a^2).
//
// Properties:
//   - the outer horizon r_+ = M + R_+ is at R = R_+,
//   - R = 0 (r = M, inside the horizon) is a coordinate singularity: the disk
//     X^2+Y^2 <= a^2, Z = 0 (the origin for a = 0). It must be excised.
//   - Given (X, Y, Z), R is the positive root of the CKS relation for r with r
//     replaced by R:
//        R^4 - (X^2+Y^2+Z^2-a^2) R^2 - a^2 Z^2 = 0.
//
//
// NOTATION
// --------
// - CKS coords use lower case variables (t_KS, x^i) and harmonic coords use upper
//  case (T, X^I), r vs R. In code, r = R + M is labelled r_BL, and R is `R`
//  (`r_spheroidal` in the chart-neutral helpers, which take either radius).
//
// - Indices show which coordinate system a component belongs to:
//    CKS:       mu, nu (spacetime), i, j (spatial; time index t)
//    harmonic:  A, B (spacetime),   I, J, K (spatial; time index written 0)
//
// - d_A = d/dX^A is the partial derivative in harmonic coordinates.
//
// - An object keeps its symbol in both systems: l_mu and l_A are the CKS and
//  harmonic components of the same covector l.
//
// - Arrays with one index of each kind (Lambda^i_I, d_I n^i) are Jacobians
//
// - delta^i_I is the identity matrix pairing equal labels
//    (x <-> X, y <-> Y, z <-> Z).
//
// - The spin a and the covector l are never used as indices.
//
//
// METRIC
// ------
// The CKS metric is g_{mu nu} = eta_{mu nu} + 2H l_mu l_nu with
//   l_mu = (1, n_i),
//   n_i  = ((r x + a y)/(r^2+a^2), (r y - a x)/(r^2+a^2), z/r),
//   H    = M r^3/(r^4 + a^2 z^2).
// n is the spheroidal unit direction (delta^{ij} n_i n_j = 1) and l is null.
// Since l^mu = (-1, n^i) with either eta or g, n^i = n_i, so the code stores
// one array, nhat. This holds only for CKS components.
//
// The map from harmonic (T, X^I) to CKS (t_KS, x^i) coordinates is
//    x^i  = delta^i_I X^I + M n^i
//    t_KS = T + 2M ln((R + R_+)/(2M)).
// Since n_x + i n_y = e^{i phi} sin(theta) and n_z = cos(theta) depend only
// on the angles, and (x, y, z, r) and (X, Y, Z, R) obey the same spheroidal
// relation, n^i has the same algebraic form in both charts, with (x, y, z, r)
// replaced by (X, Y, Z, R):
//   from (X + iY)/(R + ia) and Z/R,
//   n^i = ((R X + a Y)/(R^2+a^2), (R Y - a X)/(R^2+a^2), Z/R).
// Note that H does not keep its form. In harmonic variables,
//   H   = M r R^2/(r^2 R^2 + a^2 Z^2)   (r = R + M, z = Z r/R).
//
// Harmonic components follow from the pullback
//   l_A  = (dx^mu/dX^A) l_mu,
//   g_AB = (dx^mu/dX^A) (dx^nu/dX^B) eta_{mu nu} + 2H l_A l_B,
//
// with the Jacobian (dx^mu/dX^A) given as
//   d_0 t_KS = 1,
//   d_0 x^i  = 0,
//   d_J t_KS = (dt_KS/dR) (d_J R),
//   d_I x^i  = Lambda^i_I = delta^i_I + M (d_I n^i).
//
// This gives (see LowerMetric())
//   l_0  = 1,
//   l_J  = (dt_KS/dR) d_J R + delta^i_J n_i,
//   g_00 = -1 + 2H,
//   g_0J = -(dt_KS/dR) d_J R + 2H l_J,
//   g_IJ = - (dt_KS/dR)^2 (d_I R) (d_J R)
//          + delta_ij Lambda^i_I Lambda^j_J
//          + 2H l_I l_J.
// The terms without H are the pullback of eta; their minus signs come from
// eta_tt = -1.
//
//
// DERIVATIVES
// -----------
// The derivatives d_K g_AB are computed exactly (to roundoff) with
// forward-mode automatic differentiation:
//   - A Dual holds a value v and its gradient d[k] = d_k v.
//   - Overloaded +, -, *, / apply the sum, product and quotient rules, so any
//     expression built from them carries its exact gradient.
//   - LowerMetric() is a template on the scalar type T (not the harmonic time
//     T): T = Real gives the metric, and T = Dual with inputs seeded as
//     X = (X;1,0,0), Y = (Y;0,1,0), Z = (Z;0,0,1) gives
//     g[A][B].d = (d_X, d_Y, d_Z) g_AB.
//   - Apart from the seeds, the only gradient set by hand is that of R, which
//     is computed with sqrt (no Dual overload); see the Dual overload of
//     Radius().
//
//
// USAGE
// -----
// When compiled with -DCARTESIAN_HARMONIC=ON, ComputeMetricAndInverse()
// and ComputeMetricDerivatives() in cartesian_ks.hpp forward to the functions
// here. Since sqrt(-g) != 1 (unlike CKS), the GR (M)HD conserved variables,
// fluxes, source terms and face-centered magnetic fields are densitized by
// sqrt(-g) (see SqrtMinusDetMetric()). Only the fixed-spacetime GR path is
// supported: there is no ADM decomposition, so runs with <adm> or <z4c>
// blocks abort at startup (see coordinates.cpp).

#include <math.h>

#include "athena.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/symmetric_sums.hpp"

// Uses cartesian_ks::Radius, defined in cartesian_ks.hpp before it includes
// this file.
#ifndef COORDINATES_CARTESIAN_KS_HPP_
#error "include coordinates/cartesian_ks.hpp instead of cartesian_harmonic.hpp"
#endif

namespace cartesian_harmonic {

// CHART-NEUTRAL HELPERS. Dual, Radius() (cartesian_ks::Radius() and its Dual
// overload below), SpheroidalUnitvector() and SpheroidalRadiusGradient() do not
// depend on the harmonic chart: they solve the spheroidal relation
//   x + iy = (s + ia) e^{i phi} sin(theta),   z = s cos(theta)
// for whichever Cartesian triple they are given, with s = r_BL for Kerr-Schild
// spatial coordinates and s = R = r_BL - M for Cartesian harmonic ones. They
// are used with Kerr-Schild coordinates too, which is why cartesian_ks.hpp
// includes this header in every build.

//----------------------------------------------------------------------------------------
//! \struct Dual
//! \brief forward-mode dual number: a value v and its gradient d[k] = d_k v
//! with respect to the three seeded coordinates. LowerMetric uses (X,Y,Z)
//! and MakeDualKSPosition (x,y,z).
//!
//! Formally v + d[0] e_X + d[1] e_Y + d[2] e_Z with e_i e_j = 0, so a product
//! of Duals keeps exactly the first-order (gradient) terms.

struct Dual {
  Real v;    // value
  Real d[3]; // gradient in the seeded coordinates
};

// builds a Dual from its value and gradient components
KOKKOS_INLINE_FUNCTION Dual MakeDual(const Real v, const Real d0, const Real d1,
                                     const Real d2) {
  Dual res;
  res.v = v;
  res.d[0] = d0;
  res.d[1] = d1;
  res.d[2] = d2;
  return res;
}

// plain value of a Real or Dual, for branch decisions (sign of Z, size of R)
KOKKOS_INLINE_FUNCTION Real Value(const Real &a) { return a; }
KOKKOS_INLINE_FUNCTION Real Value(const Dual &a) { return a.v; }

// v as a constant (zero gradient) of the same type as the second argument,
// whose value is ignored
KOKKOS_INLINE_FUNCTION Real Constant(const Real v, const Real &) { return v; }
KOKKOS_INLINE_FUNCTION Dual Constant(const Real v, const Dual &) {
  return MakeDual(v, 0.0, 0.0, 0.0);
}

//----------------------------------------------------------------------------------------
// Dual arithmetic. Each operator returns the value of the operation and its
// gradient from the corresponding differentiation rule. Real operands are
// constants (zero gradient).

// sum rule: d(a + b) = da + db
KOKKOS_INLINE_FUNCTION Dual operator+(const Dual &a, const Dual &b) {
  return MakeDual(a.v + b.v, a.d[0] + b.d[0], a.d[1] + b.d[1], a.d[2] + b.d[2]);
}
KOKKOS_INLINE_FUNCTION Dual operator+(const Dual &a, const Real b) {
  return MakeDual(a.v + b, a.d[0], a.d[1], a.d[2]);
}
KOKKOS_INLINE_FUNCTION Dual operator+(const Real a, const Dual &b) {
  return b + a;
}

// negation and difference: d(-a) = -da, d(a - b) = da - db
KOKKOS_INLINE_FUNCTION Dual operator-(const Dual &a) {
  return MakeDual(-a.v, -a.d[0], -a.d[1], -a.d[2]);
}
KOKKOS_INLINE_FUNCTION Dual operator-(const Dual &a, const Dual &b) {
  return MakeDual(a.v - b.v, a.d[0] - b.d[0], a.d[1] - b.d[1], a.d[2] - b.d[2]);
}
KOKKOS_INLINE_FUNCTION Dual operator-(const Dual &a, const Real b) {
  return MakeDual(a.v - b, a.d[0], a.d[1], a.d[2]);
}
KOKKOS_INLINE_FUNCTION Dual operator-(const Real a, const Dual &b) {
  return MakeDual(a - b.v, -b.d[0], -b.d[1], -b.d[2]);
}

// product rule: d(a b) = da b + a db
KOKKOS_INLINE_FUNCTION Dual operator*(const Dual &a, const Dual &b) {
  return MakeDual(a.v * b.v, a.d[0] * b.v + a.v * b.d[0],
                  a.d[1] * b.v + a.v * b.d[1], a.d[2] * b.v + a.v * b.d[2]);
}
KOKKOS_INLINE_FUNCTION Dual operator*(const Dual &a, const Real b) {
  return MakeDual(a.v * b, a.d[0] * b, a.d[1] * b, a.d[2] * b);
}
KOKKOS_INLINE_FUNCTION Dual operator*(const Real a, const Dual &b) {
  return b * a;
}

// quotient rule: d(a/b) = (da - (a/b) db)/b
KOKKOS_INLINE_FUNCTION Dual operator/(const Dual &a, const Dual &b) {
  const Real inv_b = 1.0 / b.v;
  const Real a_over_b = a.v * inv_b;
  return MakeDual(a_over_b, (a.d[0] - a_over_b * b.d[0]) * inv_b,
                  (a.d[1] - a_over_b * b.d[1]) * inv_b,
                  (a.d[2] - a_over_b * b.d[2]) * inv_b);
}
KOKKOS_INLINE_FUNCTION Dual operator/(const Dual &a, const Real b) {
  const Real inv_b = 1.0 / b;
  return MakeDual(a.v * inv_b, a.d[0] * inv_b, a.d[1] * inv_b, a.d[2] * inv_b);
}
// d(a/b) = -(a/b^2) db for a constant numerator a
KOKKOS_INLINE_FUNCTION Dual operator/(const Real a, const Dual &b) {
  const Real a_over_b = a / b.v;
  const Real dquot_db = -a_over_b / b.v;
  return MakeDual(a_over_b, dquot_db * b.d[0], dquot_db * b.d[1],
                  dquot_db * b.d[2]);
}

//----------------------------------------------------------------------------------------
// Real overload of Radius(), the spheroidal radius s of (x,y,z) (chart-neutral,
// see above), so that templates on the scalar type (LowerMetric()) find it
// next to the Dual overload below.
using cartesian_ks::Radius;

//----------------------------------------------------------------------------------------
// Both spatial charts use the same spheroidal map with a different radius s
// (chart-neutral, see above). Supply (x, y, z, r_spheroidal) =
// (x_KS, y_KS, z_KS, r_BL) or (X, Y, Z, R), where R = r_BL - M.
// The direction n = (sin(theta) cos(phi), sin(theta) sin(phi),
// cos(theta)) is common to both charts since x + i y = (s + i a) (n_x + i n_y),
// z = s n_z.
template <typename T>
KOKKOS_INLINE_FUNCTION void
SpheroidalUnitvector(const T &x, const T &y, const T &z, const T &r_spheroidal,
                     const Real a, T nhat[3]) {
  const T r_spheroidal2 = SQR(r_spheroidal);
  const T r_spheroidal2_a2 = r_spheroidal2 + SQR(a);
  nhat[0] = (r_spheroidal * x + a * y) / r_spheroidal2_a2;
  nhat[1] = (r_spheroidal * y - a * x) / r_spheroidal2_a2;
  nhat[2] = z / r_spheroidal;
}

// Cartesian gradient of the spheroidal radius in the supplied chart (derivation
// at the Dual overload of Radius below).
template <typename T>
KOKKOS_INLINE_FUNCTION void
SpheroidalRadiusGradient(const T &x, const T &y, const T &z,
                         const T &r_spheroidal, const Real a, T dR_dx[3]) {
  const T R2 = SQR(r_spheroidal);
  const T R4_a2z2 = SQR(R2) + SQR(a) * SQR(z);
  dR_dx[0] = R2 * r_spheroidal * x / R4_a2z2;
  dR_dx[1] = R2 * r_spheroidal * y / R4_a2z2;
  dR_dx[2] = r_spheroidal * (R2 + SQR(a)) * z / R4_a2z2;
}

//----------------------------------------------------------------------------------------
//! \fn Dual Radius
//! \brief Dual overload of cartesian_ks::Radius(), so that templates on the
//! scalar type (LowerMetric()) get the radius for either type. The value is the
//! same as for Real, and the gradient follows from implicit differentiation of
//!   F(R; X,Y,Z) = R^4 - (X^2+Y^2+Z^2-a^2) R^2 - a^2 Z^2 = 0,
//! dR/dX^I = -(dF/dX^I)/(dF/dR). Eliminating X^2+Y^2+Z^2 with F = 0 gives
//!   dR/dX = R^3 X / D,   dR/dY = R^3 Y / D,   dR/dZ = R (R^2 + a^2) Z / D,
//!   D = R^4 + a^2 Z^2,
//! (SpheroidalRadiusGradient()), which the chain rule combines with the
//! gradients carried by the inputs (the unit seeds, except for a clamped Z in
//! LowerMetric()). Written here for the harmonic chart; chart-neutral like the
//! Real version.

KOKKOS_INLINE_FUNCTION
Dual Radius(const Dual &x, const Dual &y, const Dual &z, const Real a) {
  const Real r_spheroidal = cartesian_ks::Radius(x.v, y.v, z.v, a);
  Real dR_dx[3];
  SpheroidalRadiusGradient(x.v, y.v, z.v, r_spheroidal, a, dR_dx);
  Dual res;
  res.v = r_spheroidal;
  // Chain rule from (X, Y, Z) to the seeded coordinates q^k:
  //   dR/dq^k = (dR/dX) dX/dq^k + (dR/dY) dY/dq^k + (dR/dZ) dZ/dq^k,
  // where x.d[k] = dX/dq^k etc. With LowerMetric()'s unit seeds this is just
  // dR_dx[k]. It differs only where LowerMetric() clamps Z to a constant
  // (z.d = 0): there d_Z R = 0, consistent with the other Duals built from Z.
  for (int k = 0; k < 3; ++k) {
    res.d[k] = dR_dx[0] * x.d[k] + dR_dx[1] * y.d[k] + dR_dx[2] * z.d[k];
  }
  return res;
}

//----------------------------------------------------------------------------------------
// Spatial Jacobian Lambda^i_I = dx^i/dX^I = delta^i_I + M d_I n^i of the map
// x^i = delta^i_I X^I + M n^i, evaluated at a harmonic position.
//
//   Inputs:  x_H = (X, Y, Z), R and nhat = n at that point.
//   Outputs: dR_dx_H[i_H] = d_I R and jacobian[i][i_H] = Lambda^i_I.
//
// SpatialJacobianAtKS() evaluates the same Jacobian at a CKS position.
template <typename T>
KOKKOS_INLINE_FUNCTION void
SpatialJacobianAtHarmonic(const T x_H[3], const T &R, const Real a,
                          const Real mass, const T nhat[3], T dR_dx_H[3],
                          T jacobian[3][3]) {
  SpheroidalRadiusGradient(x_H[0], x_H[1], x_H[2], R, a, dR_dx_H);

  // Differentiate n = ((R X + a Y)/(R^2+a^2), (R Y - a X)/(R^2+a^2), Z/R).
  // First include the dependence through R, then the explicit X, Y, Z terms.
  const T R2 = SQR(R);
  const T R2_a2 = R2 + SQR(a);
  T grad_nhat[3][3];
  for (int i_H = 0; i_H < 3; ++i_H) {
    grad_nhat[0][i_H] = (x_H[0] - 2.0 * R * nhat[0]) * dR_dx_H[i_H] / R2_a2;
    grad_nhat[1][i_H] = (x_H[1] - 2.0 * R * nhat[1]) * dR_dx_H[i_H] / R2_a2;
    grad_nhat[2][i_H] = -x_H[2] * dR_dx_H[i_H] / R2;
  }
  grad_nhat[0][0] = grad_nhat[0][0] + R / R2_a2;
  grad_nhat[0][1] = grad_nhat[0][1] + a / R2_a2;
  grad_nhat[1][0] = grad_nhat[1][0] - a / R2_a2;
  grad_nhat[1][1] = grad_nhat[1][1] + R / R2_a2;
  grad_nhat[2][2] = grad_nhat[2][2] + 1.0 / R;

  for (int i = 0; i < 3; ++i) {
    for (int i_H = 0; i_H < 3; ++i_H) {
      jacobian[i][i_H] = mass * grad_nhat[i][i_H] + ((i == i_H) ? 1.0 : 0.0);
    }
  }
}

// CKS position x_KS = (x,y,z) and its BL radius r_BL as Duals whose gradients
// are d/dx^k: unit seeds for the coordinates and d_k r_BL for the radius, which
// varies with the CKS position too.
KOKKOS_INLINE_FUNCTION
void MakeDualKSPosition(const Real x_KS, const Real y_KS, const Real z_KS,
                        const Real r_BL, const Real a, Dual x_KS_dual[3],
                        Dual &r_BL_dual) {
  Real drBL_dx[3];
  SpheroidalRadiusGradient(x_KS, y_KS, z_KS, r_BL, a, drBL_dx);
  x_KS_dual[0] = MakeDual(x_KS, 1.0, 0.0, 0.0);
  x_KS_dual[1] = MakeDual(y_KS, 0.0, 1.0, 0.0);
  x_KS_dual[2] = MakeDual(z_KS, 0.0, 0.0, 1.0);
  r_BL_dual = MakeDual(r_BL, drBL_dx[0], drBL_dx[1], drBL_dx[2]);
}

// Harmonic position x_H = X = x - M n of a CKS position x_KS = (x,y,z) with BL
// radius r_BL, and the direction n common to both charts. The two radii differ
// by M, so X = x - M n_x, Y = y - M n_y, and Z = z - M n_z, written as R n_z
// (equal since z = r_BL n_z), which avoids the cancellation in z - M n_z near
// R = 0. With Duals seeded by MakeDualKSPosition(), x_H[i_H].d[i] is
// dX^I/dx_KS^i.
template <typename T>
KOKKOS_INLINE_FUNCTION void
HarmonicPositionFromKS(const T &x_KS, const T &y_KS, const T &z_KS, const T &r_BL,
                       const Real a, const Real mass, T nhat[3], T x_H[3]) {
  SpheroidalUnitvector(x_KS, y_KS, z_KS, r_BL, a, nhat);
  x_H[0] = x_KS - mass * nhat[0];
  x_H[1] = y_KS - mass * nhat[1];
  x_H[2] = (r_BL - mass) * nhat[2];
}

// Evaluate the same Jacobian dx_KS/dX at a CKS position x_KS = (x,y,z) with BL
// radius r_BL.
template <typename T>
KOKKOS_INLINE_FUNCTION void
SpatialJacobianAtKS(const T &x_KS, const T &y_KS, const T &z_KS, const T &r_BL,
                    const Real a, const Real mass, T jacobian[3][3]) {
  T nhat[3], x_H[3], dR_dx_H[3];
  HarmonicPositionFromKS(x_KS, y_KS, z_KS, r_BL, a, mass, nhat, x_H);
  SpatialJacobianAtHarmonic(x_H, r_BL - mass, a, mass, nhat, dR_dx_H, jacobian);
}

// With Dual output, jacobian[i][i_H].d[j] is the derivative of dx_KS^i/dX^I
// with respect to x_KS^j.
KOKKOS_INLINE_FUNCTION
void SpatialJacobianAtKS(const Real x_KS, const Real y_KS, const Real z_KS,
                         const Real r_BL, const Real a, const Real mass,
                         Dual jacobian[3][3]) {
  Dual x_KS_dual[3], r_BL_dual;
  MakeDualKSPosition(x_KS, y_KS, z_KS, r_BL, a, x_KS_dual, r_BL_dual);
  SpatialJacobianAtKS(x_KS_dual[0], x_KS_dual[1], x_KS_dual[2], r_BL_dual, a, mass,
                      jacobian);
}

//----------------------------------------------------------------------------------------
//! \fn void LowerMetric
//! \brief lower metric g_AB at harmonic (X,Y,Z): the metric for T = Real,
//! and the metric with its gradient d_K g_AB for T = Dual. Notation as in
//! the file header.
//!
//! The metric contains first derivatives of R and n. SpheroidalRadiusGradient
//! and SpatialJacobianAtHarmonic evaluate these as T-valued expressions. For T
//! = Dual, this also propagates the second derivatives of R and n needed in d_K
//! g_AB.
//!
//! Near R = 0 the metric is not even Lorentzian in floating point. Points with
//! R < R_floor = max(0.1 R_+, 1e-3) are therefore evaluated at Z = R_floor
//! (Z >= 0) or Z = -R_floor (Z < 0), which gives R >= R_floor since |Z| <= R.
//! For R_+ > 2e-3 (a < 0.999998) such points are inside the default excision
//! radius R = R_+/2, so the clamp only keeps the metric finite in excised
//! cells. The clamped Z is a constant, so d_Z g_AB = 0 there.
//!
//! Variables and the symbols they hold (loops over harmonic spatial indices
//! I, J are named i_H, j_H):
//!   x_H, y_H, z_H            X, Y, Z (harmonic coordinates of the mesh point)
//!   mass, R_plus             M, R_+
//!   R_floor                  R_floor
//!   R, r_BL                  R, r = R + M
//!   dR_dx_H[j_H]             d_J R
//!   nhat[i]                  n^i = n_i (CKS components)
//!   jacobian[i][i_H]         Lambda^i_I
//!   dtKS_dR                  dt_KS/dR
//!   h_ks                     H
//!   l_H[j_H]                 l_J (harmonic components of l)
//! The CKS coordinates x^i are never formed; the CKS quantities needed (n^i,
//! H) are written directly in harmonic variables.

template <typename T>
KOKKOS_INLINE_FUNCTION void LowerMetric(const T &x_H, const T &y_H,
                                        const T &z_H_in, const bool minkowski,
                                        const Real a, T g[][4]) {
  const Real mass = minkowski ? 0.0 : 1.0;                 // M
  const Real R_plus = sqrt(fmax(SQR(mass) - SQR(a), 0.0)); // R_+

  // clamp Z near the R = 0 singularity (see above)
  const Real R_floor = fmax(0.1 * R_plus, 1.0e-3);
  T z_H = z_H_in;
  if (Radius(Value(x_H), Value(y_H), Value(z_H_in), a) < R_floor) {
    z_H = Constant((Value(z_H_in) >= 0.0) ? R_floor : -R_floor, z_H_in);
  }

  const T R = Radius(x_H, y_H, z_H, a);
  const T R2 = SQR(R);
  T nhat[3], dR_dx_H[3], jacobian[3][3];
  SpheroidalUnitvector(x_H, y_H, z_H, R, a, nhat);
  const T coords_H[3] = {x_H, y_H, z_H};
  SpatialJacobianAtHarmonic(coords_H, R, a, mass, nhat, dR_dx_H, jacobian);

  // dt_KS/dR = 2M/(R + R_+), from t_KS = T + 2M ln((R + R_+)/(2M))
  T dtKS_dR = (2.0 * mass) / (R + R_plus);
  // Boyer-Lindquist radius r = R + M
  T r_BL = R + mass;
  // H = M r^3/(r^4 + a^2 z^2), written with z = Z r/R
  T h_ks = mass * r_BL * R2 / (SQR(r_BL) * R2 + SQR(a) * SQR(z_H));

  //
  // l_H[j_H] = l_J: harmonic spatial components of the null covector l, whose
  // CKS components are l_mu = (1, n_i). The pullback of 2H l_mu l_nu is 2H l_A l_B.
  //
  // (1) Covector transformation:
  //       l_J = (dx^mu/dX^J) l_mu = (d_J t_KS) l_t + (d_J x^i) l_i.
  //
  // (2) - Time part: with l_t = 1 and d_J t_KS from the header Jacobian, the
  //       term is (dt_KS/dR) d_J R.
  //     - Spatial part: d_J x^i = Lambda^i_J = delta^i_J + M d_J n^i, so
  //       l_i Lambda^i_J = delta^i_J n_i + M n_i d_J n^i.
  //
  // (3) Differentiating |n|^2 = delta_ij n^i n^j = 1 gives n_i d_J n^i = 0, so
  //     the last term vanishes:
  //       l_J = (dt_KS/dR) d_J R + delta^i_J n_i.
  //     |n| = 1 holds identically in (X,Y,Z), to roundoff in R, because
  //       |n|^2 = (X^2+Y^2)/(R^2+a^2) + Z^2/R^2 = 1
  //     is equivalent to the quartic that defines R, so its derivatives vanish
  //     too and the term is zero also for T = Dual. The Z clamp above keeps
  //     R >= R_floor > 0, so n is well defined.
  //
  // The time component l_0 = (d_0 t_KS) l_t + (d_0 x^i) l_i = 1 enters g_00 and
  // g_0J below implicitly.
  //
  // In code, delta^i_J n_i is nhat[j_H]: the CKS component whose label matches
  // the harmonic index J.

  T l_H[3];
  for (int j_H = 0; j_H < 3; ++j_H) {
    l_H[j_H] = nhat[j_H] + dtKS_dR * dR_dx_H[j_H];
  }

  // assemble g_AB (see the file header)
  //   g_00 = -1 + 2H
  g[0][0] = 2.0 * h_ks - 1.0;
  //   g_0J = -(dt_KS/dR) d_J R + 2H l_J
  for (int j_H = 0; j_H < 3; ++j_H) {
    g[0][j_H + 1] = 2.0 * h_ks * l_H[j_H] - dtKS_dR * dR_dx_H[j_H];
    g[j_H + 1][0] = g[0][j_H + 1];
  }
  //   g_IJ = -(dt_KS/dR)^2 (d_I R) (d_J R) + delta_ij Lambda^i_I Lambda^j_J + 2H l_I l_J
  // The two factors that carry I and J are multiplied first and the x and y terms of the
  // sum over i are added first, so that a rotation by 90 degrees about z maps each
  // component (and, for T = Dual, its gradient) onto its image bitwise (see
  // symmetric_sums.hpp).
  for (int i_H = 0; i_H < 3; ++i_H) {
    for (int j_H = i_H; j_H < 3; ++j_H) {
      T g_IJ = jacobian[0][i_H] * jacobian[0][j_H] +
               jacobian[1][i_H] * jacobian[1][j_H] +
               jacobian[2][i_H] * jacobian[2][j_H];
      g_IJ = g_IJ - SQR(dtKS_dR) * (dR_dx_H[i_H] * dR_dx_H[j_H]) +
             2.0 * h_ks * (l_H[i_H] * l_H[j_H]);
      g[i_H + 1][j_H + 1] = g_IJ;
      g[j_H + 1][i_H + 1] = g_IJ;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void InvertMetric
//! \brief upper metric from lower metric via the 3+1 split.
//!
//! Writing g_00 = -alpha^2 + beta_i beta^i, g_0i = beta_i, g_ij = gamma_ij,
//! the inverse is
//!   g^00 = -1/alpha^2,  g^0i = beta^i/alpha^2,
//!   g^ij = gamma^ij - beta^i beta^j/alpha^2,
//! which only needs the inverse of the 3x3 spatial block. Nothing here is specific
//! to Kerr or to the chart: it inverts any metric whose constant-time slices are
//! spacelike (alpha^2 > 0).

KOKKOS_INLINE_FUNCTION
void InvertMetric(const Real glower[][4], Real gupper[][4]) {
  // inverse spatial metric gamma^ij. SpatialMetricDet() keeps the rotation symmetry
  // about z bitwise, as do the sums below, which add the x and y terms first (see
  // symmetric_sums.hpp).
  const Real det_gamma = SpatialMetricDet(glower);
  Real gamma_uu[3][3];
  adm::SpatialInv(1.0 / det_gamma, glower[1][1], glower[1][2], glower[1][3],
                  glower[2][2], glower[2][3], glower[3][3], &gamma_uu[0][0],
                  &gamma_uu[0][1], &gamma_uu[0][2], &gamma_uu[1][1],
                  &gamma_uu[1][2], &gamma_uu[2][2]);
  gamma_uu[1][0] = gamma_uu[0][1];
  gamma_uu[2][0] = gamma_uu[0][2];
  gamma_uu[2][1] = gamma_uu[1][2];

  // shift beta^i = gamma^ij beta_j with beta_j = g_0j
  Real beta_u[3];
  for (int i = 0; i < 3; ++i) {
    beta_u[i] = gamma_uu[i][0] * glower[0][1] + gamma_uu[i][1] * glower[0][2] +
                gamma_uu[i][2] * glower[0][3];
  }
  // lapse squared alpha^2 = beta^i beta_i - g_00
  const Real alpha2 = beta_u[0] * glower[0][1] + beta_u[1] * glower[0][2] +
                      beta_u[2] * glower[0][3] - glower[0][0];
  const Real inv_alpha2 = 1.0 / alpha2;

  gupper[0][0] = -inv_alpha2;
  for (int i = 0; i < 3; ++i) {
    gupper[0][i + 1] = beta_u[i] * inv_alpha2;
    gupper[i + 1][0] = gupper[0][i + 1];
    for (int j = 0; j < 3; ++j) {
      gupper[i + 1][j + 1] =
          gamma_uu[i][j] - beta_u[i] * beta_u[j] * inv_alpha2;
    }
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ComputeMetricAndInverse
//! \brief lower and upper metric at harmonic (X,Y,Z) = (x_H, y_H, z_H)

KOKKOS_INLINE_FUNCTION
void ComputeMetricAndInverse(Real x_H, Real y_H, Real z_H, bool minkowski,
                             Real a, Real glower[][4], Real gupper[][4]) {
  // T = Real: values only
  LowerMetric(x_H, y_H, z_H, minkowski, a, glower);
  InvertMetric(glower, gupper);
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ComputeMetricDerivatives
//! \brief partial derivatives of the lower metric,
//! dg_dx1[A][B] = d_X g_AB, dg_dx2 = d_Y g, dg_dx3 = d_Z g,
//! from LowerMetric() with T = Dual and unit seeds.

KOKKOS_INLINE_FUNCTION
void ComputeMetricDerivatives(Real x_H, Real y_H, Real z_H, bool minkowski,
                              Real a, Real dg_dx1[][4], Real dg_dx2[][4],
                              Real dg_dx3[][4]) {
  // seeds: d_K X = (1,0,0), d_K Y = (0,1,0), d_K Z = (0,0,1)
  const Dual x_H_dual = MakeDual(x_H, 1.0, 0.0, 0.0);
  const Dual y_H_dual = MakeDual(y_H, 0.0, 1.0, 0.0);
  const Dual z_H_dual = MakeDual(z_H, 0.0, 0.0, 1.0);
  Dual g[4][4];
  LowerMetric(x_H_dual, y_H_dual, z_H_dual, minkowski, a, g);
  for (int mu = 0; mu < 4; ++mu) {
    for (int nu = 0; nu < 4; ++nu) {
      dg_dx1[mu][nu] = g[mu][nu].d[0];
      dg_dx2[mu][nu] = g[mu][nu].d[1];
      dg_dx3[mu][nu] = g[mu][nu].d[2];
    }
  }
  return;
}

} // namespace cartesian_harmonic

#endif // COORDINATES_CARTESIAN_HARMONIC_HPP_
