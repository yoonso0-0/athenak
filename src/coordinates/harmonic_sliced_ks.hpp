#ifndef COORDINATES_HARMONIC_SLICED_KS_HPP_
#define COORDINATES_HARMONIC_SLICED_KS_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file harmonic_sliced_ks.hpp
//! \brief Kerr metric (M = 1) with the harmonic time of Cook & Scheel (1997,
//! PRD 56, 4775) and Cartesian Kerr-Schild spatial coordinates.
//
// COORDINATES AND NOTATION
// ------------------------
// The spatial coordinates x^i are those of Cartesian Kerr-Schild (CKS), and the
// time is the harmonic time T of cartesian_harmonic.hpp (see its COORDINATES
// section), written with the Boyer-Lindquist radius r (r_BL in code):
//   t_KS = T + 2M ln((r - r_-)/(2M)),
//   R_+ = sqrt(M^2 - a^2),   r_\pm = M \pm R_+.
// The shift is regular at the horizon r_+ for |a| < M. mu, nu (time index t)
// label x_KS^mu = (t_KS, x^i) and A, B (time index 0) label X^A = (T, x^i); the
// spatial indices i, j, k are shared. gKS is the CKS metric (namespace
// cartesian_ks). It is stationary, so its spatial derivatives at fixed t_KS are
// also those at fixed T. Other conventions as in cartesian_harmonic.hpp.
//
//
// METRIC
// ------
// The spatial gradient of t_KS at fixed T is
//   q_i = d_i t_KS = (dt_KS/dr) d_i r.
// The Jacobian J^mu_A = dx_KS^mu/dX^A is the identity except for J^t_i = q_i
// (-q_i in its inverse), so det(g) = det(gKS) = -1.
//
// The pullback gives
//   g_00 = gKS_tt
//   g_0i = gKS_ti + q_i gKS_tt
//   g_ij = gKS_ij + q_i gKS_tj + q_j gKS_ti + q_i q_j gKS_tt,
//   g^ij = gKS^ij
//   g^0i = gKS^ti - q_j gKS^ji
//   g^00 = gKS^tt - q_i (gKS^ti + g^0i).
//
// In closed form, g^00 = -1 - 2Mr/Sigma - 4M^2 (r + r_+)/[Sigma (r - r_-)] with
// Sigma = r^2 + (a z/r)^2, so the constant-T slices are spacelike for r > r_-.
// Near extremality q_i grows large near the horizon, and cancellation can
// spoil the positive definiteness of g_ij in floating point.
//
//
// EXCISION
// --------
// The exact slope dt_KS/dr = 2M/(r - r_-) is used for r >= M, the default excision
// radius. Deeper inside, where the metric is only evaluated in excised cells,
//   dt_KS/dr = (2M/R_+) s^2 (4 - 3s),   s = (r - r_-)/R_+,   r_- < r < M,
//   dt_KS/dr = 0,                                         r <= r_-,
// which matches dt_KS/dr and its r-derivative at both joins. For r <= r_- the
// metric is the CKS one, with its own small-radius regularization.
//
//
// DERIVATIVES
// -----------
// d_k q_i comes from evaluating q_i with the Dual numbers of
// cartesian_harmonic.hpp seeded at the CKS position (MakeDualKSPosition()). With
// d_k gKS from the CKS kernel, the product rule gives
//   d_k g_00 = d_k gKS_tt
//   d_k g_0i = d_k gKS_ti + q_i (d_k gKS_tt) + (d_k q_i) gKS_tt
//   d_k g_ij = d_k gKS_ij + q_i (d_k gKS_tj) + q_j (d_k gKS_ti)
//              + q_i q_j (d_k gKS_tt) + (d_k q_i) g_0j + (d_k q_j) g_0i,
// where the last two terms use the pulled-back g_0i.
//
//
// USAGE
// -----
// Selected with -DHARMONIC_SLICED_KS=ON (see cartesian_ks.hpp). Since sqrt(-g)
// = 1 and the spatial coordinates are CKS, SqrtMinusDetMetric(),
// BoyerLindquistRadius() and the Minkowski metric are those of CKS. Conserved
// variables depend on the chart, so restart only from files of the same chart.

#include <math.h>

#include "athena.hpp"
#include "coordinates/symmetric_sums.hpp"

// Uses namespaces cartesian_ks and cartesian_harmonic, defined or included in
// cartesian_ks.hpp before it includes this file.
#ifndef COORDINATES_CARTESIAN_KS_HPP_
#error "include coordinates/cartesian_ks.hpp instead of harmonic_sliced_ks.hpp"
#endif

namespace harmonic_sliced_ks {

// default excision radius r = M (Boyer-Lindquist)
constexpr Real kExcisionRadius = 1.0;

//----------------------------------------------------------------------------------------
//! \fn void KSTimeGradient
//! \brief q_i = (dt_KS/dr) d_i r at CKS x^i with Boyer-Lindquist radius r > r_-, for
//! T = Real, or T = Dual with inputs seeded by MakeDualKSPosition() to also get
//! d_k q_i = q_i.d[k]. Notation as in the file header.
//!
//! Variables and the symbols they hold:
//!   x_ks[i]                x^i (CKS spatial coordinates)
//!   mass, R_plus           M, R_+
//!   r_BL, r_minus_rminus   r, r - r_-
//!   s_blend                s
//!   dtKS_dr                dt_KS/dr
//!   drBL_dx[i]             d_i r
//!   dtKS_dx[i]             q_i

template <typename T>
KOKKOS_INLINE_FUNCTION void
KSTimeGradient(const T x_ks[3], const T &r_BL, const Real a,
               const Real R_plus, T dtKS_dx[3]) {
  const Real mass = 1.0;
  const T r_minus_rminus = (r_BL - mass) + R_plus; // r - r_-

  T dtKS_dr;
  if (cartesian_harmonic::Value(r_BL) >= mass) {
    // exact harmonic slope 2M/(r - r_-)
    dtKS_dr = (2.0 * mass) / r_minus_rminus;
  } else {
    // Normalize the radial distance from the inner horizon by R_+ = M - r_-.
    // s = 0 at r = r_- and s = 1 at the default excision radius r = M.
    const T s_blend = r_minus_rminus / R_plus;
    // The cubic matches dt_KS/dr and its r-derivative to zero at r_- and to
    // their harmonic values at M.
    dtKS_dr = (2.0 * mass / R_plus) * SQR(s_blend) * (4.0 - 3.0 * s_blend);
  }

  T drBL_dx[3];
  cartesian_harmonic::SpheroidalRadiusGradient(x_ks[0], x_ks[1], x_ks[2], r_BL,
                                               a, drBL_dx);

  for (int i = 0; i < 3; ++i) {
    dtKS_dx[i] = dtKS_dr * drBL_dx[i];
  }
}

//----------------------------------------------------------------------------------------
//! \fn bool KSTimeDerivatives
//! \brief spatial part q_i = d_i t_KS of the time Jacobian at CKS x^i (at fixed
//! T), and if d2tKS_dx2 is given, its derivatives d_k q_i. Notation as in the
//! file header. Returns false for r <= r_-, where dt_KS/dr = 0 and the CKS
//! metric is used unchanged.
//!
//! d_k q_i = d_k d_i t_KS is symmetric in k and i.

KOKKOS_INLINE_FUNCTION
bool KSTimeDerivatives(const Real x_ks[3], const Real a, Real dtKS_dx[3],
                       Real d2tKS_dx2[][3] = nullptr) {
  const Real mass = 1.0;                        // M
  const Real R_plus = sqrt(SQR(mass) - SQR(a)); // R_+ = M - r_- = r_+ - M
  const Real r_BL = cartesian_ks::Radius(x_ks[0], x_ks[1], x_ks[2], a); // r
  if ((r_BL - mass) + R_plus <= 0.0) { // r <= r_-
    return false;
  }

  KSTimeGradient(x_ks, r_BL, a, R_plus, dtKS_dx);

  if (d2tKS_dx2 != nullptr) {
    // d_k q_i: the same q_i with Duals whose gradients are d/dx^k
    using cartesian_harmonic::Dual;
    Dual x_ks_dual[3], r_BL_dual, dtKS_dx_dual[3];
    cartesian_harmonic::MakeDualKSPosition(x_ks[0], x_ks[1], x_ks[2], r_BL, a,
                                           x_ks_dual, r_BL_dual);
    KSTimeGradient(x_ks_dual, r_BL_dual, a, R_plus, dtKS_dx_dual);
    for (int k = 0; k < 3; ++k) {
      for (int i = 0; i < 3; ++i) {
        d2tKS_dx2[k][i] = dtKS_dx_dual[i].d[k];
      }
    }
  }
  return true;
}

//----------------------------------------------------------------------------------------
//! \fn void ComputeMetricAndInverse
//! \brief lower and upper metric at CKS (x,y,z): the CKS metric, pulled back
//! in place with the time Jacobian (see the file header).
//!
//! Variables and the symbols they hold:
//!   dtKS_dx[i]    q_i
//!   gupper_0i[i]  g^0i (new value, before it is stored)

KOKKOS_INLINE_FUNCTION
void ComputeMetricAndInverse(Real x, Real y, Real z, bool minkowski, Real a,
                             Real glower[][4], Real gupper[][4]) {
  // CKS metric gKS
  cartesian_ks::ComputeMetricAndInverse(x, y, z, minkowski, a, glower, gupper);
  const Real x_ks[3] = {x, y, z};
  Real dtKS_dx[3];
  if (minkowski || !KSTimeDerivatives(x_ks, a, dtKS_dx)) {
    return;
  }

  // lower metric. g_ij uses gKS_ti, so the spatial block is updated first:
  //   g_ij = gKS_ij + q_i gKS_tj + q_j gKS_ti + q_i q_j gKS_tt
  // The terms are grouped so that the expression is bitwise symmetric in i and j, as
  // the rotation symmetry about z requires (see symmetric_sums.hpp).
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      glower[i + 1][j + 1] += (dtKS_dx[i] * glower[0][j + 1] +
                               dtKS_dx[j] * glower[0][i + 1]) +
                              (dtKS_dx[i] * dtKS_dx[j]) * glower[0][0];
      glower[j + 1][i + 1] = glower[i + 1][j + 1];
    }
  }
  //   g_0i = gKS_ti + q_i gKS_tt
  for (int i = 0; i < 3; ++i) {
    glower[0][i + 1] += dtKS_dx[i] * glower[0][0];
    glower[i + 1][0] = glower[0][i + 1];
  }

  // upper metric (g^ij = gKS^ij unchanged). g^00 uses gKS^ti, so it is formed
  // before gupper[0][i+1] is overwritten:
  //   g^0i = gKS^ti - q_j gKS^ji
  //   g^00 = gKS^tt - q_i (gKS^ti + g^0i)
  // Sums over spatial indices add the x and y terms first (see symmetric_sums.hpp).
  Real gupper_0i[3];
  for (int i = 0; i < 3; ++i) {
    gupper_0i[i] = gupper[0][i + 1] - SpatialSum(dtKS_dx[0] * gupper[1][i + 1],
                                                 dtKS_dx[1] * gupper[2][i + 1],
                                                 dtKS_dx[2] * gupper[3][i + 1]);
  }
  gupper[0][0] -= SpatialSum(dtKS_dx[0] * (gupper[0][1] + gupper_0i[0]),
                             dtKS_dx[1] * (gupper[0][2] + gupper_0i[1]),
                             dtKS_dx[2] * (gupper[0][3] + gupper_0i[2]));
  for (int i = 0; i < 3; ++i) {
    gupper[0][i + 1] = gupper_0i[i];
    gupper[i + 1][0] = gupper_0i[i];
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ComputeMetricDerivatives
//! \brief spatial derivatives of the lower metric g_AB at CKS (x,y,z), taken
//! at fixed T:
//!   dg_dx1[A][B] = d_x g_AB,   dg_dx2[A][B] = d_y g_AB,   dg_dx3[A][B] = d_z g_AB.
//! The arrays are first filled with the CKS derivatives d_k gKS, then updated
//! in place to d_k g_AB with the product rule (see DERIVATIVES in the file
//! header).
//!
//! Variables and the symbols they hold:
//!   dtKS_dx[i]        q_i
//!   d2tKS_dx2[k][i]   d_k q_i
//!   glower_ks         gKS_{mu nu}
//!   glower_0i[i]      g_0i (pulled back)
//!   dg_dx[k]          d_k g_AB (dg_dx1, dg_dx2, dg_dx3)

KOKKOS_INLINE_FUNCTION
void ComputeMetricDerivatives(Real x, Real y, Real z, bool minkowski, Real a,
                              Real dg_dx1[][4], Real dg_dx2[][4],
                              Real dg_dx3[][4]) {
  // CKS derivatives d_k gKS
  cartesian_ks::ComputeMetricDerivatives(x, y, z, minkowski, a, dg_dx1, dg_dx2,
                                         dg_dx3);
  const Real x_ks[3] = {x, y, z};
  Real dtKS_dx[3], d2tKS_dx2[3][3];
  if (minkowski || !KSTimeDerivatives(x_ks, a, dtKS_dx, d2tKS_dx2)) {
    return;
  }

  // CKS metric, and the pulled-back g_0i = gKS_ti + q_i gKS_tt that multiplies
  // d_k q_i in d_k g_ij
  Real glower_ks[4][4], gupper_ks[4][4];
  cartesian_ks::ComputeMetricAndInverse(x, y, z, false, a, glower_ks,
                                        gupper_ks);
  Real glower_0i[3];
  for (int i = 0; i < 3; ++i) {
    glower_0i[i] = glower_ks[0][i + 1] + dtKS_dx[i] * glower_ks[0][0];
  }

  Real(*dg_dx[3])[4] = {dg_dx1, dg_dx2, dg_dx3};
  for (int k = 0; k < 3; ++k) {
    auto dg = dg_dx[k];
    // d_k g_ij uses d_k gKS_ti, so the spatial block is updated first. The terms
    // are grouped so that the expression is bitwise symmetric in i and j.
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        dg[i + 1][j + 1] +=
            ((dtKS_dx[i] * dg[0][j + 1] + dtKS_dx[j] * dg[0][i + 1]) +
             (dtKS_dx[i] * dtKS_dx[j]) * dg[0][0]) +
            (d2tKS_dx2[k][i] * glower_0i[j] + d2tKS_dx2[k][j] * glower_0i[i]);
        dg[j + 1][i + 1] = dg[i + 1][j + 1];
      }
    }
    //   d_k g_0i = d_k gKS_ti + q_i (d_k gKS_tt) + (d_k q_i) gKS_tt
    for (int i = 0; i < 3; ++i) {
      dg[0][i + 1] += dtKS_dx[i] * dg[0][0] + d2tKS_dx2[k][i] * glower_ks[0][0];
      dg[i + 1][0] = dg[0][i + 1];
    }
  }
  return;
}

} // namespace harmonic_sliced_ks

#endif // COORDINATES_HARMONIC_SLICED_KS_HPP_
