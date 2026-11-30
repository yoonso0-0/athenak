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
//!
//! COORDINATES
//! -----------
//! Let r and theta be the Boyer-Lindquist radius and polar angle, phi_in the
//! ingoing-Kerr azimuth, and t_KS the Kerr-Schild time. The Cartesian
//! Kerr-Schild (CKS) spatial coordinates are
//!   x + iy = (r + ia) e^{i phi_in} sin(theta),   z = r cos(theta),
//! and r is the positive root of
//!   r^4 - (x^2+y^2+z^2-a^2) r^2 - a^2 z^2 = 0.
//! The chart used here keeps x^i and replaces t_KS by the harmonic time T of
//! cartesian_harmonic.hpp:
//!   t_KS = T + S(r),   S(r) = 2M ln((r - r_-)/(2M)),
//!   D = sqrt(M^2 - a^2),   r_- = M - D,   r_+ = M + D,
//! with r_- the inner and r_+ the event horizon. At r = r_+ the logarithm has
//! argument D/M, so the map is regular there for |a| < M. See also Eqs. (6.3)
//! and (6.7) of Zhang et al. (2012, arXiv:1208.3034).
//!
//! NOTATION
//! --------
//! x_KS^A = (t_KS, x^i) are CKS coordinates and X^mu = (T, x^i) the chart used
//! here. A, B label CKS spacetime indices and mu, nu harmonic-sliced ones; both
//! charts share the spatial indices i, j, k (time index written 0 or t).
//! Spatial indices run over 1..3 in formulas and 0..2 in code. d_k is the
//! partial derivative with respect to x^k on the indicated time slice. gKS is
//! the CKS metric of cartesian_ks_metric.hpp. It is stationary, so its spatial
//! derivatives at fixed t_KS are also those at fixed T and the same x^i.
//!
//! METRIC
//! ------
//! Let f = dS/dr and q_i = d_i t_KS = f d_i r (at fixed T). The Jacobian
//! J^A_mu = dx_KS^A/dX^mu follows from dt_KS = dT + q_i dx^i: it is the
//! identity except for J^t_i = q_i, and its inverse has -q_i there instead.
//! Both have determinant one, so det(g) = det(gKS) = -1 and sqrt(-g) = 1.
//!
//! The pullback g_{mu nu} = J^A_mu J^B_nu gKS_{AB} gives
//!   g_00 = gKS_tt
//!   g_0i = gKS_ti + q_i gKS_tt
//!   g_ij = gKS_ij + q_i gKS_tj + q_j gKS_ti + q_i q_j gKS_tt,
//! and the inverse Jacobian applied to gKS^{AB} gives (summed over j)
//!   g^ij = gKS^ij
//!   g^0i = gKS^ti - q_j gKS^ji
//!   g^00 = gKS^tt - q_i (gKS^ti + g^0i).
//!
//! With Sigma = r^2 + (a z/r)^2, the CKS inverse projected onto dr gives
//! gKS^tr = 2Mr/Sigma and gKS^rr = (r - r_+)(r - r_-)/Sigma. Inserting
//! f = 2M/(r - r_-) into g^00 = gKS^tt - 2f gKS^tr + f^2 gKS^rr gives
//!   g^00 = -1 - 2Mr/Sigma - 4M^2 (r + r_+)/[Sigma (r - r_-)],
//! which is negative for r > r_-, so the constant-T slices are spacelike.
//! Near extremality q_i grows large near the horizon, and cancellation can
//! spoil the positive definiteness of g_ij in floating point.
//!
//! EXCISION
//! --------
//! The exact slope f = 2M/(r - r_-) is used for r >= M, the default excision
//! radius. Deeper inside, where the metric is only evaluated in excised cells,
//!   f = (2M/D) s^2 (4 - 3s),   s = (r - r_-)/D,   r_- < r < M,
//!   f = 0,                                         r <= r_-.
//! The polynomial matches f and df/dr at both ends, so the Jacobian and its
//! spatial derivatives are continuous at the joins. For r <= r_- the Jacobian
//! is the identity and the metric is the CKS one, with its own small-radius
//! regularization.
//!
//! DERIVATIVES
//! -----------
//! Implicit differentiation of the quartic for r gives
//!   d_i r = N_i/Sigma,   N_i = r x^i + delta_{i3} a^2 z/r,
//! and Sigma = 2r^2 - (x^2+y^2+z^2) + a^2 gives d_k Sigma = 4r d_k r - 2x^k.
//! Differentiating N_i and q_i (see TimeShiftGradient()),
//!   d_k N_i   = d_k r (x^i - delta_{i3} a^2 z/r^2)
//!               + delta_{ik} (r + delta_{i3} a^2/r)
//!   d_k d_i r = (d_k N_i - d_i r d_k Sigma)/Sigma
//!   d_k q_i   = (df/dr) d_k r d_i r + f d_k d_i r.
//! The product rule applied to the pullback, with d_k gKS from the CKS kernel
//! (see ComputeMetricDerivatives()), gives
//!   d_k g_00 = d_k gKS_tt
//!   d_k g_0i = d_k gKS_ti + q_i d_k gKS_tt + (d_k q_i) gKS_tt
//!   d_k g_ij = d_k gKS_ij + q_i d_k gKS_tj + q_j d_k gKS_ti
//!              + q_i q_j d_k gKS_tt + (d_k q_i) g_0j + (d_k q_j) g_0i,
//! where the last two terms use the pulled-back g_0i.
//!
//! USAGE
//! -----
//! When compiled with -DHARMONIC_SLICED_KS=ON, ComputeMetricAndInverse()
//! and ComputeMetricDerivatives() in cartesian_ks.hpp forward to the functions
//! here, for fixed-background GR hydro and MHD. The spin input is a/M. Since
//! sqrt(-g) = 1 and the spatial coordinates are CKS, SqrtMinusDetMetric() and
//! BoyerLindquistRadius() are those of CKS. The Minkowski path uses the flat
//! CKS metric. Conserved variables depend on the chart, so restart only from
//! files written with the same chart.

#include <math.h>

#include "athena.hpp"
#include "coordinates/cartesian_ks_metric.hpp"

namespace harmonic_sliced_ks {

// default excision radius r = M (Boyer-Lindquist)
constexpr Real kExcisionRadius = 1.0;

//----------------------------------------------------------------------------------------
//! \fn bool TimeShiftGradient
//! \brief spatial part q_i = d_i t_KS of the time Jacobian at CKS x^i (at fixed
//! T), and if hess_tks is given, its derivatives d_k q_i. Notation as in the
//! file header. Returns false for r <= r_-, where f = 0 and the CKS metric is
//! used unchanged.
//!
//! q_i is the gradient of t_KS - T = S(r), so d_k q_i is the Hessian of S(r),
//! which is symmetric in k and i.
//!
//! Variables and the symbols they hold:
//!   x_ks[i]            x^i (CKS spatial coordinates)
//!   mass, half_gap     M, D
//!   r_bl, r_from_inner r, r - r_-
//!   s_blend            s
//!   dtks_dr, d2tks_dr2 f, df/dr
//!   sigma, grad_sigma  Sigma, d_k Sigma
//!   grad_r_bl[i]       d_i r
//!   grad_num           d_k N_i
//!   hess_r_bl          d_k d_i r
//!   grad_tks[i]        q_i
//!   hess_tks[k][i]     d_k q_i

KOKKOS_INLINE_FUNCTION
bool TimeShiftGradient(const Real x_ks[3], const Real a, Real grad_tks[3],
                       Real hess_tks[][3] = nullptr) {
  const Real mass = 1.0;                    // M
  const Real half_gap = sqrt(1.0 - SQR(a)); // D = M - r_-
  const Real r_bl = cartesian_ks::Radius(x_ks[0], x_ks[1], x_ks[2], a); // r
  const Real r_from_inner = (r_bl - mass) + half_gap; // r - r_-
  if (r_from_inner <= 0.0) {
    return false;
  }

  // f = dS/dr and df/dr
  Real dtks_dr, d2tks_dr2;
  if (r_bl >= mass) {
    // exact harmonic slope f = 2M/(r - r_-), df/dr = -2M/(r - r_-)^2
    dtks_dr = 2.0 / r_from_inner;
    d2tks_dr2 = -0.5 * SQR(dtks_dr);
  } else {
    // f = (2M/D) s^2 (4 - 3s) for r_- < r < M: joins the harmonic slope at
    // r = M (s = 1) and zero at r = r_- (s = 0), with matching df/dr at both
    const Real s_blend = r_from_inner / half_gap;
    dtks_dr = 2.0 * SQR(s_blend) * (4.0 - 3.0 * s_blend) / half_gap;
    d2tks_dr2 = 2.0 * s_blend * (8.0 - 9.0 * s_blend) / SQR(half_gap);
  }

  // grad_r_bl[i] = d_i r = N_i/Sigma, from implicit differentiation of
  // r^4 - (x^2+y^2+z^2-a^2) r^2 - a^2 z^2 = 0
  const Real sigma = SQR(r_bl) + SQR(a * x_ks[2] / r_bl);
  const Real grad_r_bl[3] = {r_bl * x_ks[0] / sigma, r_bl * x_ks[1] / sigma,
                             (r_bl + SQR(a) / r_bl) * x_ks[2] / sigma};

  // q_i = f d_i r
  for (int i = 0; i < 3; ++i) {
    grad_tks[i] = dtks_dr * grad_r_bl[i];
  }

  if (hess_tks != nullptr) {
    for (int k = 0; k < 3; ++k) {
      // d_k Sigma = 4r d_k r - 2x^k
      const Real grad_sigma = 4.0 * r_bl * grad_r_bl[k] - 2.0 * x_ks[k];
      for (int i = 0; i < 3; ++i) {
        // d_k N_i = (dN_i/dr) d_k r + dN_i/dx^k, the partial derivatives of
        // N_i(r, x) at fixed x and at fixed r
        const Real dnum_dr =
            x_ks[i] - ((i == 2) ? SQR(a / r_bl) * x_ks[2] : 0.0);
        const Real dnum_dx =
            (i == k) ? r_bl + ((i == 2) ? SQR(a) / r_bl : 0.0) : 0.0;
        const Real grad_num = grad_r_bl[k] * dnum_dr + dnum_dx;
        // d_k d_i r = (d_k N_i - d_i r d_k Sigma)/Sigma
        const Real hess_r_bl = (grad_num - grad_r_bl[i] * grad_sigma) / sigma;
        // d_k q_i = (df/dr) d_k r d_i r + f d_k d_i r
        hess_tks[k][i] =
            d2tks_dr2 * grad_r_bl[k] * grad_r_bl[i] + dtks_dr * hess_r_bl;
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
//!   grad_tks[i]   q_i
//!   gupper_0i     g^0i (new value, before it is stored)

KOKKOS_INLINE_FUNCTION
void ComputeMetricAndInverse(Real x, Real y, Real z, bool minkowski, Real a,
                             Real glower[][4], Real gupper[][4]) {
  // CKS metric gKS
  cartesian_ks::ComputeMetricAndInverse(x, y, z, minkowski, a, glower, gupper);
  const Real x_ks[3] = {x, y, z};
  Real grad_tks[3];
  if (minkowski || !TimeShiftGradient(x_ks, a, grad_tks)) {
    return;
  }

  // lower metric. g_ij uses gKS_ti, so the spatial block is updated first:
  //   g_ij = gKS_ij + q_i gKS_tj + q_j gKS_ti + q_i q_j gKS_tt
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      glower[i + 1][j + 1] += grad_tks[i] * glower[0][j + 1] +
                              grad_tks[j] * glower[0][i + 1] +
                              grad_tks[i] * grad_tks[j] * glower[0][0];
      glower[j + 1][i + 1] = glower[i + 1][j + 1];
    }
  }
  //   g_0i = gKS_ti + q_i gKS_tt
  for (int i = 0; i < 3; ++i) {
    glower[0][i + 1] += grad_tks[i] * glower[0][0];
    glower[i + 1][0] = glower[0][i + 1];
  }

  // upper metric (g^ij = gKS^ij unchanged). The contribution of q_i to g^00
  // uses gKS^ti, so it is added before gupper[0][i+1] is overwritten:
  //   g^0i = gKS^ti - q_j gKS^ji
  //   g^00 = gKS^tt - q_i (gKS^ti + g^0i)
  for (int i = 0; i < 3; ++i) {
    Real gupper_0i = gupper[0][i + 1];
    for (int j = 0; j < 3; ++j) {
      gupper_0i -= grad_tks[j] * gupper[j + 1][i + 1];
    }
    gupper[0][0] -= grad_tks[i] * (gupper[0][i + 1] + gupper_0i);
    gupper[0][i + 1] = gupper_0i;
    gupper[i + 1][0] = gupper_0i;
  }
  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ComputeMetricDerivatives
//! \brief partial derivatives of the lower metric at fixed T,
//! dg_dx1[mu][nu] = d_x g_{mu nu}, dg_dx2 = d_y g, dg_dx3 = d_z g: the CKS
//! derivatives, with the product rule of the pullback applied in place (see
//! the file header).
//!
//! Variables and the symbols they hold:
//!   grad_tks[i]       q_i
//!   hess_tks[k][i]    d_k q_i
//!   glower_ks         gKS_{AB}
//!   glower_0i[i]      g_0i (pulled back)
//!   dg_dx[k]          d_k g_{mu nu} (dg_dx1, dg_dx2, dg_dx3)

KOKKOS_INLINE_FUNCTION
void ComputeMetricDerivatives(Real x, Real y, Real z, bool minkowski, Real a,
                              Real dg_dx1[][4], Real dg_dx2[][4],
                              Real dg_dx3[][4]) {
  // CKS derivatives d_k gKS
  cartesian_ks::ComputeMetricDerivatives(x, y, z, minkowski, a, dg_dx1, dg_dx2,
                                         dg_dx3);
  const Real x_ks[3] = {x, y, z};
  Real grad_tks[3], hess_tks[3][3];
  if (minkowski || !TimeShiftGradient(x_ks, a, grad_tks, hess_tks)) {
    return;
  }

  // CKS metric, and the pulled-back g_0i = gKS_ti + q_i gKS_tt that multiplies
  // d_k q_i in d_k g_ij
  Real glower_ks[4][4], gupper_ks[4][4];
  cartesian_ks::ComputeMetricAndInverse(x, y, z, false, a, glower_ks,
                                        gupper_ks);
  Real glower_0i[3];
  for (int i = 0; i < 3; ++i) {
    glower_0i[i] = glower_ks[0][i + 1] + grad_tks[i] * glower_ks[0][0];
  }

  Real(*dg_dx[3])[4] = {dg_dx1, dg_dx2, dg_dx3};
  for (int k = 0; k < 3; ++k) {
    auto dg = dg_dx[k];
    // d_k g_ij uses d_k gKS_ti, so the spatial block is updated first
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        dg[i + 1][j + 1] +=
            grad_tks[i] * dg[0][j + 1] + grad_tks[j] * dg[0][i + 1] +
            grad_tks[i] * grad_tks[j] * dg[0][0] +
            hess_tks[k][i] * glower_0i[j] + hess_tks[k][j] * glower_0i[i];
        dg[j + 1][i + 1] = dg[i + 1][j + 1];
      }
    }
    //   d_k g_0i = d_k gKS_ti + q_i d_k gKS_tt + (d_k q_i) gKS_tt
    for (int i = 0; i < 3; ++i) {
      dg[0][i + 1] += grad_tks[i] * dg[0][0] + hess_tks[k][i] * glower_ks[0][0];
      dg[i + 1][0] = dg[0][i + 1];
    }
  }
  return;
}

} // namespace harmonic_sliced_ks

#endif // COORDINATES_HARMONIC_SLICED_KS_HPP_
