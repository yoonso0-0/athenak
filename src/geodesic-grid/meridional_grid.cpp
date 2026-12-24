//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file meridional_grid.cpp
//! \brief Uniform polar-angle quadrature and interpolation on a meridional half-circle.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "coordinates/cell_locations.hpp"
#include "coordinates/coordinates.hpp"
#include "mesh/mesh.hpp"
#include "meridional_grid.hpp"

MeridionalGrid::MeridionalGrid(MeshBlockPack *ppack, int ntheta, Real rad, int nintp) :
    radius(rad), nangles(ntheta),
    ninterp(nintp == -1 ? 2*ppack->pmesh->mb_indcs.ng : nintp) {
  const auto &indcs = ppack->pmesh->mb_indcs;
  if (!ppack->pcoord->axisymmetric || ppack->pmesh->adaptive || !(radius > 0.0) ||
      nangles < 2 || ninterp < 1 || ninterp > 2*indcs.ng+1) {
    std::cerr << "### FATAL ERROR: MeridionalGrid requires a fixed axisymmetric mesh, "
              << "positive radius, ntheta >= 2 and 1 <= ninterp <= 2*nghost+1."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  interp_coord = HostArray2D<Real>("arc_coord",nangles,2);
  solid_angles = HostArray1D<Real>("arc_solid_angles",nangles);
  indices = DualArray2D<int>("arc_indices",nangles,3);
  weights = DualArray3D<Real>("arc_weights",nangles,ninterp,2);

  const Real dtheta = M_PI/nangles;
  const Real offset = (ninterp % 2 == 0) ? -0.5 : 0.0;
  const auto &mesh = ppack->pmesh->mesh_size;
  const auto &size = ppack->pmb->mb_size;
  for (int n=0; n<nangles; ++n) {
    // Use reflected pairs for exact x1 parity, including the central node for odd N.
    const int mirror = nangles-1-n;
    const Real theta = (std::min(n,mirror)+0.5)*dtheta;
    const Real x = (n == mirror) ? 0.0 : (n < mirror ? radius : -radius)*std::cos(theta);
    const Real r = radius*std::sin(theta);
    interp_coord(n,0) = x;
    interp_coord(n,1) = r;
    // 2*pi*(cos(theta_lo)-cos(theta_hi)), stable even at the poles.
    solid_angles(n) = 4.0*M_PI*std::sin(theta)*std::sin(0.5*dtheta);

    // Cache the two 1D Lagrange stencils. Half-open block bounds give a
    // unique owner even on the equator or at a static refinement interface.
    indices.h_view(n,0) = -1;
    for (int m=0; m<ppack->nmb_thispack; ++m) {
      const auto &b = size.h_view(m);
      if (x < b.x1min || x > b.x1max || (x == b.x1max && x != mesh.x1max) ||
          r < b.x2min || r > b.x2max || (r == b.x2max && r != mesh.x2max)) continue;
      indices.h_view(n,0) = m;
      const Real lo[] = {b.x1min, b.x2min};
      const Real hi[] = {b.x1max, b.x2max};
      const Real dx[] = {b.dx1, b.dx2};
      const int nx[] = {indcs.nx1, indcs.nx2};
      for (int d=0; d<2; ++d) {
        const Real pos = interp_coord(n,d);
        const int center = static_cast<int>(std::floor((pos-(lo[d]+offset*dx[d]))/dx[d]));
        const int start = std::min(center,nx[d]-ninterp%2) - ninterp/2;
        indices.h_view(n,d+1) = start + (d == 0 ? indcs.is : indcs.js);
        for (int i=0; i<ninterp; ++i) {
          const Real xi = CellCenterX(start+i,nx[d],lo[d],hi[d]);
          Real w = 1.0;
          for (int j=0; j<ninterp; ++j) {
            if (j == i) continue;
            const Real xj = CellCenterX(start+j,nx[d],lo[d],hi[d]);
            w *= (pos-xj)/(xi-xj);
          }
          weights.h_view(n,i,d) = w;
        }
      }
      break;
    }
  }
  indices.modify<HostMemSpace>();
  indices.sync<DevExeSpace>();
  weights.modify<HostMemSpace>();
  weights.sync<DevExeSpace>();
}

void MeridionalGrid::InterpolateToArc(int nvars, const DvceArray5D<Real> &val) {
  if (interp_vals.extent_int(1) != nvars) {
    interp_vals = DualArray2D<Real>("arc_vals",nangles,nvars);
  }
  const auto idx = indices.d_view;
  const auto w = weights.d_view;
  auto out = interp_vals.d_view;
  const int width = ninterp;
  par_for("int2arc",DevExeSpace(),0,nangles-1,0,nvars-1,
  KOKKOS_LAMBDA(int n, int v) {
    const int m = idx(n,0);
    Real sum = 0.0;
    if (m >= 0) {
      for (int i=0; i<width; ++i) {
        for (int j=0; j<width; ++j) {
          sum += w(n,i,0)*w(n,j,1)*val(m,v,0,idx(n,2)+j,idx(n,1)+i);
        }
      }
    }
    out(n,v) = sum;  // zero on other ranks, summed by the history writer
  });
  interp_vals.modify<DevExeSpace>();
  interp_vals.sync<HostMemSpace>();
}
