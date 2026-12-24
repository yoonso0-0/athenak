#ifndef GEODESIC_GRID_MERIDIONAL_GRID_HPP_
#define GEODESIC_GRID_MERIDIONAL_GRID_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file meridional_grid.hpp
//! \brief Surface quadrature on an axisymmetric (x1,R) mesh.

#include "athena.hpp"

class MeshBlockPack;

// A half-circle of constant mesh radius. Node n lies at polar angle
// (n+1/2)*pi/nangles from +x1 and represents a full ring about x1.
class MeridionalGrid {
 public:
  MeridionalGrid(MeshBlockPack *ppack, int ntheta, Real rad, int nintp = -1);

  const Real radius;
  const int nangles;
  const int ninterp;
  HostArray2D<Real> interp_coord;  // (x1,R) at each midpoint
  HostArray1D<Real> solid_angles;  // full ring weights, sum to 4*pi
  DualArray2D<Real> interp_vals;   // (angle, variable)

  void InterpolateToArc(int nvars, const DvceArray5D<Real> &val);

 private:
  DualArray2D<int> indices;  // local block and first i,j in the stencil
  DualArray3D<Real> weights;
};

#endif  // GEODESIC_GRID_MERIDIONAL_GRID_HPP_
