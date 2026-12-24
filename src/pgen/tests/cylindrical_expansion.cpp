//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cylindrical_expansion.cpp
//! \brief Smooth homologous expansion or contraction of a uniform cylinder.
//! For b = 1 + rate*t > 0, rho = 1/b^2 and v_R = rate*R/b until signals
//! from the outer boundary arrive. Initialize exact annular conserved means.

#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "coordinates/axisymmetric.hpp"
#include "coordinates/coordinates.hpp"
#include "hydro/hydro.hpp"
#include "parameter_input.hpp"
#include "pgen/pgen.hpp"

void ProblemGenerator::CylindricalExpansion(ParameterInput *pin, const bool restart) {
  auto *pack = pmy_mesh_->pmb_pack;
  auto *hyd = pack->phydro;
  if (hyd == nullptr || !pack->pcoord->axisymmetric) {
    std::cerr << "cylindrical_expansion requires axisymmetric hydro." << std::endl;
    std::exit(EXIT_FAILURE);
  }
  if (restart) return;

  const Real rate = pin->GetOrAddReal("problem", "expansion_rate", 1.0);
  const auto &eos = hyd->peos->eos_data;
  const bool ideal = eos.is_ideal;
  const Real eint = ideal ? 1.0/(eos.gamma*(eos.gamma-1.0)) : 0.0;
  const int nvars = hyd->nhydro + hyd->nscalars;
  const auto &indcs = pmy_mesh_->mb_indcs;
  const int js = indcs.js;
  auto size = pack->pmb->mb_size.d_view;
  auto u = hyd->u0;
  par_for("cylindrical_expansion", DevExeSpace(), 0, pack->nmb_thispack-1,
    js, indcs.je, indcs.is, indcs.ie,
    KOKKOS_LAMBDA(int m, int j, int i) {
      const Real dr = size(m).dx2;
      const Real r = size(m).x2min + (j-js+0.5)*dr;
      for (int n=0; n<nvars; ++n) u(m,n,0,j,i) = 0.0;
      u(m,IDN,0,j,i) = 1.0;
      u(m,IM2,0,j,i) = rate*axisymmetric::Centroid(r, dr);
      // The annular mean of R^2 is r^2 + dr^2/4.
      if (ideal) u(m,IEN,0,j,i) = eint + 0.5*SQR(rate)*(SQR(r) + 0.25*SQR(dr));
    });
}
