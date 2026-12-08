//========================================================================================
// AthenaK astrophysical fluid dynamics and numerical relativity code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file hydro_update.cpp
//! \brief Performs explicit update of Hydro conserved variables (u0) for each stage of
//! the SSP RK integrators (e.g. RK1, RK2, RK3) implemented in AthenaK, using weighted
//! average and partial time step update of flux divergence. Source terms are added in
//! the HydroSrcTerms() function.

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "driver/driver.hpp"
#include "eos/eos.hpp"
#include "hydro.hpp"
#include "hydrostatic.hpp"

namespace hydro {
//----------------------------------------------------------------------------------------
//! \fn  void Hydro::Update
//  \brief Explicit RK update including flux divergence terms

TaskStatus Hydro::RKUpdate(Driver *pdriver, int stage) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int is = indcs.is, ie = indcs.ie;
  int js = indcs.js, je = indcs.je;
  int ks = indcs.ks, ke = indcs.ke;
  bool &multi_d = pmy_pack->pmesh->multi_d;
  bool &three_d = pmy_pack->pmesh->three_d;

  Real &gam0 = pdriver->gam0[stage-1];
  Real &gam1 = pdriver->gam1[stage-1];
  Real beta_dt = (pdriver->beta[stage-1])*(pmy_pack->pmesh->dt);
  int nmb1 = pmy_pack->nmb_thispack - 1;
  int nvar = nhydro + nscalars;
  auto u0_ = u0;
  auto u1_ = u1;
  const auto w0_ = w0;
  auto flx1 = uflx.x1f;
  auto flx2 = uflx.x2f;
  auto flx3 = uflx.x3f;
  const auto flux = uflx;
  const auto reference = hydrostatic;
  const bool well_balanced = reference.cell.data() != nullptr;
  auto &mbsize = pmy_pack->pmb->mb_size;
  const auto mesh_size = pmy_pack->pmesh->mesh_size;

  // Update conserved variables to the intermediate step, using the weights and fractional
  // time step of this stage. Each cell is independent and divf is a local scalar, so no
  // scratch arrays or thread teams are needed: par_for runs one thread per cell on GPUs,
  // and a vectorizable loop over i in each row on CPUs (see athena.hpp).
  par_for("h_update",DevExeSpace(),0,nmb1,0,nvar-1,ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(const int m, const int n, const int k, const int j, const int i) {
    // Use the same uniform spacings on both sides of every MeshBlock interface.
    const auto &size = well_balanced ? mesh_size : mbsize.d_view(m);

    // compute dF1/dx1
    Real divf = (flx1(m,n,k,j,i+1) - flx1(m,n,k,j,i))/size.dx1;

    // Add dF2/dx2
    // Fluxes must be summed in pairs to symmetrize round-off error in each dir
    if (multi_d) {
      divf += (flx2(m,n,k,j+1,i) - flx2(m,n,k,j,i))/size.dx2;
    }

    // Add dF3/dx3
    // Fluxes must be summed in pairs to symmetrize round-off error in each dir
    if (three_d) {
      divf += (flx3(m,n,k+1,j,i) - flx3(m,n,k,j,i))/size.dx3;
    }

    if (well_balanced) {
      const Real source = HydrostaticSource(reference, flux, size, w0_, n, m, k, j, i);
      u0_(m,n,k,j,i) = HydrostaticStage(u1_(m,n,k,j,i), u0_(m,n,k,j,i), gam0,
                                       beta_dt, divf, source);
    } else {
      u0_(m,n,k,j,i) = gam0*u0_(m,n,k,j,i) + gam1*u1_(m,n,k,j,i) - beta_dt*divf;
    }
  });
  return TaskStatus::complete;
}
} // namespace hydro
