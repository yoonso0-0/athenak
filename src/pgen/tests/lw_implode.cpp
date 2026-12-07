//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file lw_implode.cpp
//  \brief Problem generator for square implosion problem
//
// REFERENCE: R. Liska & B. Wendroff, SIAM J. Sci. Comput., 25, 995 (2003)
//========================================================================================
#include <iostream> // cout

#include "athena.hpp"
#include "parameter_input.hpp"
#include "coordinates/cell_locations.hpp"
#include "mesh/mesh.hpp"
#include "eos/eos.hpp"
#include "hydro/hydro.hpp"
#include "mhd/mhd.hpp"
#include "pgen/pgen.hpp"

//----------------------------------------------------------------------------------------
//! \fn void MeshBlock::LWImplode_()
//  \brief Problem Generator for LW Implosion test (Hydro, or MHD in a uniform field)

void ProblemGenerator::LWImplode(ParameterInput *pin, const bool restart) {
  if (restart) return;

  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  if (pmbp->phydro == nullptr && pmbp->pmhd == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "LW Implosion test can only be run in Hydro or MHD, but no <hydro> or "
              << "<mhd> block in input file" << std::endl;
    exit(EXIT_FAILURE);
  }
  const bool is_mhd = (pmbp->pmhd != nullptr);
  Real d_in = pin->GetReal("problem","d_in");
  Real p_in = pin->GetReal("problem","p_in");

  Real d_out = pin->GetReal("problem","d_out");
  Real p_out = pin->GetReal("problem","p_out");

  // Optional test mode: replace the diagonal implosion with a spherical jump centered
  // at the origin.  This supplies genuinely reflection-symmetric, nonuniform data for
  // full-domain versus symmetry-reduced sphere-mask regression tests in both 2D and 3D.
  Real radial_jump_radius =
      pin->GetOrAddReal("problem", "radial_jump_radius", -1.0);

  // Optional test hook: replace only a sphere about the origin while leaving its
  // exterior unchanged. Sphere-mask tests use this to verify that mirror BCs are
  // independent of the disposable state inside the mask.
  Real sphere_override_radius =
      pin->GetOrAddReal("problem", "sphere_override_radius", -1.0);
  Real sphere_override_dens =
      pin->GetOrAddReal("problem", "sphere_override_dens", d_in);
  Real sphere_override_pres =
      pin->GetOrAddReal("problem", "sphere_override_pres", p_in);

  // With MHD, a uniform magnetic field (b0_x1, b0_x2, b0_x3) threads the domain
  Real b0_x1 = pin->GetOrAddReal("problem", "b0_x1", 0.0);
  Real b0_x2 = pin->GetOrAddReal("problem", "b0_x2", 0.0);
  Real b0_x3 = pin->GetOrAddReal("problem", "b0_x3", 0.0);

  // capture variables for kernel
  Real gm1 = (is_mhd ? pmbp->pmhd->peos->eos_data.gamma
                     : pmbp->phydro->peos->eos_data.gamma) - 1.0;
  auto &indcs = pmy_mesh_->mb_indcs;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  int nscalars = is_mhd ? pmbp->pmhd->nscalars : pmbp->phydro->nscalars;
  int nhydro = is_mhd ? pmbp->pmhd->nmhd : pmbp->phydro->nhydro;
  auto &u0 = is_mhd ? pmbp->pmhd->u0 : pmbp->phydro->u0;
  Real e_mag = is_mhd ? 0.5*(b0_x1*b0_x1 + b0_x2*b0_x2 + b0_x3*b0_x3) : 0.0;
  auto &size = pmbp->pmb->mb_size;
  Real x2min_mesh = pmy_mesh_->mesh_size.x2min;
  Real x2max_mesh = pmy_mesh_->mesh_size.x2max;
  bool three_d = pmy_mesh_->three_d;


  // Set initial conditions
  par_for("pgen_lw_implode", DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,is,ie,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // to make ICs symmetric, set y0 to be in between cell center and face
    Real y0 = 0.5*(x2max_mesh + x2min_mesh) + 0.25*(size.d_view(m).dx2);

    u0(m,IM1,k,j,i) = 0.0;
    u0(m,IM2,k,j,i) = 0.0;
    u0(m,IM3,k,j,i) = 0.0;

    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    int nx1 = indcs.nx1;
    Real x1v = CellCenterX(i-is, nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    int nx2 = indcs.nx2;
    Real x2v = CellCenterX(j-js, nx2, x2min, x2max);

    Real x3v = three_d ? CellCenterX(k-ks, indcs.nx3, size.d_view(m).x3min,
                                     size.d_view(m).x3max) : 0.0;
    Real r2 = x1v*x1v + x2v*x2v + x3v*x3v;

    bool use_outer_state;
    if (radial_jump_radius > 0.0) {
      use_outer_state = r2 > radial_jump_radius*radial_jump_radius;
    } else {
      use_outer_state = x2v > (y0 - x1v);
    }
    if (use_outer_state) {
      u0(m,IDN,k,j,i) = d_out;
      u0(m,IEN,k,j,i) = p_out/gm1;
      if (nscalars > 0) u0(m,nhydro,k,j,i) = 0.0;
    } else {
      u0(m,IDN,k,j,i) = d_in;
      u0(m,IEN,k,j,i) = p_in/gm1;
      if (nscalars > 0) u0(m,nhydro,k,j,i) = d_in;
    }
    if (sphere_override_radius > 0.0 &&
        r2 < sphere_override_radius*sphere_override_radius) {
      u0(m,IDN,k,j,i) = sphere_override_dens;
      u0(m,IEN,k,j,i) = sphere_override_pres/gm1;
      if (nscalars > 0) u0(m,nhydro,k,j,i) = sphere_override_dens;
    }
    u0(m,IEN,k,j,i) += e_mag;
  });

  if (is_mhd) {
    auto &b0 = pmbp->pmhd->b0;
    par_for("pgen_lw_implode_b", DevExeSpace(),0,(pmbp->nmb_thispack-1),ks,ke,js,je,
            is,ie, KOKKOS_LAMBDA(int m, int k, int j, int i) {
      b0.x1f(m,k,j,i) = b0_x1;
      b0.x2f(m,k,j,i) = b0_x2;
      b0.x3f(m,k,j,i) = b0_x3;
      if (i == ie) b0.x1f(m,k,j,i+1) = b0_x1;
      if (j == je) b0.x2f(m,k,j+1,i) = b0_x2;
      if (k == ke) b0.x3f(m,k+1,j,i) = b0_x3;
    });
  }

  return;
}
