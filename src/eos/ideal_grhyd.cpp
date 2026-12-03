//========================================================================================
// Athena++ (Kokkos version) astrophysical MHD code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file ideal_grhyd.cpp
//! \brief derived class that implements ideal gas EOS in general relativistic hydro
//! Uses the same algorithm as implemented for SR hydro.
//! Supports an opt-in LTE gas and photon EOS.

#include <float.h>

#include <cstdlib>
#include <iostream>

#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "hydro/hydro.hpp"
#include "eos.hpp"
#include "eos/ideal_c2p_hyd.hpp"
#include "eos/lte_c2p_hyd.hpp"

#include "coordinates/coordinates.hpp"
#include "coordinates/cartesian_ks.hpp"
#include "coordinates/cell_locations.hpp"
#include "units/units.hpp"

//----------------------------------------------------------------------------------------
// ctor: also calls EOS base class constructor

IdealGRHydro::IdealGRHydro(MeshBlockPack *pp, ParameterInput *pin) :
    EquationOfState("hydro", pp, pin) {
  eos_data.is_ideal = true;
  eos_data.gamma = pin->GetReal("hydro","gamma");
  eos_data.iso_cs = 0.0;
  eos_data.gamma_max = pin->GetOrAddReal("hydro","gamma_max",(FLT_MAX));  // gamma ceiling
}

void IdealGRHydro::EnableLTEGasRadiation(ParameterInput *pin) {
  // The LTE C2P has no entropy floor; reject one instead of silently ignoring it.
  // The base EOS initializes sfloor to FLT_MIN when no floor is requested.
  if (eos_data.sfloor > FLT_MIN) {
    std::cerr << "### FATAL ERROR: <hydro>/sfloor is unsupported with lte_gas_rad."
              << std::endl;
    std::exit(EXIT_FAILURE);
  }

  // a_rad in code units: energy density / theta^4, theta = k_B T/(mu m_u c^2), with
  // density in units of <problem>/density_scale. The collision generator uses the
  // same density scale and mu. Do the cgs conversion in double precision.
  using units::Units;
  const double density = pin->GetReal("problem", "density_scale");
  const double mu = pin->GetOrAddReal("problem", "mu", 0.6);
  const double c2 = SQR(static_cast<double>(Units::speed_of_light_cgs));
  const double t_unit = mu*Units::atomic_mass_unit_cgs*c2/Units::k_boltzmann_cgs;
  eos_data.arad = Units::rad_constant_cgs*SQR(SQR(t_unit))/(density*c2);
  eos_data.is_lte_gas_rad = true;
  eos_data.is_ideal = false;
}

//----------------------------------------------------------------------------------------
//! \fn void ConsToPrim()
//! \brief Converts conserved into primitive variables in GR hydro.
//! Operates over range of cells given in argument list.

void IdealGRHydro::ConsToPrim(DvceArray5D<Real> &cons, DvceArray5D<Real> &prim,
                              const bool only_testfloors,
                              const int il, const int iu, const int jl, const int ju,
                              const int kl, const int ku) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &js = indcs.js, &ks = indcs.ks;
  auto &size = pmy_pack->pmb->mb_size;
  int &nhyd  = pmy_pack->phydro->nhydro;
  int &nscal = pmy_pack->phydro->nscalars;
  int &nmb = pmy_pack->nmb_thispack;
  auto &fofc_ = pmy_pack->phydro->fofc;
  auto eos = eos_data;
  Real gm1 = eos_data.gamma - 1.0;
  // Blended dual energy: the FOFC predictor (only_testfloors) carries no scalars
  const bool de_on = eos.de_scalar >= 0 && !only_testfloors;
  const bool de_write = de_on && eos.de_last_stage;
  const bool count_de = de_write && cons.data() == pmy_pack->phydro->u0.data();
  const int scalar = nhyd + eos.de_scalar;

  auto &flat = pmy_pack->pcoord->coord_data.is_minkowski;
  auto &spin = pmy_pack->pcoord->coord_data.bh_spin;
  auto &use_excise = pmy_pack->pcoord->coord_data.bh_excise;
  auto &excision_floor_ = pmy_pack->pcoord->excision_floor;
  auto &excision_flux_ = pmy_pack->pcoord->excision_flux;
  auto &dexcise_ = pmy_pack->pcoord->coord_data.dexcise;
  auto &pexcise_ = pmy_pack->pcoord->coord_data.pexcise;
  const Real lte_eexcise = use_excise && eos.is_lte_gas_rad
      ? lte::InternalEnergyFromPressure(eos, dexcise_, pexcise_) : 0.0;

  const int ni   = (iu - il + 1);
  const int nji  = (ju - jl + 1)*ni;
  const int nkji = (ku - kl + 1)*nji;
  const int nmkji = nmb*nkji;

  int nfloord_=0, nfloore_=0, nceilv_=0, nfail_=0, maxit_=0;
  int nblend_=0, nrescue_=0;
  Kokkos::parallel_reduce("grhyd_c2p",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, int &sumd, int &sume, int &sumv, int &sumf, int &max_it,
                int &sum_blend, int &sum_rescue) {
    int m = (idx)/nkji;
    int k = (idx - m*nkji)/nji;
    int j = (idx - m*nkji - k*nji)/ni;
    int i = (idx - m*nkji - k*nji - j*ni) + il;
    j += jl;
    k += kl;

    // load single state conserved variables
    HydCons1D u;
    u.d  = cons(m,IDN,k,j,i);
    u.mx = cons(m,IM1,k,j,i);
    u.my = cons(m,IM2,k,j,i);
    u.mz = cons(m,IM3,k,j,i);
    u.e  = cons(m,IEN,k,j,i);

    // Extract components of metric
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, flat, spin, glower, gupper);

    HydPrim1D w;
    bool dfloor_used=false, efloor_used=false;
    bool vceiling_used=false, c2p_failure=false;
    int iter_used=0;
    bool blended=false, rescued=false;
    Real tau = 0.0;  // normal-frame energy minus rest mass, for the blend ratio

    // Only execute cons2prim if outside excised region
    bool excised = false;
    if (use_excise) {
      if (excision_floor_(m,k,j,i)) {
        w.d = dexcise_;
        w.vx = 0.0;
        w.vy = 0.0;
        w.vz = 0.0;
        w.e = eos.is_lte_gas_rad ? lte_eexcise : pexcise_/gm1;
        excised = true;
      }
      if (only_testfloors) {
        if (excision_flux_(m,k,j,i)) {
          excised = true;
        }
      }
    }

    if (!(excised)) {
      if (eos.is_lte_gas_rad) {
        lte::SingleC2P_GRHyd(u, glower, gupper, eos, w,
                            dfloor_used, efloor_used, c2p_failure, iter_used, &tau);
      } else {
        // calculate SR conserved quantities
        HydCons1D u_sr;
        Real s2;
        TransformToSRHyd(u,glower,gupper,s2,u_sr);
        tau = u_sr.e;

        // call c2p function
        // (inline function in ideal_c2p_hyd.hpp file)
        SingleC2P_IdealSRHyd(u_sr, eos, s2, w,
                             dfloor_used, efloor_used, c2p_failure, iter_used);
      }

      // Blended dual energy: e = f e_cons + (1-f) e_aux, with e_aux from the passive
      // entropy at the energy inversion's density, and f = 1 for r = e_cons/tau >=
      // blend_x0, 0 for r <= blend_xoff, else sin^n(pi (r - blend_xoff)/(2 (blend_x0
      // - blend_xoff))), continuous at both ends. A failed energy inversion is
      // recovered from (D, S_i, entropy) instead.
      if (de_on && u.d > 0.0) {
        const Real entropy = cons(m,scalar,k,j,i)/u.d;
        if (lte::ValidEntropy(eos, entropy)) {
          if (c2p_failure) {
            HydPrim1D w_s;
            bool dfloor_s = false, efloor_s = false;
            int iter_s = 0;
            if (lte::RecoverFromEntropy(u, glower, gupper, eos, entropy, w_s,
                                        dfloor_s, efloor_s, iter_s)) {
              w = w_s;
              dfloor_used = dfloor_s;
              efloor_used = efloor_s;
              c2p_failure = false;
              rescued = true;
            }
            iter_used = (iter_s > iter_used) ? iter_s : iter_used;
          } else {
            Real f_blend = 0.0;
            if (tau > 0.0) {
              const Real ratio = w.e/tau;
              if (ratio >= eos.de_blend_x0) {
                f_blend = 1.0;
              } else if (ratio <= eos.de_blend_xoff) {
                f_blend = 0.0;  // deep cold: pure entropy branch
              } else {
                const Real s = sin((0.5*M_PI)*(ratio - eos.de_blend_xoff)
                                   /(eos.de_blend_x0 - eos.de_blend_xoff));
                f_blend = 1.0;
                for (int p=0; p<eos.de_blend_n; ++p) f_blend *= s;
              }
            }
            if (f_blend < 1.0) {
              const Real e_aux = lte::EnergyFromEntropy(eos, w.d, entropy);
              Real e = f_blend*w.e + (1.0 - f_blend)*e_aux;
              if (Kokkos::isfinite(e)) {
                const Real emin = eos.is_lte_gas_rad
                    ? lte::InternalEnergyFloor(eos, w.d)
                    : fmax(eos.IdealEintFloor(w.d), eos.sfloor*pow(w.d, eos.gamma)/gm1);
                efloor_used = e < emin;
                w.e = fmax(e, emin);
                blended = true;
              }
            }
          }
        }
      }

      // apply velocity ceiling if necessary
      Real tmp = glower[1][1]*SQR(w.vx)
               + glower[2][2]*SQR(w.vy)
               + glower[3][3]*SQR(w.vz)
               + 2.0*glower[1][2]*w.vx*w.vy + 2.0*glower[1][3]*w.vx*w.vz
               + 2.0*glower[2][3]*w.vy*w.vz;
      Real lor = sqrt(1.0+tmp);
      if (lor > eos.gamma_max) {
        vceiling_used = true;
        Real factor = sqrt((SQR(eos.gamma_max)-1.0)/(SQR(lor)-1.0));
        w.vx *= factor;
        w.vy *= factor;
        w.vz *= factor;
      }
    }

    // set FOFC flag and quit loop if this function called only to check floors
    if (only_testfloors) {
      // Dual energy: an energy floor in the predictor is not a FOFC trigger where the
      // stage-start entropy scalar is valid, since the blend falls back on it there.
      if (eos.de_scalar >= 0 &&
          lte::ValidEntropy(eos, prim(m,nhyd+eos.de_scalar,k,j,i))) efloor_used = false;
      if (dfloor_used || efloor_used || vceiling_used || c2p_failure) {
        fofc_(m,k,j,i) = true;
        sumd++;  // use dfloor as counter for when either is true
      }
    } else {
      if (count_de && i >= is && i <= indcs.ie && j >= js && j <= indcs.je &&
          k >= ks && k <= indcs.ke) {
        if (blended) {sum_blend++;}
        if (rescued) {sum_rescue++;}
      }
      if (dfloor_used) {sumd++;}
      if (efloor_used) {sume++;}
      if (vceiling_used) {sumv++;}
      if (c2p_failure) {sumf++;}
      max_it = (iter_used > max_it) ? iter_used : max_it;

      // store primitive state in 3D array
      prim(m,IDN,k,j,i) = w.d;
      prim(m,IVX,k,j,i) = w.vx;
      prim(m,IVY,k,j,i) = w.vy;
      prim(m,IVZ,k,j,i) = w.vz;
      prim(m,IEN,k,j,i) = w.e;

      // reset conserved variables if floor, ceiling, failure, or excision encountered,
      // and at the last stage of a step where dual energy changed the state
      if (dfloor_used || efloor_used || vceiling_used || c2p_failure || excised ||
          (de_write && (blended || rescued))) {
        if (eos.is_lte_gas_rad) {
          lte::SingleP2C_GRHyd(glower, gupper, w, eos, u);
        } else {
          SingleP2C_IdealGRHyd(glower, gupper, w, eos.gamma, u);
        }
        cons(m,IDN,k,j,i) = u.d;
        cons(m,IM1,k,j,i) = u.mx;
        cons(m,IM2,k,j,i) = u.my;
        cons(m,IM3,k,j,i) = u.mz;
        cons(m,IEN,k,j,i) = u.e;
      }

      // Dual energy resets the entropy scalar to the state at the last stage of a
      // step, and at any stage where the carried scalar is invalid
      if (de_on && (de_write || !lte::ValidEntropy(eos, cons(m,scalar,k,j,i)/u.d))) {
        cons(m,scalar,k,j,i) = u.d*lte::EntropyScalar(eos, w.d, w.e);
      }

      // convert scalars (if any)
      for (int n=nhyd; n<(nhyd+nscal); ++n) {
        prim(m,n,k,j,i) = cons(m,n,k,j,i)/u.d;
      }
    }
  }, Kokkos::Sum<int>(nfloord_), Kokkos::Sum<int>(nfloore_), Kokkos::Sum<int>(nceilv_),
     Kokkos::Sum<int>(nfail_), Kokkos::Max<int>(maxit_), Kokkos::Sum<int>(nblend_),
     Kokkos::Sum<int>(nrescue_));

  // store appropriate counters
  if (only_testfloors) {
    pmy_pack->pmesh->ecounter.nfofc += nfloord_;
  } else {
    pmy_pack->pmesh->ecounter.neos_dfloor += nfloord_;
    pmy_pack->pmesh->ecounter.neos_efloor += nfloore_;
    pmy_pack->pmesh->ecounter.neos_vceil  += nceilv_;
    pmy_pack->pmesh->ecounter.neos_fail   += nfail_;
    pmy_pack->pmesh->ecounter.maxit_c2p = maxit_;
    pmy_pack->pmesh->ecounter.nde_blend += nblend_;
    pmy_pack->pmesh->ecounter.nde_rescue += nrescue_;
  }

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void PrimToCons()
//! \brief Converts primitive into conserved variables for GR hydrodynamics.  Operates
//! over range of cells given in argument list.

void IdealGRHydro::PrimToCons(const DvceArray5D<Real> &prim, DvceArray5D<Real> &cons,
                              const int il, const int iu, const int jl, const int ju,
                              const int kl, const int ku) {
  auto &indcs = pmy_pack->pmesh->mb_indcs;
  int &is = indcs.is, &js = indcs.js, &ks = indcs.ks;
  auto &size = pmy_pack->pmb->mb_size;
  auto &flat = pmy_pack->pcoord->coord_data.is_minkowski;
  auto &spin = pmy_pack->pcoord->coord_data.bh_spin;
  int &nhyd  = pmy_pack->phydro->nhydro;
  int &nscal = pmy_pack->phydro->nscalars;
  int &nmb = pmy_pack->nmb_thispack;
  auto eos = eos_data;
  Real gamma = eos.gamma;

  par_for("grhyd_p2c", DevExeSpace(), 0, (nmb-1), kl, ku, jl, ju, il, iu,
  KOKKOS_LAMBDA(int m, int k, int j, int i) {
    // Extract components of metric
    Real &x1min = size.d_view(m).x1min;
    Real &x1max = size.d_view(m).x1max;
    Real x1v = CellCenterX(i-is, indcs.nx1, x1min, x1max);

    Real &x2min = size.d_view(m).x2min;
    Real &x2max = size.d_view(m).x2max;
    Real x2v = CellCenterX(j-js, indcs.nx2, x2min, x2max);

    Real &x3min = size.d_view(m).x3min;
    Real &x3max = size.d_view(m).x3max;
    Real x3v = CellCenterX(k-ks, indcs.nx3, x3min, x3max);

    Real glower[4][4], gupper[4][4];
    ComputeMetricAndInverse(x1v, x2v, x3v, flat, spin, glower, gupper);

    // Load single state of primitive variables
    HydPrim1D w;
    w.d  = prim(m,IDN,k,j,i);
    w.vx = prim(m,IVX,k,j,i);
    w.vy = prim(m,IVY,k,j,i);
    w.vz = prim(m,IVZ,k,j,i);
    w.e  = prim(m,IEN,k,j,i);

    // call p2c function
    HydCons1D u;
    if (eos.is_lte_gas_rad) {
      lte::SingleP2C_GRHyd(glower, gupper, w, eos, u);
    } else {
      SingleP2C_IdealGRHyd(glower, gupper, w, gamma, u);
    }

    // Set conserved quantities
    cons(m,IDN,k,j,i) = u.d;
    cons(m,IM1,k,j,i) = u.mx;
    cons(m,IM2,k,j,i) = u.my;
    cons(m,IM3,k,j,i) = u.mz;
    cons(m,IEN,k,j,i) = u.e;

    // convert scalars (if any)
    for (int n=nhyd; n<(nhyd+nscal); ++n) {
      cons(m,n,k,j,i) = u.d*prim(m,n,k,j,i);
    }
  });

  return;
}
