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
#include <string>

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

  const std::string inversion =
      pin->GetOrAddString("hydro", "lte_temperature_inversion", "halley");
  if (inversion == "analytic") {
    eos_data.lte_temperature_inversion = LTETemperatureInversion::analytic;
  } else if (inversion == "taylor_halley") {
    eos_data.lte_temperature_inversion = LTETemperatureInversion::taylor_halley;
  } else if (inversion == "halley") {
    eos_data.lte_temperature_inversion = LTETemperatureInversion::halley;
  } else {
    std::cerr << "### FATAL ERROR: <hydro>/lte_temperature_inversion must be "
              << "'halley', 'analytic', or 'taylor_halley', got '" << inversion << "'."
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
  auto flag = pmy_pack->phydro->de_eneq;
  // dual energy only on full MeshBlock arrays (not, e.g., coarse buffers)
  const bool de_grid = eos.de_scalar >= 0 && flag.extent(1) == cons.extent(2) &&
                       flag.extent(2) == cons.extent(3) &&
                       flag.extent(3) == cons.extent(4);
  const bool count_de = de_grid && cons.data() == pmy_pack->phydro->u0.data();
  const int scalar = nhyd + eos.de_scalar;
  // The stage recovery of u0 into w0 (Hydro::c2p_keep_prims): a cell neither
  // inversion solves keeps its last primitives, and every rewrite of U in an
  // owned cell is booked in the ledger.
  const bool main_state = !only_testfloors &&
      cons.data() == pmy_pack->phydro->u0.data() &&
      prim.data() == pmy_pack->phydro->w0.data();
  const bool keep_prims = main_state && pmy_pack->phydro->c2p_keep_prims;
  const bool book = main_state;
  const Real ledger_weight = pmy_pack->phydro->c2p_ledger_weight;
  Real gm1 = eos_data.gamma - 1.0;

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
  int nenergy = 0, nfallback = 0;
  Real ledger_e = 0.0, ledger_d = 0.0, ledger_de = 0.0;
  Kokkos::parallel_reduce("grhyd_c2p",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
  KOKKOS_LAMBDA(const int &idx, int &sumd, int &sume, int &sumv, int &sumf, int &max_it,
                int &sum_energy, int &sum_fallback, Real &sum_le, Real &sum_ld,
                Real &sum_lde) {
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
    // the energy root's events where the entropy fallback replaced it
    bool fallback=false, fallback_fail=false, fallback_dfloor=false;
    bool fallback_efloor=false;
    int iter_used=0;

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

    bool from_entropy = false;
    Real entropy = 0.0;
    const bool have_scalar = de_grid && !only_testfloors && !excised && u.d > 0.0;
    if (have_scalar) entropy = cons(m,scalar,k,j,i)/u.d;
    const bool valid_entropy = have_scalar && lte::ValidEntropy(eos, entropy);
    if (valid_entropy && !flag(m,k,j,i)) {
      from_entropy = lte::RecoverFromEntropy(u, glower, gupper, eos, entropy, w,
                                             dfloor_used, efloor_used, iter_used);
      // Where e is not a small part of the normal-frame energy tau, the energy
      // equation is accurate and conserves energy, so use it instead.
      if (from_entropy && eos.de_eta > 0.0) {
        const Real alpha = sqrt(-1.0/gupper[0][0]);
        const Real tau = lte::GREnergyOffset(u, gupper, alpha) - u.e;
        if (w.e > eos.de_eta*tau) {
          from_entropy = false;
          dfloor_used = false;
          efloor_used = false;
        }
      }
    }
    if (!excised) {
      // The entropy fallback's tests of the energy root (de_fallback, LTE path):
      // a root with no significant digit of eps, and KORAL's zero-floor verdict
      // where a floor acted.
      const bool fallback_tests = valid_entropy && eos.de_fallback;
      bool eps_unresolved = false, floor_hot_failed = false;
      if (!from_entropy && eos.is_lte_gas_rad) {
        lte::SingleC2P_GRHyd(u, glower, gupper, eos, w,
                            dfloor_used, efloor_used, c2p_failure, iter_used,
                            fallback_tests ? &eps_unresolved : nullptr,
                            fallback_tests ? &floor_hot_failed : nullptr);
      } else if (!from_entropy) {
        // calculate SR conserved quantities
        HydCons1D u_sr;
        Real s2;
        TransformToSRHyd(u,glower,gupper,s2,u_sr);

        // call c2p function
        // (inline function in ideal_c2p_hyd.hpp file)
        SingleC2P_IdealSRHyd(u_sr, eos, s2, w,
                             dfloor_used, efloor_used, c2p_failure, iter_used);
      }

      // Fallback (de_fallback), KORAL's sequence after U2P_HOT as in
      // athenak-transients: the energy root has failed if the inversion failed or
      // is not finite, or, where a floor acted, if the cell's own state inverted
      // with every floor at zero fails (lte::HotInversionFails). There, and where
      // the root holds no significant digit of eps, the primitives come from the
      // carried scalar (RecoverFromEntropy) under the ordinary floors. The cell then
      // keeps its scalar, and the energy root's events still count. Where the
      // entropy root fails too, a failed energy root is a failure (the cell keeps
      // its last primitives, below) and a root that only lacks digits stays.
      if (!from_entropy && fallback_tests) {
        const bool hot_failed = c2p_failure || floor_hot_failed ||
            !(Kokkos::isfinite(w.d) && Kokkos::isfinite(w.e) &&
              Kokkos::isfinite(w.vx) && Kokkos::isfinite(w.vy) &&
              Kokkos::isfinite(w.vz));
        if (hot_failed || eps_unresolved) {
          HydPrim1D ws;
          bool dfloor_s = false, efloor_s = false;
          int iter_s = 0;
          if (lte::RecoverFromEntropy(u, glower, gupper, eos, entropy, ws,
                                      dfloor_s, efloor_s, iter_s)) {
            fallback = true;
            fallback_fail = c2p_failure;
            fallback_dfloor = dfloor_used && !c2p_failure;
            fallback_efloor = efloor_used && !c2p_failure;
            w = ws;
            dfloor_used = dfloor_s;
            efloor_used = efloor_s;
            c2p_failure = false;
            from_entropy = true;
          } else if (hot_failed && !c2p_failure) {
            w.d = eos.dfloor;
            w.vx = 0.0;
            w.vy = 0.0;
            w.vz = 0.0;
            w.e = eos.is_lte_gas_rad ? lte::InternalEnergyFloor(eos, eos.dfloor) :
                eos.IdealEintFloor(eos.dfloor);
            c2p_failure = true;
          }
          iter_used = (iter_s > iter_used) ? iter_s : iter_used;
        }
      }

      // A cell neither inversion solves keeps the primitives it last published
      // (KORAL's no-fixup branch, as in athenak-transients), under the floors, and
      // U is rebuilt from them below; the failure still counts. Only in the stage
      // recovery of u0 into w0, and only where w0 holds a gas state.
      if (c2p_failure && keep_prims) {
        const Real rho_p = prim(m,IDN,k,j,i);
        const Real e_p = prim(m,IEN,k,j,i);
        const Real vx_p = prim(m,IVX,k,j,i);
        const Real vy_p = prim(m,IVY,k,j,i);
        const Real vz_p = prim(m,IVZ,k,j,i);
        if (Kokkos::isfinite(rho_p) && rho_p > 0.0 && Kokkos::isfinite(e_p) &&
            e_p > 0.0 && Kokkos::isfinite(vx_p) && Kokkos::isfinite(vy_p) &&
            Kokkos::isfinite(vz_p)) {
          w.d = fmax(rho_p, eos.dfloor);
          dfloor_used = rho_p < eos.dfloor;
          w.vx = vx_p;
          w.vy = vy_p;
          w.vz = vz_p;
          const Real emin = eos.is_lte_gas_rad ? lte::InternalEnergyFloor(eos, w.d) :
              fmax(eos.IdealEintFloor(w.d),
                   eos.sfloor*pow(w.d, eos.gamma)/(eos.gamma - 1.0));
          efloor_used = e_p < emin;
          w.e = fmax(e_p, emin);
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
      // The FOFC predictor contains only hydro variables. Use the stage-start
      // primitive scalar to check eligibility without indexing utest's scalar slot.
      if (de_grid && !flag(m,k,j,i) && u.d > 0.0 &&
          lte::ValidEntropy(eos, prim(m,scalar,k,j,i))) efloor_used = false;
      if (dfloor_used || efloor_used || vceiling_used || c2p_failure) {
        fofc_(m,k,j,i) = true;
      }
      // use dfloor as counter for flagged cells, including those the FOFC
      // predictor's drained-cell test flagged before this call
      if (fofc_(m,k,j,i)) sumd++;
    } else {
      const bool owned = i >= is && i <= indcs.ie && j >= js && j <= indcs.je &&
                         k >= ks && k <= indcs.ke;
      if (count_de && !excised && !from_entropy && owned) ++sum_energy;
      if (fallback && owned) ++sum_fallback;
      if (dfloor_used || fallback_dfloor) {sumd++;}
      if (efloor_used || fallback_efloor) {sume++;}
      if (vceiling_used) {sumv++;}
      if (c2p_failure || fallback_fail) {sumf++;}
      max_it = (iter_used > max_it) ? iter_used : max_it;

      // store primitive state in 3D array
      prim(m,IDN,k,j,i) = w.d;
      prim(m,IVX,k,j,i) = w.vx;
      prim(m,IVY,k,j,i) = w.vy;
      prim(m,IVZ,k,j,i) = w.vz;
      prim(m,IEN,k,j,i) = w.e;

      // Ledger (athenak-transients' floor ledger): every rewrite of U in an owned
      // cell of the stage recovery, volume-integrated and weighted by this stage's
      // share of the completed step. Rebuilds after a floor, ceiling, failure,
      // excision or the entropy fallback book their change of E and D; the energy
      // rewrite of an ordinary entropy-recovered cell is booked separately.
      const Real wvol = (book && owned) ? ledger_weight*size.d_view(m).dx1*
          size.d_view(m).dx2*size.d_view(m).dx3 : 0.0;

      // reset conserved variables if floor, ceiling, failure, or excision encountered
      if (dfloor_used || efloor_used || vceiling_used || c2p_failure || excised) {
        const HydCons1D u_in = u;
        if (eos.is_lte_gas_rad) {
          lte::SingleP2C_GRHyd(glower, gupper, w, eos, u);
        } else {
          SingleP2C_IdealGRHyd(glower, gupper, w, eos.gamma, u);
        }
        sum_le += wvol*(u.e - u_in.e);
        sum_ld += wvol*(u.d - u_in.d);
        cons(m,IDN,k,j,i) = u.d;
        cons(m,IM1,k,j,i) = u.mx;
        cons(m,IM2,k,j,i) = u.my;
        cons(m,IM3,k,j,i) = u.mz;
        cons(m,IEN,k,j,i) = u.e;
      } else if (from_entropy) {
        HydCons1D recovered;
        lte::SingleP2C_GRHyd(glower, gupper, w, eos, recovered);
        if (fallback) {
          sum_le += wvol*(recovered.e - u.e);
        } else {
          sum_lde += wvol*(recovered.e - u.e);
        }
        cons(m,IEN,k,j,i) = recovered.e;
      }

      // The energy equation resets the adiabat, but only at the last stage of a
      // step: an earlier stage's e = E - E_kin misses the kinetic energy of that
      // stage's velocity change, an error that cancels only over the whole step.
      // Entropy cells keep the adiabat even where a floor binds, so floors raise
      // the pressure without adding entropy; a failed energy inversion keeps a
      // valid scalar.
      if (de_grid) {
        if (!from_entropy && !(c2p_failure && valid_entropy) &&
            (eos.de_last_stage || !valid_entropy)) {
          entropy = lte::EntropyScalar(eos, w.d, w.e);
        }
        cons(m,scalar,k,j,i) = u.d * entropy;
      }

      // convert scalars (if any)
      for (int n=nhyd; n<(nhyd+nscal); ++n) {
        prim(m,n,k,j,i) = cons(m,n,k,j,i)/u.d;
      }
    }
  }, Kokkos::Sum<int>(nfloord_), Kokkos::Sum<int>(nfloore_), Kokkos::Sum<int>(nceilv_),
     Kokkos::Sum<int>(nfail_), Kokkos::Max<int>(maxit_), Kokkos::Sum<int>(nenergy),
     Kokkos::Sum<int>(nfallback), Kokkos::Sum<Real>(ledger_e),
     Kokkos::Sum<Real>(ledger_d), Kokkos::Sum<Real>(ledger_de));

  // store appropriate counters
  if (only_testfloors) {
    pmy_pack->pmesh->ecounter.nfofc += nfloord_;
  } else {
    pmy_pack->pmesh->ecounter.neos_dfloor += nfloord_;
    pmy_pack->pmesh->ecounter.neos_efloor += nfloore_;
    pmy_pack->pmesh->ecounter.neos_vceil  += nceilv_;
    pmy_pack->pmesh->ecounter.neos_fail   += nfail_;
    pmy_pack->pmesh->ecounter.nde_energy += nenergy;
    pmy_pack->pmesh->ecounter.nde_fallback += nfallback;
    pmy_pack->pmesh->ecounter.maxit_c2p = maxit_;
    if (book) {
      pmy_pack->pmesh->ecounter.eos_floor_energy += ledger_e;
      pmy_pack->pmesh->ecounter.eos_floor_mass += ledger_d;
      pmy_pack->pmesh->ecounter.de_energy_change += ledger_de;
    }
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
