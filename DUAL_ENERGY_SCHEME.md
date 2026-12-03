# Shock-flagged entropy scheme (dual energy) for the collision-debris runs

## Implementation on the LTE branch

Enable `<problem>/dual_energy = true` and `<hydro>/nscalars = 1` (or larger) in a 3D `collision_debris` run with four or more ghost cells. Scalar 0 is the live adiabat. The example input files include both settings. The default is the conservative energy update.

For an ideal gas or an LTE mixture with $\gamma_g=4/3$, the scalar is $K=p_{\rm tot}/\rho^{\gamma_g}$. For the general trapped LTE mixture it is the combined specific entropy in units of the gas constant, using unit reference temperature and density in code units,

$$
\sigma=\frac{\ln T}{\gamma_g-1}-\ln\rho+\frac{4a_{\rm rad}T^3}{3\rho}.
$$

Finite negative and zero values are valid for $\sigma$. The photon term assumes comoving blackbody radiation at the gas temperature and negligible diffusion. [Johnson (2009)](https://doi.org/10.1088/0004-637X/693/2/1637)

- In smooth cells, the solver obtains $T(\rho,\sigma)$ and solves $z h=|S|/D$ in the normal frame, where $z=Wv$, $h=1+(e+p)/\rho$, and $\rho=D_{\rm normal}/W$. It then writes the GR energy consistent with these primitives. Mass and momentum retain their conservative updates whenever floors and the velocity ceiling are inactive.
- A compressing cell with a relative **total pressure** jump exceeding `de_delta` (default 0.1), whose density gradient does not point against its temperature gradient, flags itself and its face neighbours for conservative recovery. `de_gradient = temperature` (default), `pressure` or `none` selects the gradient test (below). A successful energy recovery refreshes the scalar from the resulting state. An invalid scalar or unsuccessful entropy solve also selects conservative recovery.
- The FOFC predictor uses the last shock mask and the stage-start scalar to decide whether an energy-floor event alone marks a cell: in an entropy cell it does not. On each corrected face, the flux of scalar 0 is the corrected mass flux times the upwind cell’s scalar.
- The LTE branch uses its pressure and temperature floors. A binding floor in smooth flow can leave the carried entropy below the entropy of the floored primitive state. On a fresh start the first conversion uses conservative energy throughout. A restart keeps the carried scalar: the first conversion uses it everywhere (see the changes section below).
- The event log appends `de_energy` when enabled. It counts active, unexcised cells recovered from conservative energy in full-state updates, including fallbacks. Boundary scratch conversions are excluded.

Run the double-precision regression with `python3 tst/collision_debris_dual_energy.py /path/to/athena`. Pass `--baseline /path/to/original/athena` for the scheme-off comparison. Build each executable with `-DPROBLEM=hydro/collision_debris`. Each run uses one rank on a $128\times4\times4$ mesh; `--jobs` (default 4) sets how many runs execute concurrently. The suite takes about 17 s on an Apple M-series laptop.

### Changes after the comparison with athenak-transients

These follow the review of [athenak-transients](https://github.com/HongxuanJiang/athenak-transients) and its paper (arXiv:2609.37859, §VI).

- **Flag once per step.** `DebrisShockFlag` recomputes `de_eneq` only at the first stage of each step (when `Mesh::ncycle` changes), from the step-start primitives, and holds it through the step. A stage's $E-E_{\rm kin}$ misses the kinetic energy $\tfrac12\rho|\Delta v|^2$ of that stage's velocity change. The error cancels over a whole step, but not in a cell that switches recovery between stages.
- **Scalar reset only at the last stage.** A cell recovered from energy overwrites its scalar only at the last stage of the step (`EOS_Data::de_last_stage`, set by `Hydro::ConToPrim` from `stage == nexp_stages`; also true at start-up, stage 0). At earlier stages the scalar is only advected. This works the same for any integrator. It also means the advected scalar at the last stage is the "bare adiabat" of the step, the reference a future entropy guard would compare against.
- **Hot-gas switch (`de_eta`, UNTESTED, off by default).** An unflagged cell whose entropy-recovered $e$ exceeds `de_eta` $\times\,\tau$ (normal-frame energy minus $D$) uses energy recovery, which is accurate and conserves energy there. 0 turns it off. The debris core has $e/\tau\sim10^{-4}$. The value needs testing; 3e-4, 1e-3 and 1e-2 are the candidates. Note §4: near the black hole $e/\tau$ is larger, so the switch would put that gas on energy recovery.
- **Ratio prolongation.** At fine/coarse boundaries the conserved scalar $D\sigma$ is prolongated as $\sigma$ times $D$, each with its own min-mod slopes (`ProlongCCRatio`), instead of limiting $D\sigma$ directly. $\sigma$ has an arbitrary zero point, so the old error scaled with $|\sigma|$. MeshBlocks newly created by AMR (`MeshRefinement::RefineCC`) are prolongated the same way.
- **Restart.** `de_eneq` starts false on a restart, so the carried $\sigma$ is kept instead of being recomputed from $E$. The restart file must carry a valid $\sigma$. A fresh start still begins all-true.
- **Outer ghost layers.** The two outermost ghost layers copy the flag of the nearest cell that has one, instead of always using energy recovery. PPM4 reads one of these layers.
- **Diagnostic (`de_diagnostic`, needs `nscalars` ≥ 2).** Scalar 1 holds a code at every stage: 1 = flagged, 2 = `ShockCompression` before widening, 4 = athenak-transients' stencil test (supersonic convergence across the stencil), 8 = their steady-structure test. The code is exact except where a density floor binds. It is meant for the open hatching check in §8 (Production setup).
- **Entropy fallback (`de_fallback`, EXPERIMENTAL, off by default).** In a cell recovered from energy (flagged, or sent there by `de_eta`), if the energy inversion fails or the energy floor binds, the primitives come from the carried scalar instead (`RecoverFromEntropy`). For a failure the entropy result is used whenever it succeeds; without the fallback the cell becomes the floor state at rest, and its mass, momentum and energy are lost. For a floor event it is used only if it stays above the floor. The cell then counts as an entropy cell, so its scalar is kept rather than reset from the floored $e$. The event still counts in `eos_fail` or `eos_efloor`. FOFC is unchanged and acts first, so the fallback applies only where first-order fluxes did not prevent the floor. The fallback is not conservative: $E$ is rewritten from the entropy state, which usually adds more energy than the floor. In a real shock the carried $\sigma$ is the pre-shock value, so a fallback cell gets too little heat. Unlike an entropy guard (the larger of the energy-recovered and the carried $\sigma$ in every flagged cell; not implemented), it only acts where the energy result is already unusable, so it cannot turn truncation noise into heating. Turn it on only after the hatching check: it can hide flagged cells that floor. Without it, cold flagged gas drifts to the floor's $\sigma$ (see "Floor undershoot of $\sigma$" in the tests below).

### GR items imported from athenak-transients

These follow their latest code (not the paper). Their cooling entropy debit is not imported, because `collision_debris` has no cooling.

- **Donor-cell scalar flux (`de_donor`, off by default).** The flux of $D\sigma$ on every face is the mass flux times the upwind cell's $\sigma$, instead of the reconstructed value. This removes the reconstruction's overshoots in $\sigma$, at the cost of first-order diffusion of the adiabat. Their $s$ is reset from energy every step, so the diffusion does not build up; ours persists through smooth flow, so the option stays off until tested.
- **Drain test in FOFC (dual energy only).** The FOFC test pass also marks a cell whose high-order fluxes would remove more mass than the stage gives it: $w D < \sum$ outgoing mass flux $\times\,\Delta t/\Delta x$, with $w=\gamma_0+\gamma_1$ at stage 1 and $w=\gamma_0$ later (skipped where $\gamma_0\le0$). Only the first pass is implemented. Their closure loop, which retests cells next to replaced faces, needs a FOFC flag exchange between MeshBlocks that we do not have. The FOFC event count includes these cells.
- **Stricter hot verdict (with `de_fallback`, LTE branch).** Besides an inversion failure or energy floor, two more cases send an energy-recovered cell to the entropy fallback. (a) The specific internal energy has no significant digits: $\varepsilon \le 6\epsilon_{\rm mach}(W|q|+zr+z^2/(1+W)) + W\tau_{\rm rnd}/D$, where $\tau_{\rm rnd}$ is the rounding of the normal-frame transform. (b) A floor was applied, and the inversion re-run with all floors set to zero fails, is non-finite, or also has no significant digits. A cell whose floor event passes (b) keeps the floored energy result. The `de_fallback` column of the event log counts fallback cells.
- **Keep the previous primitives (GR hydro, always on).** At stages ≥ 1, a cell where both inversions fail keeps the primitives `w0` holds from the last recovery (density and energy floors applied), instead of the floor state at rest. $U$ is rebuilt from them. Start-up, restart and the recovery after AMR still use the floor state, because there `w0` may not belong to the cell.
- **Floor ledger (GR hydro history).** The history gains `floor-E` and `floor-M`: the volume-integrated change of $E$ and $D$ in owned cells from floors, the velocity ceiling, failures, excision and the entropy fallback. With dual energy, `de-E` holds the energy rewrite of ordinary entropy-recovered cells. Each stage's rewrite is weighted by its share of the completed step (the product of $\gamma_0$ over later stages; exact for rk1, rk2 and rk3). Each row holds the change since the previous row.

Tests of these imports (double precision, one rank): the regression suite passes unchanged in 17 s (same entropy gains, 12.057 and 12.121). A 1970-cycle run of the suite's seed setup to t = 20 with `de_fallback` runs cleanly with and without `de_donor`. The two differ, so the donor flux is active. The ledger columns are written; no floor binds there, so `floor-E` and `floor-M` stay 0. The drain test, the new hot-verdict cases and the kept primitives are not triggered by any test.

Tests (double precision, one rank each, all under 2 minutes):

- **Regression** (`tst/collision_debris_dual_energy.py`): passes with two assertions updated. The FOFC exempt count is now 0, because a restart no longer starts all-flagged. The contact restart now counts 0 energy-recovered cells. A new check confirms that `de_eta` puts hot cells on energy recovery. Another starts a contact whose energy has no internal part but whose scalar carries the hot adiabat, with `de_eta` forcing energy recovery: without `de_fallback` the gas stays on the floor ($e/e_{\rm hot}<10^{-20}$); with it the run matches the hot run exactly. Only the floor case is tested; an inversion failure could not be set up in the test. The runner skips the ideal-EOS cases, because the generator requires `lte_gas_rad`. Shock-tube downstream entropy gain: 12.057 with dual energy, 12.121 with conservative energy.
- **Boosted converging flow** (Minkowski, $64\times4\times4$, periodic, $v=-10c_s\sin\pi x$, $\theta=2\times10^{-6}$, boost 0.4c, bulk Mach 219, PPM4 + FOFC, t = 40). Total entropy gain $\sum D\,\Delta\sigma$:

  | | conservative | old scheme (per-stage) | new scheme |
  |---|---|---|---|
  | rk2 | 191.98 | 193.23 | 191.58 |
  | rk3 | 189.98 | 192.04 | 191.46 |

  Without a guard, RK3 shows no overheating. In the smooth rarefaction ($|x|>0.6$), conservative energy errs in $\sigma$ by up to ±0.5 and cools the gas to $T/T_0=0.29$–0.31. Both dual schemes stay within 0.01 and reach 0.49. Old and new schemes are nearly identical in this flow.
- **SMR smoke test** ($64^3$, one refined level, 8 ranks, 40 cycles): runs cleanly. In the restart-versus-uninterrupted check (restart at cycle 30, compare at cycle 40), $e$ differs in 10,280 cells by at most a factor of 2.4, against 133,872 cells and $6.7\times10^{11}$ at HEAD. With dual energy off, 20,276 cells differ by up to $5\times10^{-3}$, so the generator's restart is not bit-identical even without the scheme.
- **Diagnostic at t = 12 in that run:** their stencil test passes in 44% of `ShockCompression` candidates. Their steady test alone fires in about 40% of debris cells, including supersonic infall with no shock, so in this flow it is not a stricter criterion.
- **Adaptive refinement.** AMR moves, refines and derefines `u0` but not the flag array `de_eneq`. After an AMR step, slot `m` held the flags of whatever MeshBlock used it before, and the recovery that follows (`InitBoundaryValuesAndPrimitives`, outside a stage, so the scalar is reset) read them. The guard that stopped adaptive runs is gone. Instead, `MeshRefinement::AdaptiveMeshRefinement` sets `de_eneq` to false before that recovery, so every cell is recovered from the scalar. At the step boundary the scalar and $E$ agree in every cell: energy-recovered cells reset $\sigma$ at the last stage and entropy cells rewrite $E$. The scalar is also remapped more accurately than $E$, whose separately prolongated value puts an error of order $E/e$ into $e$. The next step's first stage recomputes the flags from the new `w0`. The cost: $E$ is not conserved at an AMR event. The rewrite is booked in `de-E`, and in derefined blocks the mass-weighted $\sigma$ misses the entropy from mixing the fine cells.
- **AMR smoke test** (cold debris, `t_minus_tcoll` = 0.005 d, moving at 0.3c across $8^3$ MeshBlocks on a $64^3$ root grid, one AMR level on $\rho>1$, 8 ranks, 120 cycles; 70 MeshBlocks created, 14 deleted). Runs cleanly. Energy change in the recovery after each AMR event:

  | cycle | created / deleted | dual energy: `de-E` | conservative: `floor-E` |
  |---|---|---|---|
  | 5 | 42 / 0 | −5.8 ($3.7\times10^{-4}$ of $|E|$) | −183 ($1.1\times10^{-2}$) |
  | 31 | 0 / 14 | $-5\times10^{-4}$ | ~0 |
  | 56–58 | 14 / 0 | $-5\times10^{-3}$ | $-7\times10^{-3}$ |
  | 87 | 14 / 0 | $-3\times10^{-4}$ | $-1\times10^{-3}$ |

  With conservative energy, the first refinement of the core drives $e$ below the floor. With dual energy, `floor-E` stays below $10^{-4}$ per cycle, and no cell's $\sigma$ falls below the initial minimum by t = 18.75 (but see the next item). Ratio prolongation in `RefineCC` changes the median debris $e/\rho$ at cycle 40 from $3.3\times10^{-7}$ to $4.2\times10^{-7}$; no reference run decides which is closer. A restart with AMR is not tested.
- **Floor undershoot of $\sigma$ (same setup, run longer).** From t ≈ 24 (uniform $64^3$) or t ≈ 27 (AMR), cold debris cells ($\rho$ 0.01–0.16, $e/\rho\sim10^{-17}$) end up with $\sigma$ well below the initial minimum of −40.02: down to −57.6 in 36 cells at t = 36 on the uniform grid, and −63.2 in 248 cells at t = 39.75 with AMR. These are not advection or prolongation undershoots. Every one sits on the pressure floor, its $\sigma$ is exactly that of the floor state ($\tfrac32\ln p_{\rm floor}-\tfrac52\ln\rho$ + const), and every one is flagged. Most are infalling gas near the black hole (r = 1.7–18.5), the rest in the wake behind the blob. Kinetic energy dominates there, so $E-E_{\rm kin}$ is truncation noise, energy recovery binds the floor, and the last-stage reset writes the floor's $\sigma$, which then advects. Only 10 of the 36 (uniform, t = 36) are `ShockCompression` candidates themselves; the rest are flagged by widening. Their stencil test passes in 22 and their steady test in 28, so neither would remove the problem. With `de_fallback` there are no such cells in either run (minimum $\sigma$ −40.011 uniform, −39.993 AMR), and the ledger is essentially unchanged (AMR run, t = 39.75: `floor-E` −1.274 vs −1.272, `de-E` 191.7 vs 191.9, final `tot-E` −15724.1 vs −15724.0).

A double-precision CPU expansion with $\gamma_g=5/3$ crossed from $p_{\rm rad}/p_{\rm gas}=1.015$ to 0.986. The maximum absolute error in $\sigma$ inferred from the single-precision primitive output in the central half of the domain was $4.3\times10^{-7}$ or smaller. In the planar shock tube the mean downstream entropy gain was 12.067 with dual energy (12.151 with `de_gradient = none`) and 12.121 with conservative energy alone.

### Gradient test (`de_gradient`)

The pressure-jump test alone also fires on a compressing contact once its pressure error exceeds `de_delta`. Following criterion 2 of [Schaal & Springel (2015)](https://doi.org/10.1093/mnras/stu2386), a candidate must also satisfy $\nabla\rho\cdot\nabla q\ge0$ with $q=T$ (default) or $q=p$, from centred differences over the same stencil. Across a shock $p$, $T$ and $\rho$ rise together; across a contact $\rho$ and $T$ jump in opposite directions. The planar regression cannot tell the three settings apart, because no check there compresses a non-shock cell with more than a 10% pressure jump. Only the shock-tube entropy differs, by 0.7% against a 4% tolerance.

A sharp contact can still develop pressure errors when the scheme mixes material with very different entropies. In a planar, initially pressure-balanced test with a 1000-fold density jump, converging velocities $v_x=-10^{-4}x$, HLLE, and one forward-Euler stage, the minimum pressure fell to 0.60 of the initial pressure on the entropy branch. The energy-only comparison reached a maximum pressure of 1.16 of the initial pressure. Both extrema occurred at the interface. The initial total-pressure shock test flagged zero cells there.

Continuing that contact for 21 RK2 cycles separates the three gradient settings. The minimum pressure relative to the initial pressure (1.0 is correct) and the energy-recovered cell-updates after the first cycle on the $128\times4\times4$ mesh were:

| `de_gradient` | cycle 2 | cycle 6 | cycle 11 | cycle 21 | energy-recovered |
|---|---|---|---|---|---|
| `none` | 0.63 | 0.72 | 0.80 | 0.85 | 960 |
| `pressure` | 0.63 | 0.58 | 0.54 | 0.73 | 288 |
| `temperature` | 0.58 | 0.53 | 0.50 | 0.49 | 0 |

With `none`, the damaged contact compresses with a pressure jump above 10%, gets flagged, and is partly repaired by energy recovery. The temperature test always rejects a contact, so the entropy-branch error stays. Which setting is better for the debris runs depends on how often `none` flags non-shock structure (contacts, stream surfaces) there; that comparison is pending.

Sections 1–9 below describe the original ideal-gas patches and their production measurements.

## 1. The problem

In a smoothly expanding cell, the code recovers the internal energy as

$$e = E - \tfrac{1}{2}\rho v^2 ,$$

with the kinetic energy computed from cell averages. Inside a cell with a strong velocity gradient, this estimate is off by an amount of order $\rho\,(dx/t)^2$. The error has two consequences:

- **The core interior is numerically cooled** onto the temperature floor.
- **The core surface ($r_0 \approx 47$–$70\ r_g$) is numerically heated**, and the heating falls as $dx^2$.

Because internal energy is only about $10^{-4}$ of the total energy, a small relative error in $E$ becomes a large relative error in $e$.

## 2. The idea

Carry the gas entropy $S = p/\rho^\gamma$ as an advected passive scalar. Computing $S$ never involves subtracting the kinetic energy, so it is free of this error.

- **$S$** is the entropy function (the "adiabat"): the specific entropy is $s = c_v \ln S + \text{const}$, so $S$ is constant along each fluid element in smooth adiabatic flow and only rises at shocks. Here $\rho$ is the rest-mass density in the fluid frame and $p$ the gas pressure. The other reports in this directory (`REPORT.md`, `REPORT_detailed.md`, `EXPERIMENT_PLAN.md`) call the same quantity $K$.
- **$D$** is AthenaK's conserved rest-mass density, $D = \rho\,u^t$ (array slot `IDN`, `u.d` in the c2p), where $u^t$ is the time component of the fluid 4-velocity. AthenaK's GR hydro uses Cartesian coordinates with $\sqrt{-g} = 1$ (Minkowski and Cartesian Kerr–Schild), so no metric-determinant factor appears. In the Minkowski test runs $u^t = W$, the Lorentz factor, so $D = \rho W$; in Kerr–Schild $u^t = W/\alpha$, with $\alpha$ the lapse.
- **The scalar stores $D\cdot S$**, i.e. $S$ weighted by rest mass per unit coordinate volume, the same way AthenaK stores every passive scalar: conserved value = $D \times$ (value per unit rest mass). Because $D$ obeys the continuity equation, $D\cdot S$ is advected with the same mass flux, and the c2p recovers $S = (D\cdot S)/D$.

| Region | Pressure comes from | Then |
|---|---|---|
| Smooth flow | the advected entropy $S$ | rewrite the conserved energy to match |
| Shocks | the energy equation | update $S$ from the result |

## 3. Algorithm (every RK stage)

### Notation and vocabulary

The arrays involved, with their AthenaK names:

| Array | Holds | Notes |
|---|---|---|
| `u0` | conserved state: $D$ (`IDN`), momenta $M_i$ (`IM1`–`IM3`), energy $E$ (`IEN`, which in GR hydro is $T^t{}_t + D$), and the scalar $D\cdot S$ | the evolved state |
| `u1` | copy of `u0` taken at the start of the step (stage 1) | RK register |
| `w0` | primitives: $\rho$, $\tilde u^i$ (`IVX`–`IVZ`, spatial velocity in the normal frame), internal energy density $e$ (`IEN`), and $S$ in the scalar slot | the gas pressure is $p = (\gamma-1)\,e$ |
| `uflx` | face fluxes of every `u0` variable, including $D\cdot S$ | |
| `de_eneq` | per-cell flag: true = use the energy equation | not advected, not in restart files |
| `utest`, `fofc` | FOFC scratch: predicted conserved state (hydro variables only, no scalar slot) and per-cell FOFC mark | |

The words below are used in a strict sense:

- **updated**: advanced in time by fluxes or source terms (new = old + increment).
- **overwritten**: replaced by a value recomputed from other quantities; the old value is discarded.
- **restored**: rewritten so that a per-unit-mass quantity ($S$) gets back its value from before the step, after $D$ changed underneath it.
- **kept**: not written.

### Step 0: transport (unchanged AthenaK, listed for completeness)

1. `Fluxes` reconstructs `w0`, including $S$, and solves the Riemann problems. The scalar flux is the mass flux times the upwind face value of $S$, so $D\cdot S$ moves with the same mass flux as $D$. All of `uflx` is overwritten.
2. FOFC (see Step 4) may overwrite the $D$, $M_i$ and $E$ fluxes on some faces. It leaves the $D\cdot S$ flux as is.
3. `RKUpdate` **updates** every `u0` variable, $D\cdot S$ included: $u_0 \leftarrow \gamma_0 u_0 + \gamma_1 u_1 - \beta\,\Delta t\,\nabla\cdot F$. There is no source term for $D\cdot S$.
4. `HydroSrcTerms` **updates** $M_i$ and $E$ with the GR coordinate source terms, computed from `w0` (so from the $S$-based pressure in entropy cells). They vanish in Minkowski. Then it calls the flag hook (Step 1).

### Step 1: flag shocks

The flag is set in the problem generator's source-term hook (`user_srcs_func` = `DebrisShockFlag`). The hook runs after the RK update and before the boundary communication and the conserved-to-primitive conversion (c2p).

- **Reads:** `w0`, which at this point still holds the primitives from the end of the previous step (the step-start state), including its ghost zones. Later stages of the step leave the flag unchanged.
- **Overwrites:** `de_eneq` in every cell of the MeshBlock, ghost zones included.
- **Does not touch** `u0`. It adds no source term.

A cell is a shock candidate when **both** of these hold, from centred coordinate differences of `w0`:

1. $\nabla\cdot \tilde u < 0$ (the gas is compressing), and
2. $e_\text{max}/e_\text{min} > 1 + \delta$ over the cell and its six face neighbours, with $\delta \approx 0.1$–$0.3$. Since $p \propto e$, this is the pressure jump.

A cell is flagged if it or any of its six face neighbours is a candidate. This one-cell widening covers the full 2–3-cell width of a shock. The two outermost ghost layers have no room for the stencil and copy the flag of the nearest cell that has one. The flag is computed at the first stage of a step only and held through the step.

The LTE branch tests the total (gas plus photon) pressure instead of $e$ and, by default, adds the gradient test above (`de_gradient`). The candidate test is evaluated once per cell into `Hydro::de_candidate` and then widened.

The test is clean in this flow. Everything expands homologously ($\nabla\cdot v \approx 3/t$) except at shocks. Contacts and the initial temperature step carry no pressure jump, so they are never flagged.

### Step 2: boundary values

Boundary communication, restriction, prolongation and the physical boundary conditions **overwrite** the ghost zones of `u0` (all variables, $D\cdot S$ included) and, by restriction, the coarse cells covered by a finer level. $D\cdot S$ is treated as an ordinary conserved variable here, so the restricted $S$ is the mass-weighted average of the fine $S$. Prolongation also works on the conserved variables, because no run here sets `<mesh_refinement> prolong_primitives`; $D\cdot S$ is prolongated as $S$ times $D$ (`ProlongCCRatio`). Ghost zones receive the neighbour's `u0` from before its c2p; the local c2p then applies the same treatment to them.

### Step 3: c2p, per cell, over the whole MeshBlock

`ConToPrim` converts `u0` to `w0` in every cell, ghost zones included. It first reads $S_\text{old} = (D\cdot S)/D$ from the post-update `u0`. A cell takes the **entropy branch** when `de_eneq` is false, $D > 0$ and $S_\text{old} > 0$; otherwise it takes the **energy branch**.

In both branches the normal SR inversion runs first. It applies the usual density and energy floors to the conserved values it is given, and returns $\rho$, $\tilde u^i$ and the energy-equation $e_E$. Then:

**Entropy branch** (smooth flow):

1. $e_S = \max\!\big(S_\text{old}\,\rho^\gamma/(\gamma-1),\ e_\text{min}\big)$, where $e_\text{min}$ is the larger of the usual energy floor ($\max(p_\text{floor}, \rho\,T_\text{floor})/(\gamma-1)$) and the `sfloor` value. `w0`'s $e$ is **overwritten** with $e_S$. If $e_S$ is above $e_\text{min}$, the energy-floor event from the inversion is cancelled, because it no longer binds.
2. The velocity ceiling is applied as usual.
3. If $e$ changed (or any floor or ceiling fired), all five hydro conserved variables in `u0` are **overwritten** from the primitives (`SingleP2C_IdealGRHyd`):
   - $D = \rho u^t$ is recomputed from unchanged $\rho$ and $\tilde u^i$, so it changes only at round-off level.
   - $M_i \propto (\rho + \gamma e)\,u^t u_i$ changes by the enthalpy change, a relative amount of order $\gamma\,\Delta e/\rho \sim 10^{-8}$ in the debris core.
   - $E$ takes the intended change: it now matches $e_S$.
4. The scalar is **restored**: $D\cdot S \leftarrow D_\text{new}\,S_\text{old}$. $S$ per unit mass is what it was before the c2p, up to floating-point round-off.

**Energy branch** (flagged cells):

1. `w0` gets the normal energy-equation result ($e = e_E$, after floors and ceiling).
2. `u0`'s hydro variables are overwritten only if a floor, the ceiling or a c2p failure occurred, as in stock AthenaK.
3. At the last stage of the step only, the scalar is **overwritten**: $D\cdot S \leftarrow D_\text{new}\,S_E$ with $S_E = (\gamma-1)\,e_E/\rho^\gamma$. This is how $S$ picks up the entropy a shock generates. At earlier stages it is restored as in the entropy branch.

**Finally**, in both branches, `w0`'s scalar slot is overwritten with $(D\cdot S)/D$ from the rewritten `u0`.

Special cases:

| Case | `w0` ($\rho$, $\tilde u$, $e$) | `u0` hydro variables | `u0` scalar $D\cdot S$ |
|---|---|---|---|
| Entropy branch, $S_\text{old}\rho^\gamma/(\gamma-1)$ below the floor | $e$ overwritten with $e_\text{min}$ | overwritten | restored to $S_\text{old}$: the floor sets the pressure but is **not** written into $S$, so $S$ can sit below the floor value |
| Density floor or velocity ceiling fired (either branch) | floored / limited values | overwritten ($D$ changes) | entropy branch: restored to $S_\text{old}$; energy branch: overwritten with $S_E$ |
| c2p failure (either branch) | overwritten with the floor state ($\rho$ = dfloor, $\tilde u = 0$, floor $e$); with `de_fallback`, the entropy recovery instead if it succeeds | overwritten (with `de_fallback`: only $E$, unless a floor or the ceiling fires) | restored to $S_\text{old}$ |
| $D \le 0$ or $S_\text{old} \le 0$ on entry | energy branch | as energy branch | $D \le 0$: kept (not written). $S_\text{old} \le 0$: overwritten with $S_E$ |
| Excised cell (inside the horizon) | overwritten with the excision state | overwritten | kept, not rescaled; `w0`'s $S$ therefore changes with the new $D$ |

### Step 4: the FOFC test pass (inside `Fluxes`)

FOFC runs before the RK update and uses its own scratch arrays.

1. `utest` is **overwritten** with the predicted hydro part of `u0` after this stage's high-order fluxes. It has no scalar slot.
2. The c2p runs on `utest` in test mode. The entropy branch is off in this mode, so every cell gets the energy-equation inversion. The only output is `fofc`, which is **overwritten** (marked where a floor, the ceiling or a failure would be needed). `u0` and `w0` are not written.
3. With the FOFC fix (default), the energy-floor event is ignored in cells whose `de_eneq` is false. `de_eneq` at this point holds the current step's flag, or the previous step's at the first stage.
4. In marked cells, the $D$, $M_i$ and $E$ fluxes on all six faces are **overwritten** with first-order LLF fluxes built from `w0`, whose pressure comes from $S$ in entropy cells. The $D\cdot S$ flux is kept, so it no longer equals the new mass flux times $S$ (see "FOFC interaction" in §9).

### After the shock passes

The gas is no longer flagged and carries its new $S$ under entropy protection again. There is no permanent switch.

### What persists between stages

- `u0` and `u1` carry $D\cdot S$ like any conserved variable. In entropy cells, `u0`'s $E$ was overwritten at the last c2p to match $S$, so after each c2p the energy-equation $e$ and $S$ agree. Within the next stage the RK update moves them apart, and the next c2p brings them back together. The drift never builds up beyond one stage.
- `de_eneq` is overwritten once per step and is never saved.

## 4. Design choices

### Why entropy, not Enzo's separate internal-energy equation

- Anything computed as $E - \tfrac{1}{2}\rho v^2$ inherits the kinetic-energy error.
- Enzo's equation $de/dt = -p\,\nabla\cdot v$ brings back the discretisation error of $\nabla\cdot v$.
- Advecting $D\cdot S$ is purely conservative with no source term, and the existing tracer setup already advects it.
- Enzo's switch on $e/E$ tests numerical precision, not whether a shock is present. In these runs it would leave the inner $\sim 15\ r_g$ on the energy equation. It would also miss shocks whose velocity jump is below about 3% of the bulk speed.

### Why not mark shocked gas with a negative value in the same scalar

A cell containing a mass fraction $f$ of marked gas gets $\bar S = (1-f)\,S + f\,\sigma$. With a large negative sentinel $\sigma$, even trace contamination makes $\bar S$ negative. The marked region would then spread by numerical diffusion.

If a permanent switch is ever wanted, use a separate scalar holding a 0–1 "shocked" mass fraction and switch above 0.5.

### Where the flag lives

The flag is a plain per-cell array (`Hydro::de_eneq`), not an advected scalar, because it is recomputed every step and never needs advecting.

- The hook fills it over the whole MeshBlock, including ghost zones, because the c2p converts ghost zones too.
- The two outermost ghost layers have no room for the stencil, so they copy the nearest computed flag.

## 5. Costs and risks

| Item | Assessment |
|---|---|
| Energy and momentum conservation | Every entropy-branch reset overwrites $E$, and changes $M_i$ through the enthalpy at the $\Delta e/\rho$ level, so neither is exactly conserved. The energy error is at most $e/E \approx 10^{-4}$ of the total. Measured: at most $8.6\times10^{-5}$ (§8). $D$ is unchanged up to round-off, so mass is still conserved. |
| Choice of $\delta$ | Too low flags noise and gives back some numerical heating. Too high misses weak shocks. A weak shock generates entropy $\propto (M-1)^3$, so missing weak shocks costs little. |
| FOFC | The FOFC test pass must skip the entropy branch, because its scratch array has no scalar slot. The test pass must also ignore efloor in unflagged cells: there the energy-equation $e$ of cold gas is often below the floor although the pressure comes from $S$. Without that, FOFC fires about 6× more often (§8, §9). |
| One-step lag | The flag uses the step-start primitives, so a shock is detected up to one step late. A shock moves less than one cell per step, and the one-cell widening covers it. |
| Ghost-layer default | The outermost two ghost layers copy the nearest computed flag, which can differ from the owner's flag. Results therefore still depend very slightly on the MeshBlock layout. |
| Restart | A restart starts unflagged and keeps the carried $S$ (§9). A restarted run is still not bit-identical to an uninterrupted one, and neither is the generator with the scheme off (see the changes section). |
| Extra work | One passive scalar (the live $S$) and one neighbour-stencil kernel per stage. Measured: +21% per cycle against the Run3 binary (§8). |

## 6. Pre-check on existing dumps

Runs: D1-A2 ($dx = 8$) and D1-A3 ($dx = 4$), at $t = 200$, 1000 and 2000.

| Gas | Result |
|---|---|
| Dense, $r_0 < 300\ r_g$ (including the surface layer at 48–72) | No cell flagged at $\delta = 0$, 0.1 or 0.3. $\nabla\cdot v$ stays within 6% of $3/t$. |
| $r_0 = 300$–$480$ | 4–14% flagged |
| $r_0 > 480$ (edge, negligible mass) | 99% flagged at $t = 200$, 48% at $t = 1000$, where $\nabla\cdot v$ is strongly negative |

**Implication:** the surface heating happens in smooth expansion. The scheme should remove it while keeping the edge shock.

## 7. Validation plan

The results are in §8.

1. **Convergence.** Dense-gas $S/S_\text{ad}$ at $dx$ = 8, 4 and 2 should agree. Without the scheme, the median in the core-surface layer ($r_0 \approx 55$–$65$) is about 150, 35 and 7 at $t = 1000$.
2. **Edge shock.** The edge-shock heating and $G_E$ of the outer gas should match the current runs.
3. **Flag census.** The flagged cells, counted by $r_0$, should include none in the core-surface layer.
4. **Overhead.** Measure time per cycle (zone-cycles/s) on the same node type for three cases: the baseline with no scalars, tracers only, and the dual-energy scheme.

## 8. Test results

**Setup.** The A2, A3 and A4 setups ($dx$ = 8, 4, 2), run to $t = 2000$ with $\delta = 0.1$. Each is compared with the same setup using the energy equation alone. Full tables and figures are in `Experiment/REPORT_detailed.md` (Phase 4).

**Verdict.** The scheme works. The dense debris stays adiabatic and converged, the edge-shock heating is kept, and the cost is +21% per cycle against the Run3 binary.

### Convergence

| Quantity | Energy equation ($dx$ = 8 / 4 / 2) | Shock-flagged entropy ($dx$ = 8 / 4 / 2) |
|---|---|---|
| $G_E$ at $t = 1000$ | 34.7 / 10.8 / 4.4 | 2.6 / 2.6 / 2.6 |
| Dense gas heated more than 2× | 41% / 26% / 18%\* | 0% / 0% / 0% |
| Dense-gas $E/E_\text{ad}$ | 22.0 / 6.75 / 2.19\* | 1.00 / 1.00 / 1.00 |
| Core-interior $S/S_\text{ad}$ | 0.65 / 0.46 / 0.41\* | 1.00 / 1.01 / 1.01 |

\* At $dx = 2$ these columns come from a run that also had smooth_T and v_taper switched on.

- **Dense-gas temperature** on the equator is 2.56e4 K at $t = 1000$ and 2.01e4 K at $t = 2000$, at both $dx = 8$ and $dx = 2$. These are the adiabatic values, and the 10–90% spread is under 1%. With the energy equation alone, the same gas spans 1e4–5e5 K.
- **Slices.** The hot surface ring, the ripples and the floored core are all gone. $P_\text{rad}/P_\text{gas}$ falls smoothly outward, and the $dx = 8$ and $dx = 2$ slices look the same.

### Edge shock

- The shocked outer and edge gas ($r_0 > 0.6\,r_\text{peak}$) holds the same internal energy as with the energy equation, within 1–8% at each $dx$.
- All of the remaining $G_E - 1$ comes from this gas.

### Flag census

- No cell with $r_0 < 300$ is ever flagged.
- Energy-equation cells make up 24% of active cells early on and 7% by $t = 2000$, mostly floor atmosphere.

### Energy conservation

The non-rest-mass energy at $t = 2000$, as a fraction of its initial value. The history is written at `%.17e`.

| $dx$ | Drift, energy equation | Shock-flagged entropy minus energy equation |
|---|---|---|
| 8 | $+4\times10^{-9}$ | $+8.6\times10^{-5}$ |
| 4 | $+7\times10^{-9}$ | $+1.0\times10^{-5}$ |
| 2 | $+5.7\times10^{-5}$ (boundary outflow) | $+5.5\times10^{-7}$ |

The scheme removes spurious surface heat and returns spurious core cooling. These partly cancel, so the net error is small and falls steeply with resolution.

### Overhead

Timing test 2 (Slurm job 73819, 2026-12-01): the A4 setup, 500 cycles on 2 B200 GPUs on one node, writing only the event log. Each case ran twice in interleaved rounds, and the repeats agree to 0.1%.

| Binary and setup | zone-cycles/s | Time per cycle vs the Run3 binary |
|---|---|---|
| Run3 binary (`athena_gpu`), no scalars | 3.250e8 | — |
| `athena_gpu_prod`, no scalars (scheme off) | 3.215e8 | +1.1% |
| `athena_gpu_prod`, 1 passive scalar | 2.878e8 | +13.0% |
| **`athena_gpu_prod`, scheme (1 scalar)** | **2.683e8** | **+21.1%** |
| `athena_gpu_p3e`, no scalars (scheme off) | 2.717e8 | +19.7% |
| `athena_gpu_p3e`, scheme (1 scalar) | 2.322e8 | +40.0% |

- **The production cost is +21%.** About 12 points of it is advecting the $S$ scalar, and about 8 points is the flag kernel plus the extra c2p work. The scheme code costs 1% when it is off.
- **The test binary is slower even with everything off.** `athena_gpu_p3e` is about 20% slower than the Run3 binary when no scalars are used. The cause is the Phase 3 test-option code; which kernel it slows was not traced. All Phase 3–4 runs paid this cost, including R3-DEf-TF3. `athena_gpu_prod` does not, and it gives bit-identical results (§9).
- **The earlier figure of +18% was measured against the wrong baseline.** That test (Phase 4, PF runs) used the test binary `athena_gpu_p3c` as its no-scalar baseline. That baseline ran at 2.71e8 zone-cycles/s, the same as `athena_gpu_p3e` without scalars here, so the 18% left out about 20% of test-option overhead.
- **Possible saving:** the flag kernel evaluates the shock test 7 times per cell. Evaluating it once into a scratch array and then widening the flag would cut part of the 8 points.

### Lower temperature floor

Lowering `tfloor_kelvin` from 1e4 to 1e3 K was tested at $dx$ = 8, 4 and 2 to $t = 2000$, and at $dx = 8$ to $t = 10^4$.

- **With the scheme the floor can be lowered, and it should be.** Up to $t = 2000$ nothing changes. Later, the adiabatic core cools through 1e4 K at $t \approx 6600$. A 1e4 K floor then holds 99% of the core on the floor by $t = 8000$. With a 1e3 K floor the core stays adiabatic: 7.3e3 K at $t = 10^4$, with $E/E_\text{ad} = 1.00$.
- **With the energy equation alone the floor cannot be lowered.** The core's numerical cooling has nothing to stop it. At $t = 2000$ the median core temperature falls from 1.5e4 to 6.2e3 K at $dx = 8$, and to 1.9e3 K at $dx = 2$, against the adiabatic 2.0e4 K.
- **Robustness:** no c2p failures and no velocity-ceiling hits with the 1e3 K floor.

### Production setup (Run3, to $t = 2\times10^4$)

The `Production-LowRes/Run3` input with the scheme switched on, run through the infall shock into the turbulent phase. Details are in `Experiment/REPORT.md`.

- **Expanding debris:** Run3's grid-aligned streaks, blocky floored patches and over-pressured interior ($P_\text{rad}/P_\text{gas}$ = 100–1000) are gone. The debris stays smooth and adiabatic, with the cold core at 4.3e3 K at $t = 2\times10^4$ against an adiabatic 4.1e3 K.
- **Shock-heated gas** near the black hole (1e5–1e6 K) matches Run3.
- **Floor:** with `tfloor_kelvin` = 1e4 K, 44% of the debris slice area is on the floor at $t = 2\times10^4$, because the adiabatic gas cools below 1e4 K. With 1e3 K this falls to 1.2%, against 5.7% in Run3.
- **FOFC:** with the efloor test skipped in entropy cells, FOFC fires as often as in Run3: 1.24e11 cells in R3-DEf and 1.23e11 in R3-DEf-TF3, against 1.31e11. Without the skip (R3-DE) it fires 8.4e11 times. There are no c2p failures or velocity-ceiling hits in any run.
- **Density** differs from Run3 by up to ±0.5 dex over parts of the debris body by $t = 2\times10^4$. The differences start where Run3's pressure was spurious.
- **Not fixed:** grid-aligned hatching in the gas above the stream within about 250 $r_g$ of the black hole. Run3 has it too. In the scheme runs this gas is flagged, so the energy-equation error heats or cools it; the patch's edges follow the mesh levels. **Open check (cluster only):** whether these flagged cells are real shocks. The hatching appears only in the cluster production setup, so the check cannot be done locally. Run that setup from a fresh start with `nscalars = 2` and `de_diagnostic = true`; the R3 restart files carry one scalar and cannot be used. In the hatched region, read the codes in scalar 1 (changes section above). If the cells carry code 1 or 2 but not 4, our test fires where athenak-transients' stencil test sees no supersonic convergence, and adding that test to the flag is the next candidate fix.

### Caveats

- **Partly built in.** Unflagged gas keeps its $S$, so $S/S_\text{ad} = 1$ in the dense gas is partly true by construction. The independent evidence is that no dense cell is ever flagged, that the shocked gas matches the energy-equation runs, and that $G_E$ converges in $dx$.
- **Mesh-level boundary.** A square, slightly colder region remains in the low-density outer shell at the boundary between the $dx = 8$ and $dx = 16$ levels. On the coarser grid the heated layer behind the edge shock spans more $r_g$. The energy-equation runs show the same square. This gas is under 1% of the mass.
- **Weak shocks.** A weak shock inside the dense gas would be caught only if its pressure jump exceeds $\delta$. These initial data produce none.

## 9. Implementation

**Code.** Local branch `heating_phase3_clean` in `~/athenak` (not pushed, and not checked out in any worktree), on the `origin/collision_debris` of that time, which ended with the WIP AMR level-cap commit (before the LTE EOS). Its commits, in order:

| Commit | Content |
|---|---|
| 1 | The scheme (this section) |
| 2 | FOFC fix (see "FOFC interaction" below) |
| 3 | Phase 3 test options only (`smooth_T`, `v_taper`, `tracers`, `entropy_floor`); not needed for production |

The first two commits as one diff are in `Experiment/patches/production_scheme_fofc.diff`. Branch `heating_phase3`, checked out in the worktree `Experiment/Phase3/athenak`, holds the same final code (no diff to `heating_phase3_clean`) in the order it was written. The `athena_gpu_p3e` binary was built from it.

**Production binary.** `Experiment/Phase3/athena_gpu_prod` is built from local branch `collision_debris_dual_energy`. That branch holds the first two commits on the same base. The worktree is `Experiment/Phase3/athenak_prod`. It was checked against `athena_gpu_p3e`, the binary used for R3-DEf-TF3, with Slurm job 73803; its run folder `Experiment/Phase3/PROD-CHK` was deleted on 2026-12-01 after the check. Both runs used the R3-DEf-TF3 input on 4 GPUs:
- **From the t = 2e4 restart, 500 cycles:** every output is byte-identical, and so is a second `athena_gpu_p3e` run.
- **From t = 0, 2000 cycles:** the history and event logs are byte-identical. In the dumps, slices and coarsened dumps, only the text header differs: `athena_gpu_p3e` lists the defaults of the four test options. The restart files additionally differ in two bytes of an uninitialised header field (`mesh_indcs.cnx3` of the root mesh).

So `athena_gpu_prod` reproduces the tested results exactly.

### Inputs and requirements

```
<hydro>    nscalars = 1              # scalar 0 carries D·S
<problem>  dual_energy = true        # default false: the code path is off
           de_delta = 0.1            # shock flag: p_max/p_min > 1 + de_delta
           de_gradient = temperature # LTE branch: also grad(rho).grad(T) >= 0; pressure or none
           de_eta = 0                # UNTESTED: e > de_eta*tau in unflagged cells -> energy; 0 = off
           de_diagnostic = false     # scalar 1 = shock-test code; needs nscalars >= 2
           de_fallback = false       # EXPERIMENTAL: failed/floored energy recovery -> entropy
           de_donor = false          # UNTESTED: donor-cell flux of the scalar
```

The problem generator stops with an error unless the mesh is 3D, `nghost` ≥ 4 and `nscalars` ≥ 1. It also stops if another user source term is enrolled.

The test binary `athena_gpu_p3e` (the third commit on top) also has the Phase 3 options. There, `tracers = true` moves the $S$ scalar to slot 2 and needs `nscalars = 3`, and `entropy_floor` cannot be combined with `dual_energy`. The production binary has neither option. The scheme exists only in the GR hydro c2p (`IdealGRHydro`); SR, Newtonian and MHD are untouched.

### Where each step lives

| File | What it does |
|---|---|
| `src/pgen/hydro/collision_debris.cpp` | Reads the inputs and checks the requirements. Allocates `Hydro::de_eneq` and enrols `DebrisShockFlag` as the user source-term hook. Sets the S scalar in the initial data. `ShockCompression` and `DebrisShockFlag` hold the flag test (§3, Step 1). |
| `src/hydro/hydro.hpp` | Adds the per-cell flag array `de_eneq` (true = use the energy equation). |
| `src/eos/eos.hpp` | Adds `EOS_Data::de_k_scalar` (index of the S scalar, −1 = off; the code names it after K). |
| `src/eos/ideal_grhyd.cpp` | `ConsToPrim`: the two c2p branches and the S update (§3, Step 3), the efloor skip in the FOFC test mode (§3, Step 4), and the event counter. |

### Order within a stage

1. `Fluxes`, including the FOFC test pass.
2. `RKUpdate`.
3. `HydroSrcTerms`, which calls `DebrisShockFlag`. This sets `de_eneq` from `w0`, the primitives at the start of the stage. It adds no source term.
4. Boundary communication, then `ConToPrim` over the whole MeshBlock, ghost zones included.

### Details of the c2p (per cell)

§3, Step 3 lists exactly what is updated, overwritten and restored. In code terms (`src/eos/ideal_grhyd.cpp`, `ConsToPrim`):

1. **Branch.** `use_de = de_on && u.d > 0`, with `de_on` false in the FOFC test mode. `k_s = cons(nhyd+de_k_scalar)/u.d` is $S_\text{old}$. `de_energy = de_eneq || !(k_s > 0)` selects the energy branch.
2. **Inversion.** `TransformToSRHyd` and `SingleC2P_IdealSRHyd` run first in every non-excised cell and fill `w` (ρ, ũ^i, e_E). They apply the density and energy floors to the local copy `u` of the conserved values.
3. **Entropy branch.** `w.e` is overwritten with `max(k_s ρ^γ/(γ−1), emin)`, where `emin = max(IdealEintFloor(ρ), sfloor ρ^γ/(γ−1))`. `efloor_used` is cleared when `k_s ρ^γ/(γ−1) > emin`. If `w.e` changed, `de_reset` is set. The velocity ceiling follows.
4. **Primitives.** `prim(IDN..IEN)` is overwritten with `w`.
5. **Conserved reset.** If any of `dfloor_used`, `efloor_used`, `vceiling_used`, `c2p_failure`, `excised` or `de_reset` is set, `SingleP2C_IdealGRHyd` rebuilds `u` from `w` and `cons(IDN..IEN)` is overwritten with it.
6. **Scalar.** If `use_de` and not excised: `cons(scalar) = u.d · kk`, with `kk = k_s` (entropy branch, or after a c2p failure) or `kk = (γ−1) w.e/ρ^γ` (energy branch). Here `u.d` is the reset D if step 5 ran, and the original D otherwise.
7. **Scalar primitive.** `prim(scalar) = cons(scalar)/u.d`, as for every passive scalar.
8. **Event log.** GR hydro has no temperature-floor counter of its own, so the log's `tfloor` column counts energy-branch cells, in active zones only.

### Start, restart and the FOFC test pass

- **Initial data.** `UserProblem` sets `w0`'s scalar slot to $S = (\gamma-1)e/\rho^\gamma$ everywhere, background included. `PrimToCons` then writes $D\cdot S$ into `u0`.
- **Flag at start-up.** `UserProblem` allocates `de_eneq`. It sets it all true on a fresh start and all false on a restart.
- **First c2p.** `Driver::Initialize` exchanges boundaries and calls `ConToPrim` once before the first cycle (stage 0, so scalar resets are allowed). On a fresh start the flag is all true, so every cell takes the energy branch and the scalar is overwritten with $D\cdot S_E$. On a restart it is all false, so every cell with a valid scalar takes the entropy branch.
  - On a fresh start $S_E$ equals the initial $S$ to round-off, so nothing changes.
  - Before the restart change, a restart overwrote the carried $S$ from the restart file's $E$. In cells that were in the entropy branch when the file was written, $E$ had been overwritten to match $S$, so $S_E = S$ up to the round-off and tolerance of the inversion. That error is amplified by $E/e$ (about $10^4$), because $e$ is a small part of $E$. The exception is cells where $S$ sat below the floor value: there $S$ is raised to the floor value. This effect has not been measured. The `athena_gpu_prod` check above compares two binaries from the same restart, so it does not test it. R3-DEf-TF3 itself was continued from restarts at t = 5250 and 10375. Its total internal energy (`collision.user.volume.hst`) shows no jump at either time, but that total is dominated by hot gas, so it would hide a small change in the cold core.
- **First stage.** The FOFC test of the first stage sees the start-up flag. The hook overwrites the flag later in that stage. From then on, every c2p uses the flag of the current step, and every FOFC test uses the current step's flag, or the previous step's at the first stage.
- **Restart files.** `u0` is written, so $D\cdot S$ is saved. `de_eneq` is not; it is rebuilt as above. The inputs and the hook are set up again on restart.

### FOFC interaction

**What FOFC does.** In each stage, after the high-order fluxes are computed:

1. FOFC forms the predicted updated state `utest`.
2. It runs the c2p on `utest` in test mode.
3. A cell is marked if that test needs the density floor, the energy floor (efloor), the velocity ceiling, or fails.
4. The fluxes on all faces of a marked cell are replaced by first-order LLF fluxes.

**The problem.** The test c2p always uses the energy equation, because `utest` has no S slot. In the cold, smoothly expanding debris, the energy-equation e carries exactly the kinetic-energy error this scheme exists to avoid. It often falls below efloor even though the cell's real pressure, which comes from S, is well above it. So FOFC kept switching on in healthy gas. In the production setup (R3-DE) it fired in 8.4e11 cells by t = 2e4, against 1.3e11 in Run3, about 6×.

**The fix.**
- In the test pass, `efloor_used` is cleared in cells whose `de_eneq` is false, so efloor no longer marks them.
- The density floor, the velocity ceiling and c2p failures still mark them, and shock-flagged cells get the full test.
- At the first stage of a step, FOFC sees the previous step's flag, because the hook runs later in the stage. Later stages see the current step's flag. The one-cell widening of the flag covers the lag.

**Result.** FOFC fires in 1.24e11 cells (R3-DEf), back to Run3's level, with no c2p failures or velocity-ceiling hits. Early on the density tracks Run3 more closely: the median slice difference at t = 2000 is 0.002 dex, against 0.011 dex without the fix. T and P_rad/P_gas are hard to tell apart with or without the fix.

**A further reason it matters (from the code, not measured).** FOFC replaces the D flux but not the scalar flux. The scalar flux was computed earlier from the high-order mass flux, so in a FOFC cell D and D·S are updated inconsistently, and S = (D·S)/D picks up an error. This is standard AthenaK behaviour and affects any passive scalar. With the scheme, though, S sets the pressure, so needless FOFC activity in entropy cells costs more than it would for a passive tracer.
