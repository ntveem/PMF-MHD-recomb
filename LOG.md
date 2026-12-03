# LOG — session "PMF linear GPU port"

Base: d8f7f36 (Jonathan's PMF-MHD-recomb, Oct 2026). Briefs: ../briefs/common.md, ../briefs/linear.md.

## 2026-12-02

### Task 0: R07 sign test (branch `r07-test`)
- Units: the code is CGS, k in cm^-1. k(kind) = 2*pi/logspace(20, 26.9, 69): kind 0 = 1.94e5 Mpc^-1, kind 30 = 194,
  kind 43 = 9.7, kind 68 = 3.1e-4 Mpc^-1. 2506 pG = bind 10; eps = -0.10 = epsind 9.
- Published reference (final_results.npz, data_final4): RT 3LA Delta x_e min = -0.0039655 at z = 1305 (2506 pG, eps -0.1).
- Kernel tables: A0bar, B0bar flat below k ~ 1 Mpc^-1 (kinds 60-68 equal to 4 digits); C0bar flat to 0.1% for kind >= 20.
  Frozen value = table entry kind 68.
- Switches added (`src/pmhd/data/tables.py: ab_kind`): `PMHD_FREEZE_AB=1` (first-order TLA ODE, FSR_TLA_Tfs.py),
  `PMHD_FREEZE_AB_SRC=1` (second-order source, build_abg in cross_corr_and_source_fncs.py). Default off = production.
  The T_b variants are not switched.
- Note on the comparison: Fig 07's local 3LA (analysis/plot_xe2_and_visibility.py) integrates only kinds 0-43
  (k >= 7.7 Mpc^-1, modes free-streaming by z = 1900); the RT xe2 integrates all 69 kinds. To be checked.
- Run on ganymede (sirius fully allocated at 18:05 EST; ganymede load 1.5 on 80 cores), python =
  anaconda3/envs/cogwheel-newlal-fixed (numpy 2.2.6, scipy 1.16.0, astropy 7.1.0; used read-only, PYTHONPATH=src),
  PMHD_ATOL_SCALED=0 (= data_final4, the data set behind final_results.npz), PMHD_NPROC=17, 2 kinds at a time, nice 5.
  Outputs /home/tejaswi/Work/pmf-gpu/data/r07/{base,frozen,frozen_src}. Drivers r07/run_kind.sh, r07/run_stage5.sh,
  r07/local3la.py. Kind 30 takes ~10 s per stage.

### Task 1 prep: JAX on sirius (subagent, 2026-12-02)
- Env `/home/teja/venvs/jax-rocm` (uv, CPython 3.12.16): jax/jaxlib 0.12.1 + `jax-rocm10-plugin`/`jax-rocm10-pjrt`
  0.12.1.post1 (the rocm7 plugin needs libamd_smi.so.26, absent; rocm10 loads from /opt/rocm 10.1, no LD_LIBRARY_PATH),
  diffrax 0.7.2, equinox 0.13.8, scipy 1.18.1, numpy 2.5.5. Activate: `source /home/teja/venvs/jax-rocm-env.sh`;
  call `jax.config.update("jax_enable_x64", True)`. Tests in /home/teja/jax-rocm-test/ (jobs 15975, 15976, 15978).
- float64 on MI250 works (matmul, batched solve, eigh/svd/qr/fft...). Diffrax Kvaerno5 Robertson x1024: compile 2.8 s,
  run 2.7 s, ~2.2 ms per step independent of batch size up to ~32k: GPU throughput needs large batches, and the
  per-step overhead argues for a lean hand-written batched stepper (linear ODEs, exact Jacobian) over generic diffrax.
- JAX preallocates 75% of GPU memory; set XLA_PYTHON_CLIENT_PREALLOCATE=false when sharing.

### Kernel tables vs VH15 (subagent, 2026-12-02; reported to coordinator)
- repo/VH15 Abar at matched k: 0.966 (z 800), 0.964 (1100), 0.952 (1200), 0.905 (1300), 0.49 (1400), 0.14 (1422, k->0).
- Cause 1 (~3.5% at z < 1150): no atomic recoil in the repo's line Fokker-Planck operator (consistent with its background;
  k->0 identity Abar/(1+psc Cbar) = (feq - fbb)/tauS holds to 1e-4). Cause 2 (z > 1150): VH15's x_e start-up transient
  (last column z = 1429.3 is 2.5e-11 vs ~5e-18 one column earlier; checked). Cbar 0.3-0.5%: E/kT scale 5.2e-4.
- Scripts: /tmp/claude-118805/s/377619774023/scratchpad/abar_check/ (fp2.py, combo*.py, cfit.py, exp1.py).

### 2026-12-03 ~00:00 UTC: queue (coordinator order)
1. R07 items (1)-(2): CPU first order running (ganymede, <=34 procs); post-processing r07/after_kinds.sh queued
   (optical depth, local 3LA, stage 5 for base/frozen/frozen_src/base_src/base_dop0/base_dopold, full k and k>=karr[44]).
2. Doppler (a)-(c): base_dop0 (PMHD_DOPPLER_TERMS=0), base_dopold (PMHD_DOP_SIGN_OLD=1), vrms from cross_corr
   (v_rms^2 = (|eps|/4)(Lambda/2pi)^eps (vxrms+vyrms+vzrms), angle averages store H*Phi = ikv).
3. Recoil bound: PMHD_AB_SCALE=1.033 at 2506 pG (TLA + source), rough estimate.
4. Table builder on GPU + PMHD_RECOIL (subagent, clone ../tables-gpu, branch tables-gpu; <=2 GCDs/32 CPUs on sirius).
- GPU first-order port: Magnus-4 solutions 3-5 orders closer to tight Radau (rtol 1e-11) than production CPU at kind 30
  (TCR b: 1e-10 vs 3e-4; Saha alf 9e-8 vs 1e-4), so GPU-vs-CPU per-mode differences are CPU solver error.
  Stiff modes: undamped Alfven oscillation ~5e4 rad per unit ln z at kind 0 -> ~1e5 steps for any method.

### 2026-12-03 00:40 UTC: R07 and Doppler results (2506 pG, eps -0.10; data/r07; r07/analyze.py, gpu_val/dzstar.py)
baseline = final_results to 3.0e-7 of |min|. min dxe (z) / Delta z*:
  RT base -3.9655e-3 (1305) / 0.736874;  frozen (FREEZE_AB first order) -1.7120e-3 (1328) / 0.404265;
  frozen_src (first order + source) -8.934e-4 (1472) / 0.328136;  base_src (source only) -2.6066e-3 (1284) / 0.655831;
  local 3LA (kinds 0-43, from karr[44]) -3.3883e-3 (1268);  local Saha -3.4806e-3 (1417).
  k >= karr[44] (7.7/Mpc) changes every RT curve by <= 4e-10.  Frozen != local 3LA (factor ~2).
Doppler: DOPPLER_TERMS=0 -3.9638e-3 (1306) / 0.735173; DOP_SIGN_OLD=1 -3.9621e-3 (1306) / 0.733472.
v_rms = sqrt[(|eps|/4)(Lambda/2pi)^eps (vx+vy+vz)rms] = 6.49 km/s (z 1300), 17.65 km/s (z 1100); c Delta_H 7.65, 7.04.

### 2026-12-03 ~01:20 UTC: RT vs local 3LA per k (r07/perk.py -> data/r07/perk/perk_lowk.npz)
Per-k Delta x_e RT/local at z 1300: kinds 36-39 (48.7-24.4/Mpc) 2.18/2.44/2.89/3.93; kinds 40-43 near zero crossings.
First-order dxe RT/local ~2 already (theta-independent). k->0 coefficients of FSRTLAmag = linearised RHSsobpert2
(Theta 1e-4, delta/dxe 1-4%); Bbar0/Abar0 = -1/3. Reintegration of the dxe equation with stored delta/Theta reproduces
stored base/frozen to 5 digits; kind 36 theta 15 dxe(1300): base 1.447e-2, AB frozen 1.095e-2, C frozen 1.179e-2,
all frozen 7.94e-3, local 7.26e-3. Cause: P_esc = (1 - pab C)/(1 + psc C) with pab C = 0.99999 -> P_esc(k)/Sobolev
1.36 (48.7/Mpc) ... 1.066 (k->0) at z 1300. Frozen runs kept C(k). Residual at k->0: table P_esc 6.6% (z 1300) /
3.7% (1100) above Sobolev.
v structure fn (sep.-averaged): z 1300: 0.70/1.33/2.70 km/s at 1/2/5 kpc; z 1100: 1.25/2.46/5.48 km/s.
Batched GPU 7 fields (job 16040): 483 units, one 512-unit chunk, 2100 s, 0.230 units/s (single field 0.078), gfx 93%.

## 2026-12-03 Spline-in-z check (solver-session heads-up)
- Table bars are splined in z (Δz = 1 nodes). True fullk at half-integer z (1500.5, 1300.5, 1100.5, 900.5; kinds 68/43/36/20) vs the spline: C̄ ≤ 1.4e-9 rel, Ā ≤ 1.5e-9 rel; the cancelling numerator 1 − p_ab C̄ (p_ab exact, C̄ splined) ≤ 4.0e-5 rel (worst z 1100.5). For scale: the mult P_esc run (k→0 numerator changed by ~3.5–6.6 %) moved min Δxₑ by 0.74 %, so a 4e-5 numerator error maps to ≲1e-6 rel in Δxₑ. Negligible; no Δz = 0.5 rerun needed.
- PMHD_PESC_FIX=mult at 2506 pG, ε = −0.1: min Δxₑ −3.994965e-3 (z 1302) vs base −3.965520e-3 (1305); Δz* 0.760803 vs 0.736874. Over-corrects k ≳ 2 Mpc⁻¹ (tables width-converged there; see cbar_width.py) → upper bound only.

## 2026-12-03 Rough recoil bound (PMHD_AB_SCALE = 1.033), 2506 pG, ε = −0.1
- GPU first order (tables_ab1033.npz, meta ab_scale 1.033) + CPU downstream (r07-test, PMHD_AB_SCALE=1.033 in the source).
- min Δxₑ −3.895369e-3 (z 1306) vs GPU baseline −3.965529e-3 (1305): 1.77 % shallower. Δz* 0.717387 vs 0.736876: −0.0195 (−2.6 %).
- ROUGH ESTIMATE: Ā, B̄ scaled uniformly in z and k by the z = 1100 k→0 recoil factor (recoil is +2.4 % at z 1300, +3.3 % at 1100, +3.9 % at 800 in Ā₀; finite-k recoil not computed); C̄, f2bars, P_esc not changed (recoil also raises k→0 P_esc by 2.1 % at z 1300).
- (kind-18 angle average + cont/cc/xe2/visib rerun on ganymede after a neso memory-commit failure; all logs clean.)

## 2026-12-03 (D) Clean local-limit test, 2506 pG, ε = −0.1 (r07/run_variant.sh)
Ā, B̄, C̄ frozen at the k→0 entry (kind 68) in first order (PMHD_FREEZE_AB, PMHD_FREEZE_C) and in the source
(PMHD_FREEZE_AB_SRC, PMHD_FREEZE_C_SRC), plus every per-k f2bar moment column (PMHD_FREEZE_F2).
| run | min Δxₑ (z) | Δz* | max|Δ − local3LA|/max|local3LA| |
|---|---|---|---|
| base | −3.9655e-3 (1305) | 0.7369 | — |
| frozen (Ā, B̄ first order only) | −1.7120e-3 (1328) | 0.4043 | — |
| local_lim (all frozen) | −3.4109e-3 (1272) | 0.7994 | 1.92 % (z 1368) |
| local_lim + PESC_FIX=add (k→0 P_esc = Sobolev) | −3.3868e-3 (1270) | 0.8075 | 0.65 % (z 1156) |
| local 3LA (r07/local3la.py) | −3.3883e-3 (1268) | n/a (xe2 only) | — |
Pointwise ratio local_lim_add / local 3LA: 1.012, 1.011, 1.002, 0.994, 0.989, 0.999, 1.025 at z = 1500 … 900 (step 100).
The RT code in its k→0 limit reproduces the local 3LA to 0.04 % at the minimum once the ±1000 wing artefact is removed;
the residual 1.9 % in local_lim is that artefact. The transport-vs-local gap (base vs local: 17 %) is therefore entirely
the k dependence of the escape kernels (Ā, B̄, C̄, f2bars), not a code inconsistency.

## 2026-12-03 Δxₑ split and visibility pieces, 2506 pG, ε = −0.1 (r07/split.py → data/r07/split_base.log)
Δxₑ = ⟨xₑ⁽²⁾⟩ (= −x1s⁽²⁾, volume mean) + ⟨δ_m δxₑ⟩ (cross), from data/r07/base (production chain; min = published).
z 1400/1300/1200/1100/1000: mean +1.354e-3/+2.402e-3/+2.557e-3/+1.785e-3/+8.18e-4; cross −4.407e-3/−6.365e-3/−5.524e-3/−3.176e-3/−1.265e-3.
The volume-mean ionisation goes UP; the negative Δxₑ (n_e-weighted) is entirely the density–ionisation correlation.
Δz*: full 0.736874 (= stored); ⟨xₑ⁽²⁾⟩ only −1.2951; cross only +2.0611. Variance pieces: dtaurms/2 +0.00060,
dtau–dtaudot cross −0.00035, both +0.00025.
Local 3LA split (r07/local3la.py @ 20bb6ee → data/r07/base/r07_local_split_B2506pG.npz; total bitwise = old file):
z 1400/1300/1268(min)/1200/1100/1000: mean +7.63e-4/+9.71e-4/+1.129e-3/+1.501e-3/+1.495e-3/+8.24e-4;
cross −2.811e-3/−4.258e-3/−4.517e-3/−4.456e-3/−3.001e-3/−1.302e-3; cross/mean −3.68/−4.39/−4.00/−2.97/−2.01/−1.58.

## 2026-12-03 (C) conv variant (width-converged E(k, z), data/r07/dnum, 14 z × 69 k; k→0 dnum = wing deficit w to 3 digits)
2506 pG, ε = −0.1: min Δxₑ −3.980023e-3 (1305), +0.37 % vs base; Δz* 0.740614 (+0.0037). (add +0.09 % / 0.743323;
mult +0.74 % / 0.760803.) Note for Jonathan: r07/NOTE_for_Jonathan.md.

### 2026-12-03 ~10:30 UTC: R07 with the uniform second-order mean photon source sbar zeroed (coordinator, Teja-approved)
- Switch PMHD_SBAR_ZERO=1 in xe2.py (off by default): sbar2 = ftot = fred11 + fproc + fadveclens + fred20 + fdop + fdopbar
  + fv2 + fgrav11 (all on in the validated run) set to 0. Kept: abar2 (A^(2)) and cbar2 (C^(2)) terms, <df00 dxe>, <dfeq dxe>.
- Runs: data/r07/sbar_on (control, reproduces data/r07/base xe2 bit for bit), data/r07/sbar0. xe2 + visib only, on top of
  base's cross_corr/source_fncs/ang_avg (symlinks); split via r07/split.py (logs data/r07/split_sbar_{on,0}.log). Ganymede CPU.
- sbar on/off: min Dxe -3.965520e-3 (1305) / -2.127442e-3 (1387); Dz* 0.736874 / -0.498434.
  z 1300: mean +2.4022e-3 / +4.8992e-3, cross -6.3645e-3 (both), total -3.9623e-3 / -1.4653e-3.
  z 1100: mean +1.7850e-3 / +3.6386e-3, cross -3.1758e-3 (both), total -1.3907e-3 / +4.6290e-4.
- k_max split of sbar (r07/sbar_kcut.py; PMHD_KMAX_MPC hook in splint_reducer, off by default; runs data/r07/kc_K, ftot cut
  at k <= K, x1s2/visib with full cross terms; K above the grid reproduces base ftot exactly). Share of sbar's contribution
  (mean 1300 -2.497e-3, mean 1100 -1.854e-3, Dz* +1.2353) from k <= K [1/Mpc], mean(1300) / mean(1100) / Dz*:
  1e2 0.035/0.078/0.116; 1e3 0.566/0.578/0.607; 1e4 0.892/0.904/0.915; 3e4 0.961/0.965/0.969; 8.7e4 0.988/0.988/0.989;
  1e5 0.991/0.991/0.991 (grid ends at 1.94e5). Log: data/r07/sbar_kcut.log.
