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
