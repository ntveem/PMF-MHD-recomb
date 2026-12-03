# PMF-MHD-recomb (d8f7f36): truncated Voigt wings in the Lyα escape tables

*Draft for Teja to send. All line numbers refer to d8f7f36. Every number below has been reproduced, and the scripts are
listed at the end.*

## 1. What's wrong

The line problem behind the moment tables is solved on x ∈ [−1000, 1000] Doppler widths:
- `firstOmoments_and_secondO_soln_PRD_fullk.py:73` (the grid passed to `hompsd.psdHR`);
- `inhomo_moments.py:28, 146, 268, …` (8 sites, e.g. `fullk`);
- `cross_corr_and_source_fncs.py:78`.

The Voigt profile, however, is normalised over the whole line: `pars.py:115–120` calls
`scipy.special.voigt_profile`. So a fraction

  w(z) = 1 − ∫₋₁₀₀₀¹⁰⁰⁰ φ(x; z) dx ≈ 2a/(π·1000) = 5.04e-7 (z = 1300), 5.48e-7 (z = 1100)

of the emission profile lies off the grid. The escape numerator E = 1 − p_ab C̄ is a ~1e5 cancellation
(p_ab C̄ ≈ 0.99999), and it effectively counts that off-grid mass as escaped. E appears at:
- `pars.py:553` (FSRTLAmag) and `pars.py:645` (FSRTLAmag_Tb);
- `source_assembly.py:121, 128, 135` (α/β/γ_eq in `build_abg`);
- `source_assembly.py:505` (pesc2 in `solve_x1squad`).

This isn't physical. A red-wing photon at |x| = 1000 still faces an optical depth of about τ_S·a/(π·1000) ≫ 1, so it is
reabsorbed. It escapes only beyond x_crit ≈ τ_S·a/π:

| z | x_crit (Doppler widths) |
|---|---|
| 1300 | 9.1e4 |
| 1100 | 1.55e5 |
| 800 | 1.36e5 |

## 2. Size: P_esc/Sobolev at k → 0

The ratio should be 1. Measured from the tables' own solver:

| z | table (±1000) |
|---|---|
| 900 | 1.0070 |
| 1100 | 1.0365 |
| 1300 | 1.0658 |
| 1500 | 1.0178 |

At z = 1300 the error falls off as 1/width, and renormalising φ on the grid removes it:

| half-width | 1000 | 2000 | 4000 | 8000 | 1000 with φ renormalised on the grid |
|---|---|---|---|---|---|
| P_esc/Sobolev | 1.0658 | 1.0329 | 1.0165 | 1.0083 | 1.00000 ± 1e-5 (z 900–1500) |

What it doesn't depend on:
- Grid resolution: dx = 0.02 → 0.005 changes it by 6e-5.
- Number of moments: nm 15 → 25, no change.
- The stored tables reproduce the solver at the z nodes to 1e-16.
- Spline interpolation in z is not the issue either: ≤ 4e-5 in E at half-integer z.

## 3. Finite k

Only k ≲ 2 Mpc⁻¹ is affected. With the grid widened (dx 0.02), raw P_esc/Sobolev at z = 1300:

| k (Mpc⁻¹) | ±1000 | ±2000 | ±4000 | ±8000 |
|---|---|---|---|---|
| 0.03 | 1.0658 | 1.0329 | 1.0165 | 1.0083 (→ 1) |
| 1.94 | 1.0691 | 1.0445 | 1.0416 | 1.0416 |
| 9.7 | 1.1223 | 1.1218 | 1.1218 | 1.1218 |
| 48.7 | 1.3613 | 1.3613 | 1.3613 | 1.3613 |

At z = 1100 the pattern is the same:
- k→0 1.0365 → 1;
- 1.94: 1.0377 → 1.0197;
- 9.7: 1.0592 → 1.0582;
- 48.7: unchanged.

At k ≳ 1 Mpc⁻¹ a far-wing photon does physically leave the perturbation: one Doppler width of redshift ≈ 4.6 kpc comoving
at z = 1300, so ±1000 widths ≈ 4.6 Mpc. There, the production C̄(k) is converged to ≤ 5e-4 in P_esc, and the
k-dependence of P_esc (1.12 at 9.7 Mpc⁻¹, 1.36 at 48.7) is real non-local escape.

## 4. Effect on the published numbers (B₀ = 2506 pG, ε = −0.1, full pipeline)

| variant | min Δx_e (z) | Δz* |
|---|---|---|
| published / production | −3.96552e-3 (1305) | 0.73687 |
| **width-converged E(k, z)** (k-dependent correction from ±1000/4000/8000 with 1/width extrapolation; k → 0 value for pesc2) | **−3.98002e-3 (1305), +0.37 %** | **0.74061, +0.0037 (+0.5 %)** |
| bound: subtract w at all k ("add") | −3.96926e-3 (1304), +0.09 % | 0.74332 |
| bound: rescale E at all k by the k → 0 factor ("mult") | −3.99497e-3 (1302), +0.74 % | 0.76080 |

So at the published field the correction is sub-percent. Over the full grid it hasn't been computed. The GPU port can do
it once the tables are rebuilt.

The transport-vs-local result stands. With all kernels frozen at k → 0 and the wing fix applied, the RT pipeline
reproduces the local 3LA:
- min Δx_e −3.3868e-3 vs −3.3883e-3 (0.04 %);
- the largest gap over the curve is 0.65 % of the peak.

Without the fix that gap is 1.9 %.

## 5. Fix options

1. Renormalise φ on the solver grid (φ → φ/∫_grid φ). At k → 0 this gives P_esc/Sobolev = 1.00000. It is implemented as a
   builder option (`--phi-renorm`, GPU table builder); whether it reproduces the width-converged finite-k values is being
   checked.
2. Widen the grid. 1/width convergence is slow at k → 0 (still 0.8 % at ±8000), but it is the physically right
   finite-k treatment.
3. Correct E directly. For example, subtract the width-converged ΔE(k, z) (what the "width-converged" row above does),
   or subtract w(z) at k → 0 and in pesc2 only.

## 6. Separate item: He electrons missing in single_mode_source

`single_mode_source.py:179` passes `(xesaha_full, xesaha_full)` and `:188` passes `(xe_full, xe_full)` into the
He-inclusive slots. Production passes `xesaha_full_He` / `xe_full_He` (`FSR_saha_Tfs.py:81`, `FSR_TLA_Tfs.py:112`).

The effect: Thomson drag and pressure miss the He electrons (~8 % of n_e at z ≈ 2400). Single-mode clumping at
k = 77 Mpc⁻¹ comes out +12 % at z = 2400 and +2.5 % at z = 1300. This was found by an independent 3D cross-check, which
agrees to ≤ 2e-4 once the He-inclusive functions are used.

No published figure goes through `solve_first_order`: the paper numbers come from the production `FSR_*_Tfs.py`.

## 7. FYI, not a bug: atomic recoil

The line solve has no recoil term. Adding the Fokker–Planck recoil drift raises Ā₀:
- by +2.41 % at z = 1300, +3.28 % at 1100 and +3.86 % at 800;
- the result is grid-width converged.

This closes the 3–4 % gap between the repo kernels and the 2015 (VH15) tables at z = 800–1150 to within −0.9 … +0.3 %
(mean −0.08 %).

With the current flat-blackbody equilibrium and blue boundary, recoil leaves a spurious source at z ≳ 1400. The tilted
zero-flux state f_bb(0)·e^(−ηx) is being implemented.

## Scripts (branch r07-test, github.com/ntveem/PMF-MHD-recomb fork)

- Width tests: `r07/pesc_check.py`, `r07/cbar_width.py`, `r07/cbar_width_all.py`.
- Wing deficit and P_esc fixes (switch `PMHD_PESC_FIX=add|mult|conv`, off by default): `src/pmhd/pars.py`
  `pesc_numerator`.
- Full-pipeline runs: `r07/run_variant.sh`.
- Δz*: `gpu_val/dzstar.py` (gpu-port).
- Local-limit test: `PMHD_FREEZE_{AB,C,AB_SRC,C_SRC,F2}`.
- Recoil: `r07/recoil_width.py`, `r07/vh15_recoil.py`.
