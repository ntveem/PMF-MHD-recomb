
### 2026-12-03 00:20 UTC: end to end, 2506 pG, eps -0.10 (GPU first order + unchanged CPU downstream)
GPU job 15992 (bind 10, all 69 k, one GCD, 890 s) -> rsync -> gpu_val/downstream_local.sh on neso (24 procs, ~4 min).
min dxe -3.965529e-3 at z 1305 (published -3.965520e-3, 1305); max |diff| 1.0e-8; Delta z* 0.736876 (published 0.736874).
Independent subagent check pending. Batched 7-field grid: job 16040.
Independent subagent check (2026-12-03 ~00:35 UTC): PASS on all three items. GPU Tfs genuine (none identical to CPU; GPU
writes exact zeros for fully decayed modes, CPU has 1e-11..1e-24 noise there); every downstream stage read PMHD_OUTDIR
(no fallback path exists), all 69 kinds processed, no errors; recomputed min dxe -3.96552885e-3 at 1305 (published
-3.96551993e-3), Delta z* 0.73687622 vs 0.73687412 (|dd| 2.1e-6). Note: aod_44..68 logs show a harmless 0/0
RuntimeWarning at angle_avging_opt_depth.py:96 (entries overwritten, no NaN downstream). Scripts:
/tmp/claude-118805/s/377619774023/scratchpad/e2e_check/.
