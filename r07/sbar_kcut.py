"""Cumulative k_max contribution of the uniform second-order photon source sbar (= ftot) to R07 (2506 pG, eps = -0.1).
Runs data/r07/kc_K: ftot with every k-integral cut at k <= K Mpc^-1 (PMHD_KMAX_MPC), x1s^(2)/visibility with the full
cross terms; sbar_on / sbar0 = full / zero sbar.  x1s^(2) is linear in sbar, so the sbar share of the volume mean
<x_e^(2)> = -pref x1s^(2) below K is (mean_K - mean_0)/(mean_full - mean_0); same ratio for Delta z*.
Usage: python r07/sbar_kcut.py DATA_R07 NOFIELD_CACHE"""
import sys, pickle, numpy as np
sys.path.insert(0, "/home/tejaswi/Work/pmf-gpu/linear-gpu-port/gpu_val"); from dzstar import refined_peak
D, CACHE = sys.argv[1], sys.argv[2]; t = "B_2506pG_e-0.1"; zarr = np.arange(1900, 600, -1)
v = np.load(CACHE)["visibarr"]; z0 = refined_peak(v)
from pmhd import cons; from pmhd.data.grids import eps_grid
e = eps_grid()[9]; pref = abs(e) / 4 * (1e3 * cons.mpc / (2 * np.pi)) ** e
cross = pref * pickle.load(open(f"{D}/base/cross_corr/cross_corr_{t}.pkl", "rb"))["deltamxecross"]
def get(run):
    xe2 = np.load(f"{D}/{run}/xe2/xe2_{t}.npy"); return xe2 - cross, refined_peak(np.load(f"{D}/{run}/visib/visib_{t}.npy") * v) - z0
m0, d0 = get("sbar0"); mf, df = get("sbar_on")
f = np.load(f"{D}/base/source_fncs/ftot_{t}.npy")
print(f"sbar contribution: mean(1300) {mf[600]-m0[600]:+.4e}, mean(1100) {mf[800]-m0[800]:+.4e}, Dz* {df-d0:+.6f}")
print("  k_max [1/Mpc]   ftot(1300)/full  ftot(1100)/full   mean(1300)   mean(1100)   Dz*")
for K in ("1e2", "1e3", "1e4", "3e4", "8.7e4", "1e5"):
    m, d = get(f"kc_{K}"); fk = np.load(f"{D}/kc_{K}/source_fncs/ftot_{t}.npy")
    print(f"  {K:>8s}        {fk[600]/f[600]:8.4f}         {fk[800]/f[800]:8.4f}       "
          f"{(m[600]-m0[600])/(mf[600]-m0[600]):8.4f}     {(m[800]-m0[800])/(mf[800]-m0[800]):8.4f}   {(d-d0)/(df-d0):8.4f}")
print(f"  {'full':>8s}        {1:8.4f}         {1:8.4f}       {1:8.4f}     {1:8.4f}   {1:8.4f}")
