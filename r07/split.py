"""Split of Delta x_e at 2506 pG, eps = -0.1 (transport, data/r07/base = production chain, matches final_results.npz)
into the volume-mean term <x_e^(2)> = -x1s^(2) and the density-ionization cross term <delta_m dx_e>, and the visibility
shift with pieces removed.  Post-processing only (no new runs): xe2.py saves pref*(-x1s2 + deltamxecross), so
<x_e^(2)> = xe2 - pref*deltamxecross.  Visibility exactly as visib_integ.py:
  g/g0 = (1 + xe2/xe_He - dtaudtaudotcross) exp(-dtau2[xe2] + dtaurms/2),  dtau2 = int c n_H xe2 sigma_T/(H(1+z)) dz.
Usage: python r07/split.py RUNDIR NOFIELD_CACHE"""
import sys, pickle, numpy as np
from scipy.interpolate import splrep, splint
from pmhd import pars, cons
from pmhd.data.grids import eps_grid
sys.path.insert(0, "/home/tejaswi/Work/pmf-gpu/linear-gpu-port/gpu_val"); from dzstar import refined_peak
D, CACHE = sys.argv[1], sys.argv[2]
zarr = np.arange(1900, 600, -1); e = eps_grid()[9]; Lam = 1e3 * cons.mpc; pref = abs(e) / 4 * (Lam / (2 * np.pi)) ** e
xe2 = np.load(f"{D}/xe2/xe2_B_2506pG_e-0.1.npy")
cc = pickle.load(open(f"{D}/cross_corr/cross_corr_B_2506pG_e-0.1.pkl", "rb"))
cross = pref * cc["deltamxecross"]; mean = xe2 - cross
print(f"min Delta x_e {xe2.min():.6e} at z {zarr[xe2.argmin()]}")
print("   z    <x_e^(2)>     <delta dx_e>    total       cross/mean   cross/total")
for zz in (1500, 1400, 1300, 1305, 1200, 1100, 1000, 900):
    i = 1900 - zz
    print(f"{zz:5d} {mean[i]:+.4e}  {cross[i]:+.4e}  {xe2[i]:+.4e}  {cross[i]/mean[i]:+.4f}     {cross[i]/xe2[i]:+.4f}")
print(f"min <x_e^(2)> {mean.min():.6e} at z {zarr[mean.argmin()]};  min cross {cross.min():.6e} at z {zarr[cross.argmin()]}")
dtaurms = pref * np.load(f"{D}/cross_corr/dtaurms_B_2506pG.npy")[:, 9]
dtdc = pref * np.load(f"{D}/cross_corr/dtaudtaudotcross_B_2506pG.npy")[:, 9]
def dtau(x):
    f = (cons.c * pars.nh(zarr) * x * cons.sigmat / pars.H(zarr) / (1 + zarr))[::-1]; t = splrep(zarr[::-1], f)
    return np.array([splint(zarr[-1], zz, t) for zz in zarr])
v = np.load(CACHE)["visibarr"]; z0 = refined_peak(v); xHe = pars.xe_full_He(zarr)
def dz(x, var=True, crossv=True):
    g = (1 + x / xHe - (dtdc if crossv else 0)) * np.exp(-dtau(x) + (dtaurms / 2 if var else 0))
    return refined_peak(g * v) - z0
stored = refined_peak(np.load(f"{D}/visib/visib_B_2506pG_e-0.1.npy") * v) - z0
full = dz(xe2)
print(f"Delta z*: stored visib {stored:.6f}; recomputed full {full:.6f}")
print(f"  (c) <x_e^(2)> only (cross term dropped in prefactor and in tau): {dz(mean):.6f}")
print(f"      cross term only: {dz(cross):.6f}")
a = dz(xe2, var=False); b = dz(xe2, crossv=False); c = dz(xe2, var=False, crossv=False)
print(f"  (d) without dtaurms/2: {a:.6f} (contrib {full-a:+.6f}); without dtau-dtaudot cross: {b:.6f} (contrib {full-b:+.6f}); "
      f"without both: {c:.6f} (contrib {full-c:+.6f})")
print(f"      at z*: dtaurms/2 = {dtaurms[1900-1090]/2:.3e}, dtaudtaudotcross = {dtdc[1900-1090]:.3e}, xe2/xe_He = {xe2[1900-1090]/xHe[1900-1090]:.3e}")
