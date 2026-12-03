"""(A): C-bar(k) from the production builder (inhomo_moments.fullk, m = 0, non-reflecting closure) at selected k and
z, as a function of the frequency grid and multipole truncation; P_esc/Sobolev with and without the on-grid profile
mass correction.  Usage: python r07/cbar_conv.py OUT.npz"""
import sys, time, pickle, numpy as np
from scipy.interpolate import splrep, splev, splint
from pmhd import pars, cons
from pmhd.physics import hompsd, inhomo_moments as im
from pmhd.data.grids import k_grid, z_grid
from pmhd.data.tables import tables_dir
karr = k_grid(); zarr = z_grid(); xf = pars.xe_full
kinds = [68, 50, 43, 40, 36]
C = pickle.load(open(tables_dir() / "cbarinterpmaster.pkl", "rb"))
setups = [(1000, 100001, 15), (1000, 200001, 15), (2000, 200001, 15), (4000, 400001, 15), (1000, 100001, 25)]
res = []
for zz in (1300, 1100):
    zi = int(np.argmin(abs(zarr - zz))); pab = pars.pab(zz); t = pars.taus(zz, xf); ps = (1 - np.exp(-t)) / t
    for xmax, n, nm in setups:
        t0 = time.time()
        x = np.linspace(-xmax, xmax, n)
        hold = hompsd.psdHR(x, zarr, zi, pars.taus(zarr, xf), pars.pab(zarr), pars.feq(zarr, xf))
        psd = splrep(x, hold[2])
        _, _, fbar = im.fullk(zarr[zi], karr[kinds], xf, nm, n, psd)
        mass = splint(x[0], x[-1], splrep(x, pars.voigt(x, zz)))
        for j, kd in enumerate(kinds):
            c = fbar[j, 2]
            pe = (1 - pab * c) / (1 + (1 - pab) * c); pe2 = (mass - pab * c) / (1 + (1 - pab) * c)
            tab = splev(zz, C[kd])
            res.append((zz, xmax, n, nm, kd, c, tab, pe / ps, pe2 / ps))
            print(f"z={zz} XMAX={xmax} N={n} nm={nm} kind {kd} k={karr[kd]*cons.mpc:8.3g}/Mpc: Cbar={c:.9f} "
                  f"(table {tab:.9f}, rel {c/tab-1:+.2e})  Pesc/Sob={pe/ps:.5f}  mass-corrected {pe2/ps:.5f}", flush=True)
        print(f"   [{time.time()-t0:.0f} s]", flush=True)
np.savez(sys.argv[1], res=np.array(res))
