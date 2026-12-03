"""Delta z_* exactly as analysis/plot_xe2_and_visibility.py (refined_peak, PREREG addendum 17) for visibility-prefactor
files.  The no-field visibility (1300 nested quad integrals) is cached in CACHE.
Usage: python gpu_val/dzstar.py CACHE.npz VISIB.npy [VISIB.npy ...]"""
import sys, os, numpy as np, multiprocessing as mp
from scipy.integrate import quad
from scipy.interpolate import splrep, splev
from scipy.optimize import brentq
from pmhd import cons, pars
zarr = np.arange(1900, 600, -1)
def taudot(z): return -(pars.nh(z) * pars.xe_full(z) * cons.sigmat) / (1 + z)
def taudotinteg(z): return -cons.c * (pars.nh(z) * pars.xe_full(z) * cons.sigmat) / (1 + z) / pars.H(z)
def visib(z): return -taudot(z) * np.exp(-quad(taudotinteg, z, 0)[0])
zarrfine = np.linspace(600, zarr[0], 100000)
def refined_peak(g):
    tck = splrep(zarr[::-1], g[::-1]); i = int(np.argmax(splev(zarrfine, tck)))
    lo, hi = zarrfine[max(i - 1, 0)], zarrfine[min(i + 1, len(zarrfine) - 1)]
    return brentq(lambda zz: splev(zz, tck, der=1), lo, hi, xtol=1e-12)
if __name__ == "__main__":
    cache = sys.argv[1]
    if os.path.exists(cache):
        v = np.load(cache)["visibarr"]
    else:
        with mp.get_context("fork").Pool(min(16, os.cpu_count())) as p:
            v = np.array(p.map(visib, zarr, chunksize=20))
        np.savez(cache, visibarr=v)
    z0 = refined_peak(v)
    print(f"no-field peak z = {z0:.6f}")
    for f in sys.argv[2:]:
        print(f"{f}: Delta z_* = {refined_peak(np.load(f) * v) - z0:.6f}")
