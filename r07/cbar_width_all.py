"""Width-converged escape numerator for all 69 k at one z: num(k) = 1 - p_ab Cbar(k) from inhomo_moments.fullk on
x in [-XMAX, XMAX] (dx 0.02; module-local linspace shim) for XMAX = 1000 (production), 4000, 8000; the converged
value is the 1/XMAX extrapolation 2 num(8000) - num(4000).  Kinds in chunks of 8 (memory). Saves dnum(k) = num(1000) - num(inf) at this z.
Usage: python r07/cbar_width_all.py Z OUTDIR"""
import sys, types, numpy as np
from scipy.interpolate import splrep
from pmhd import pars
from pmhd.physics import hompsd, inhomo_moments as im
from pmhd.data.grids import k_grid, z_grid
karr = k_grid(); zarr = z_grid(); xf = pars.xe_full
zz = float(sys.argv[1]); out = sys.argv[2]; zi = int(np.argmin(abs(zarr - zz)))
class Shim(types.ModuleType):
    def __init__(self, xmax): super().__init__("npshim"); self.xmax = xmax
    def __getattr__(self, n): return getattr(np, n)
    def linspace(self, a, b, *args, **kw):
        if a == -1000.0 and b == 1000.0: a, b = -self.xmax, self.xmax
        return np.linspace(a, b, *args, **kw)
pab = pars.pab(zarr[zi]); num = {}
for xmax in (1000, 4000, 8000):
    n = int(round(2 * xmax / 0.02)) + 1; im.np = Shim(float(xmax)); x = np.linspace(-xmax, xmax, n)
    hold = hompsd.psdHR(x, zarr, zi, pars.taus(zarr, xf), pars.pab(zarr), pars.feq(zarr, xf))
    tck = splrep(x, hold[2]); del hold
    cb = np.concatenate([im.fullk(zarr[zi], karr[i:i + 8], xf, 15, n, tck)[2][:, 2] for i in range(0, len(karr), 8)])
    num[xmax] = 1 - pab * cb
    print(zz, xmax, "done", flush=True)
ninf = 2 * num[8000] - num[4000]
np.savez(f"{out}/dnum_z{int(zz)}.npz", z=zarr[zi], dnum=num[1000] - ninf, num1000=num[1000], num4000=num[4000], num8000=num[8000])
