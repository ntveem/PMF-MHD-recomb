"""(A) at finite k, true grid-width test: inhomo_moments.fullk hard-codes x in [-1000, 1000]; run it with that
linspace widened to +-XMAX (module-local numpy shim; dx fixed at 0.02), C column only matters.  P_esc/Sobolev
mass-corrected (escape counted against the on-grid profile mass)."""
import sys, types, numpy as np
from scipy.interpolate import splrep, splint
from pmhd import pars, cons
from pmhd.physics import hompsd, inhomo_moments as im
from pmhd.data.grids import k_grid, z_grid
karr = k_grid(); zarr = z_grid(); xf = pars.xe_full; kinds = [68, 50, 43, 40, 36]
class Shim(types.ModuleType):
    def __init__(self, xmax): super().__init__("npshim"); self.xmax = xmax
    def __getattr__(self, n): return getattr(np, n)
    def linspace(self, a, b, *args, **kw):
        if a == -1000.0 and b == 1000.0: a, b = -self.xmax, self.xmax
        return np.linspace(a, b, *args, **kw)
for zz in (1300, 1100):
    zi = int(np.argmin(abs(zarr - zz))); pab = pars.pab(zz); t = pars.taus(zz, xf); ps = (1 - np.exp(-t)) / t
    for xmax in (1000, 2000, 4000, 8000):
        n = int(round(2 * xmax / 0.02)) + 1
        im.np = Shim(float(xmax))
        x = np.linspace(-xmax, xmax, n)
        hold = hompsd.psdHR(x, zarr, zi, pars.taus(zarr, xf), pars.pab(zarr), pars.feq(zarr, xf))
        _, _, fbar = im.fullk(zarr[zi], karr[kinds], xf, 15, n, splrep(x, hold[2]))
        mass = splint(x[0], x[-1], splrep(x, pars.voigt(x, zz)))
        line = f"z={zz} XMAX={xmax:5d}:"
        for j, kd in enumerate(kinds):
            c = fbar[j, 2]
            line += f"  k={karr[kd]*cons.mpc:.3g}: {(1-pab*c)/(1+(1-pab)*c)/ps:.4f}/{(mass-pab*c)/(1+(1-pab)*c)/ps:.4f}"
        print(line, "  [raw/mass-corrected]", flush=True)
im.np = np
