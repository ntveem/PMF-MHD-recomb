"""(A)/(B): escape probability from the homogeneous line solution (hompsd.psdHR, the k -> 0 limit of the C-bar basis:
xi = p_ab C_0 with the same operator and boundary conditions) vs the Sobolev value, as a function of the frequency
grid (half-width XMAX Doppler widths, NSTEP points).  P_esc = (1 - xibar)/(1 + p_sc xibar/p_ab).
Also prints the profile mass inside the grid, int_{-XMAX}^{XMAX} phi dx."""
import sys, numpy as np
from scipy.interpolate import splrep, splint
from pmhd import pars, cons
from pmhd.physics import hompsd
from pmhd.data.grids import z_grid
zarr = z_grid(); xf = pars.xe_full
for zz in (1300, 1100):
    zi = int(np.argmin(abs(zarr - zz)))
    tau = pars.taus(zz, xf); pab = pars.pab(zz); psob = (1 - np.exp(-tau))/tau
    print(f"z={zz}: tauS={tau:.4e} pab={pab:.4e} Sobolev P_esc={psob:.5e}", flush=True)
    for xmax, n in [(1000, 100001), (1000, 400001), (2000, 200001), (4000, 400001), (10000, 1000001), (1000, 100001)]:
        x = np.linspace(-xmax, xmax, n)
        xi, xibar, _ = hompsd.psdHR(x, zarr, zi, pars.taus(zarr, xf), pars.pab(zarr), pars.feq(zarr, xf))
        mass = splint(x[0], x[-1], splrep(x, pars.voigt(x, zz)))
        pe = (1 - xibar)/(1 + (1 - pab)*xibar/pab)
        # with the escape measured relative to the profile mass on the grid (removes the truncated-wing deficit)
        pe2 = (mass - xibar)/(1 + (1 - pab)*xibar/pab)
        print(f"   XMAX={xmax:6d} N={n:8d} dx={2*xmax/(n-1):.4f}: 1-xibar={1-xibar:.6e}  1-mass={1-mass:.4e}  P_esc/Sob={pe/psob:.5f}  (mass-xibar)-based P_esc/Sob={pe2/psob:.5f}", flush=True)
