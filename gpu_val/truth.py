"""Tight-tolerance CPU reference for single (bind, kind, theta) modes: solve_ivp Radau (rtol 1e-11, atol 1e-16 x
component scale), same RHS functions as production. Prints the end values and writes the solution on the output grid.
Usage: python gpu_val/truth.py STAGE BIND KIND THETAIND OUTNPY"""
import sys, time, numpy as np
from scipy.integrate import solve_ivp
from pmhd import pars
from pmhd.data.grids import k_grid, theta_grid, load_or_generate_z_arrays, load_or_generate_B0arr
stage, bind, kind, th, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
k = k_grid()[kind]; theta = theta_grid()[th]; B0 = load_or_generate_B0arr()[bind]
zc, zf = load_or_generate_z_arrays()
t0 = time.time()
if stage == "tcr_alf":
    f = lambda z, y: pars.TCalf(z, y, k, theta, B0, pars.xe_full_He); za, zb, y0 = zc[kind], zf[kind], [0, 1]
elif stage == "tcr_mag":
    f = lambda z, y: pars.TCmag(z, y, k, theta, B0, pars.xe_full_He); za, zb, y0 = zc[kind], zf[kind], [0, 0, 0, 1]
elif stage == "saha_alf":
    f = lambda z, y: pars.FSRsahaalf(z, y, k, theta, B0, pars.xesaha_full_He); za, zb, y0 = zf[kind], 600, [0, 1]
elif stage == "saha_mag":
    f = lambda z, y: pars.FSRsahamag_hom(z, y, k, theta, B0, pars.xesaha_full, pars.xesaha_full_He); za, zb, y0 = zf[kind], 600, [0, 0, 0, 1]
# integrate in ln z (as the Saha stage does)
g = lambda s, y: np.asarray(f(np.exp(s), y)) * np.exp(s)
sgrid = np.linspace(np.log(za), np.log(zb), 10**4)
sol = solve_ivp(g, [sgrid[0], sgrid[-1]], y0, method="Radau", rtol=1e-11, atol=1e-18, dense_output=True)
Y = sol.sol(sgrid)
np.save(out, Y)
print(stage, bind, kind, th, "status", sol.status, "nfev", sol.nfev, "time %.1f s" % (time.time() - t0), "end", Y[:, -1])
