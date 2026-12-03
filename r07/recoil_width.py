"""Follow-up 1: recoil on/off at grid half-widths 1000 and 4000, with and without on-grid renormalisation of the
Voigt profile (phi -> phi / int_grid phi).  k -> 0 kernels from the same discretisation as hompsd/fullk (column C,
Neumann red, Dirichlet blue), with the recoil drift eta = h nu_Lya Delta_H/(k_B T) in the Fokker-Planck flux
phi (f' + eta f) (as in the earlier scratch check fp2.py).  Prints Abar0, Cbar0, P_esc/Sobolev and the recoil
changes."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.interpolate import splrep, splint, splev
from pmhd import pars, cons
xf = pars.xe_full
def run(z, xmax, n, eta, renorm):
    X = np.linspace(-xmax, xmax, n); DX = X[1] - X[0]
    tau = pars.taus(z, xf); feq = pars.feq(z, xf); fplus = pars.fbb(np.array([0.0]), np.array([z]), 0)[0]
    pab = pars.pab(z); psc = 1 - pab
    phi = pars.voigt(X, z); mass = splint(X[0], X[-1], splrep(X, phi))
    if renorm: phi = phi / mass
    pm = (phi[:-1] + phi[1:]) / 2; j = np.arange(1, n - 1); c = tau * psc / (2 * DX)
    ab = np.zeros((3, n))
    ab[0, j + 1] = 1 + c * pm[j] * (1 + eta * DX / 2)
    ab[1, j] = -1 + c * (pm[j] * (-1 + eta * DX / 2) - pm[j - 1] * (1 + eta * DX / 2)) - tau * pab * DX * phi[j]
    ab[2, j - 1] = -c * pm[j - 1] * (-1 + eta * DX / 2)
    ab[1, 0] = -1; ab[0, 1] = 1; ab[1, -1] = 1
    def solve(rhs, blue):
        b = np.zeros(n); b[1:-1] = rhs; b[-1] = blue; return solve_banded((1, 1), ab, b)
    avg = lambda g: splint(X[0], X[-1], splrep(X, g * phi))
    u = solve(-tau * DX * phi[1:-1], 0.0); C0 = avg(u)
    v = solve(np.zeros(n - 2), fplus); vb = avg(v)
    fbar = (feq * C0 + vb) / (1 + psc * C0); f = (feq - psc * fbar) * u + v
    a = solve(splev(X, splrep(X, f), der=1)[1:-1] * DX, 0.0); A0 = avg(a)
    pe = (1 - pab * C0) / (1 + psc * C0); ps = (1 - np.exp(-tau)) / tau
    return A0, C0, pe / ps, mass
for z in (800.0, 1100.0, 1300.0):
    eta = cons.h * cons.nuly * pars.Deltah(z) / (cons.kb * pars.Tcmb(z)); tau = pars.taus(z, xf)
    print(f"z={z:.0f}: eta={eta:.3e}  a={pars.a(z):.3e}  tauS={tau:.3e}  x_crit=tauS*a/pi={tau*pars.a(z)/np.pi:.3e} Doppler widths", flush=True)
    for xmax, n in ((1000, 100001), (4000, 400001)):
        for renorm in (False, True):
            r0 = run(z, xmax, n, 0.0, renorm); r1 = run(z, xmax, n, eta, renorm)
            print(f"   XMAX={xmax} renorm={renorm!s:5s}: no recoil A0={r0[0]:.6e} Pesc/Sob={r0[2]:.5f} | recoil A0={r1[0]:.6e} "
                  f"Pesc/Sob={r1[2]:.5f} | recoil/none: A0 {r1[0]/r0[0]-1:+.4%}  Pesc {r1[2]/r0[2]-1:+.4%}  (1+psc C0) {(1+(1-pars.pab(z))*r1[1])/(1+(1-pars.pab(z))*r0[1])-1:+.2e}", flush=True)
