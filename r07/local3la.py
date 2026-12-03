"""R07 sign test: the local perturbed-3LA (dashed) and local Saha (dotted) curves of Figure 07 at one field.

Same computation as analysis/plot_xe2_and_visibility.py (the `fullavg` block and the `xesaha2` line), restricted to
one bind and the eps values asked for, reading the transfer functions from PMHD_OUTDIR. Writes
$PMHD_OUTDIR/r07_local_B{pG}pG.npz with z, local3la[eps], localsaha[eps].

Usage: PMHD_OUTDIR=... python r07/local3la.py BIND EPSIND [EPSIND ...]
"""
import os, sys, time
from pathlib import Path
import multiprocessing as mp
import numpy as np
from scipy.integrate import odeint
from scipy.interpolate import splrep, splev, splint

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from pmhd import pars, cons
from pmhd.data.grids import k_grid, eps_grid, z_grid, load_or_generate_B0arr
Lambda = 1e3 * cons.mpc   # as in analysis/plot_xe2_and_visibility.py

DATA = Path(os.environ["PMHD_OUTDIR"])
bind = int(sys.argv[1]); epsinds = [int(a) for a in sys.argv[2:]]
epsarr = eps_grid(); B0arr = load_or_generate_B0arr(); karr = k_grid(); zarr = z_grid()
pg = round(1e12 * B0arr[bind])
xe_full = pars.xe_full; xesaha_full = pars.xesaha_full
eps_mod = 0.1; NK_LOC = 44; NTHETA = 17
zgrid_loc = np.logspace(np.log10(1900), np.log10(600), 10**4)
thetaarr_full = np.linspace(0, np.pi, 33)
kLamb = 2 * np.pi / Lambda

Bdir = DATA / f"Tfs/B_{pg}pG"
Hgrid_loc = pars.H(zgrid_loc[::-1])
deltaspl = {}; Thetaspl = {}
for kind in range(NK_LOC):
    tcr_b_end = np.load(Bdir / f"TCRmag_k{kind}.npy")[:, 3, -1]
    tla = np.load(Bdir / f"FSRTLAmag_k{kind}.npy")
    for t in range(NTHETA):
        deltaspl[kind, t] = splrep(zgrid_loc[::-1], tcr_b_end[t] * tla[t, 0][::-1])
        Thetaspl[kind, t] = splrep(zgrid_loc[::-1], Hgrid_loc * tcr_b_end[t] * tla[t, 1][::-1])


# pars.RHSsobpert2 calls delta(z, kind, bind, thetaind); the bind slot is unused here (one field)
def deltafunc(z, kind, b, t):
    return splev(z, deltaspl[kind, t])


def Thetafunc(z, kind, b, t):
    return splev(z, Thetaspl[kind, t])


def solve(args):
    kind, t = args
    xp = odeint(pars.RHSsobpert2, xe_full(1900), zarr, args=(eps_mod, deltafunc, Thetafunc, kind, 0, t)).flatten()
    xm = odeint(pars.RHSsobpert2, xe_full(1900), zarr, args=(-eps_mod, deltafunc, Thetafunc, kind, 0, t)).flatten()
    return kind, t, xp, xm


print("local 3LA ODEs", time.ctime(), flush=True)
xeplus = np.zeros((NK_LOC, 33, len(zarr))); xeminus = np.zeros_like(xeplus); deltafull = np.zeros_like(xeplus)
nproc = int(os.environ.get("PMHD_NPROC", "16"))
with mp.get_context("fork").Pool(nproc) as pool:
    for kind, t, xp, xm in pool.imap_unordered(solve, [(k, t) for k in range(NK_LOC) for t in range(NTHETA)], chunksize=4):
        xeplus[kind, t] = xp; xeminus[kind, t] = xm
for kind in range(NK_LOC):
    for t in range(NTHETA):
        deltafull[kind, t] = deltafunc(zarr, kind, 0, t)
for i in range(NTHETA):
    xeplus[:, 32 - i] = xeplus[:, i]; xeminus[:, 32 - i] = xeminus[:, i]; deltafull[:, 32 - i] = deltafull[:, i]
xefullhold = (1 + eps_mod * deltafull) * xeplus + (1 - eps_mod * deltafull) * xeminus - 2 * xe_full(zarr)[None, None, :]
# split (2026-12-03): volume-mean part x+ + x- - 2 xbar  and density-ionisation cross part eps delta (x+ - x-)
xemeanhold = xeplus + xeminus - 2 * xe_full(zarr)[None, None, :]
xecrosshold = eps_mod * deltafull * (xeplus - xeminus)
print("theta=pi/2 node finite:", bool(np.all(np.isfinite(xefullhold[:, 16]))), flush=True)

def thetabar(h):
    out = np.zeros((NK_LOC, len(zarr)))
    for zind in range(len(zarr)):
        for kind in range(NK_LOC):
            out[kind, zind] = splint(thetaarr_full[0], thetaarr_full[-1],
                                     splrep(thetaarr_full, np.sin(thetaarr_full) * h[kind, :, zind]))
    return out
fullbar = thetabar(xefullhold); meanbar = thetabar(xemeanhold); crossbar = thetabar(xecrosshold)

# local Saha (dotted): needs deltamdeltambar_saha at this bind for all k
import pickle
dmm = np.zeros((len(karr), len(zarr)))
for kind in range(len(karr)):
    with open(DATA / f"ang_avg/saha/B_{pg}pG/ang_avg_k{kind}.pkl", "rb") as f:
        dmm[kind] = pickle.load(f)["deltamdeltambar"]

out = dict(z=zarr, epsinds=np.array(epsinds), eps=epsarr[epsinds])
loc = []; sah = []; sah44 = []; locm = []; locc = []
for ei in epsinds:
    e = epsarr[ei]
    fa = np.zeros(len(zarr)); dr = np.zeros(len(zarr)); dr44 = np.zeros(len(zarr)); fm = np.zeros(len(zarr)); fc = np.zeros(len(zarr))
    for zind in range(len(zarr)):
        fh = splrep(karr[:NK_LOC][::-1], karr[:NK_LOC][::-1] ** (e - 1) * fullbar[::-1, zind])
        fa[zind] = abs(e) / (4 * kLamb ** e) * splint(karr[NK_LOC], karr[0], fh)
        for arr, bar in ((fm, meanbar), (fc, crossbar)):
            arr[zind] = abs(e) / (4 * kLamb ** e) * splint(karr[NK_LOC], karr[0],
                                                          splrep(karr[:NK_LOC][::-1], karr[:NK_LOC][::-1] ** (e - 1) * bar[::-1, zind]))
        sp = splrep(np.flip(karr), np.flip(karr ** (e - 1) * dmm[:, zind]))
        dr[zind] = abs(e) / 4 * (Lambda / (2 * np.pi)) ** e * splint(karr[-1], karr[0], sp)
        dr44[zind] = abs(e) / 4 * (Lambda / (2 * np.pi)) ** e * splint(karr[NK_LOC], karr[0], sp)
    loc.append(fa / 2 / eps_mod ** 2); locm.append(fm / 2 / eps_mod ** 2); locc.append(fc / 2 / eps_mod ** 2)
    xs = xesaha_full(zarr)
    sah.append(-xs * dr * (1 - xs) / (2 - xs) ** 3)
    sah44.append(-xs * dr44 * (1 - xs) / (2 - xs) ** 3)
# local3la: k >= karr[44] only (as Fig 07); localsaha: all k (as Fig 07); localsaha_k44: k >= karr[44]
out["local3la"] = np.array(loc); out["localsaha"] = np.array(sah); out["localsaha_k44"] = np.array(sah44)
out["fullbar"] = fullbar; out["local3la_mean"] = np.array(locm); out["local3la_cross"] = np.array(locc)
fn = DATA / f"r07_local{os.environ.get('PMHD_LOCAL_TAG', '')}_B{pg}pG.npz"
np.savez(fn, **out)
print("saved", fn, time.ctime())
