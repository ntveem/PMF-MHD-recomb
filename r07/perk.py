"""R07 follow-up: per-k Delta x_e integrands, transport (RT) vs local 3LA, at 2506 pG (bind 10).

RT per k: the production assembly (source_assembly.assemble_at_z / assemble_dop_at_z / assemble_cont_at_z and
solve_x1squad) with the single-mode reducer at k = karr[kind], fed with the production theta-averaged bars
(ang_avg/TLA, int_0^pi sin(theta) dtheta measure) -- via single_mode_source.single_mode_xe2.  The x1s^(2) ODE is linear
in its sources, so int dk k^(eps-1) [per-k xe2] is the power-spectrum xe2.
Local per k: fullbar[kind]/(2 eps_mod^2) from r07/local3la.py (same theta measure, same k weight).
Also the FIRST-order check: local linear response (x_e(+e) - x_e(-e))/(2e) of pars.RHSsobpert2 vs RT FSRTLAmag dxe.

Usage: PMHD_OUTDIR=.../data/r07/base python r07/perk.py OUT.npz KIND [KIND ...]
"""
import os, sys, pickle, time
from pathlib import Path
import multiprocessing as mp
import numpy as np
from scipy.integrate import odeint
from scipy.interpolate import splrep, splev
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "src"))
from pmhd import pars
from pmhd.data.grids import k_grid, z_grid
from pmhd.data.tables import tables_dir
from pmhd.physics.source_assembly import unpack_f2bars
from pmhd.physics.single_mode_source import single_mode_xe2

D = Path(os.environ["PMHD_OUTDIR"]); out = sys.argv[1]; kinds = [int(a) for a in sys.argv[2:]]
karr = k_grid(); zarr = z_grid(); pg = 2506
# moments at the requested nodes (exact table columns, no k interpolation)
moms = {kd: [None] * len(zarr) for kd in kinds}
for zind in range(len(zarr)):
    tab = [pickle.load(open(tables_dir() / f"f2bars_dict/f2bars_{m}_dict_zch_{zind}.pkl", "rb")) for m in ("m0", "m1", "p1")]
    full = unpack_f2bars(*tab)
    for kd in kinds:
        moms[kd][zind] = {key: (float(np.asarray(v).ravel()[0]) if np.asarray(v).size == 1 else np.array([np.asarray(v)[kd]]))
                          for key, v in full.items()}
print("moments loaded", time.ctime(), flush=True)

def rt(kd):
    bars = pickle.load(open(D / f"ang_avg/TLA/B_{pg}pG/ang_avg_k{kd}.pkl", "rb"))
    r = single_mode_xe2(karr[kd], zarr, bars, moms_per_z=moms[kd], verbose=False)
    keep = {k: r[k] for k in ("xe2", "x1s2", "fred11", "fproc", "fadveclens", "fred20", "ftot", "cont", "fdop", "fdopbar", "fv2", "fgrav11")}
    keep.update({"cc_" + k: v for k, v in r["cross_corr"].items()})
    return kd, keep

# first-order local response at theta index t (no eps_mod cancellation issues: small amplitude)
zgrid_loc = np.logspace(np.log10(1900), np.log10(600), 10**4)
def first(args):
    kd, t = args
    Bdir = D / f"Tfs/B_{pg}pG"
    b = np.load(Bdir / f"TCRmag_k{kd}.npy")[t, 3, -1]; tla = np.load(Bdir / f"FSRTLAmag_k{kd}.npy")[t]
    H = pars.H(zgrid_loc[::-1])
    ds = splrep(zgrid_loc[::-1], b * tla[0][::-1]); ts = splrep(zgrid_loc[::-1], H * b * tla[1][::-1])
    dl = lambda z, *a: splev(z, ds); th = lambda z, *a: splev(z, ts)
    e = 1e-3
    xp = odeint(pars.RHSsobpert2, pars.xe_full(1900), zarr, args=(e, dl, th, kd, 0, t)).ravel()
    xm = odeint(pars.RHSsobpert2, pars.xe_full(1900), zarr, args=(-e, dl, th, kd, 0, t)).ravel()
    rt1 = splev(zarr, splrep(zgrid_loc[::-1], b * tla[4][::-1]))
    return kd, t, (xp - xm) / (2 * e), rt1, splev(zarr, ds)

with mp.get_context("fork").Pool(int(os.environ.get("PMHD_NPROC", "8"))) as pool:
    fo = pool.map(first, [(kd, t) for kd in kinds for t in (0, 8, 15)])
    res = dict(pool.map(rt, kinds))
L = np.load(D / f"r07_local_B{pg}pG.npz")
save = dict(z=zarr, kinds=np.array(kinds), k=karr[kinds], local=np.array([L["fullbar"][kd] / (2 * 0.1 ** 2) for kd in kinds]))
for key in res[kinds[0]]:
    save["rt_" + key] = np.array([res[kd][key] for kd in kinds])
save["fo_kind_theta"] = np.array([(a, b) for a, b, *_ in fo]); save["fo_local"] = np.array([f[2] for f in fo])
save["fo_rt"] = np.array([f[3] for f in fo]); save["fo_delta"] = np.array([f[4] for f in fo])
np.savez(out, **save)
print("saved", out, time.ctime())
