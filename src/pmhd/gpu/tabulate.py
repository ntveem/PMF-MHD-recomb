"""Background coefficient tables for the GPU (JAX) first-order transfer-function solvers.

Every z-dependent coefficient of the first-order systems in ``pmhd.pars`` (TCalf, TCmag, FSRsahaalf, FSRsahamag_hom,
FSRTLAalf, FSRTLAmag) is written as a background function of z times a monomial in (k, B0, cos theta, sin theta).
This module evaluates those background functions with the CPU code itself (``pmhd.pars``, so every background switch
such as PMHD_HPRIME_OLD, PMHD_XE_BG_OLD, PMHD_GRAVITY applies unchanged) on a dense uniform grid in s = ln z and stores
not-a-knot cubic-spline pieces, which ``pmhd.gpu.background`` evaluates in JAX.

Decomposition (B = Btild(B0), mu = cos theta, nu = sin theta; d/dz as in pars):
  TCR (x = xe_full_He):
    Phix' = (tA + 3 k^2 tE) Phix + k^2 B^2 mu tQ b                 b' = -mu Phix
    delta' = Theta/3;  Theta' = -k^2 tQ delta + (tA + 4 k^2 tE) Theta - k^2 B^2 nu tQ b
    Phiy' = (tA + 3 k^2 tE) Phiy + k^2 B^2 mu tQ b;               b' = nu Theta - mu Phiy
    tA = -H'/H + R/((1+z)(1+R)),  tE = c (1+z) eta/(H (1+R))  [= c (1+z)^2 eta/(H (1+z)(1+R))],  tQ = c^2/(H^2 (1+R))
  FSR Saha (alf: x = xesaha_full_He; mag: xS = xesaha_full, xSHe = xesaha_full_He):
    drag_X = -H'/H + (H + f_lambda (1-Y) X)/(H (1+z));   fQ = c^2/(H^2 R);   grav = GRAVITY 4 pi G rho_b0 (1+z)/H^2
    Theta' = (grav - k^2 sP) delta + drag Theta - k^2 B^2 nu fQ b
    sP = [(1+fHe+xSHe) - xS(1-xS)/(2-xS)] (1-Y) kB T/(m_H H^2)
  FSR TLA (x = xe_full hydrogen, xHe = xe_full_He):
    Theta' = (grav - k^2 tP) delta + drag Theta - k^2 B^2 nu fQ b + (-k^2 tX) dxe,  tP = xh (1+fHe+xHe) kB T/(m_H H^2),
    tX = xh kB T/(m_H H^2)
    dxe' = e1[kind] Theta + (kappa(k) b1 + e2[kind]) delta + (kappa(k) b2 + e3[kind]) dxe,
    kappa = 1 - Acon/(k(1+z)) atan(k(1+z)/Acon), b1 = B1con/(H(1+z)), b2 = B2con/(H(1+z)),
    e1 = -(1-x) sigB/H,  e2 = (P3LA n_H x^2 alpha_B - (1-x) sigA)/(H(1+z)),
    e3 = (-(1-P3LA) n_H x^2/(1-x) alpha_B + 2 P3LA n_H x alpha_B + 4 f_eq beta_B + sigA)/(H(1+z)).
The derivatives here are d/dz; the solvers integrate in s = ln z (multiply by z).
"""
import os
import pickle
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline, splev

from pmhd import cons, pars
from pmhd.data.tables import tables_dir

# grid in s = ln z.  The background tables cover the whole TCR+FSR span (z from 590 up past neutrino decoupling);
# the per-kind Lyman-alpha tables cover the TLA span z = 600..1900 (with a margin inside the kernel tables' range).
BG_ZMIN, BG_ZMAX, BG_DS = 590.0, 5.0e9, 1.0e-4
KN_ZMIN, KN_ZMAX, KN_DS = 599.0, 1901.0, 1.0e-4

BG_NAMES = ["tA", "tE", "tQ", "dragSahaHe", "fQ", "grav", "sP", "dragTLAHe", "tP", "tX"]
TL_NAMES = ["b1", "b2", "Acon"]   # TLA-range background (B2con diverges where x_e = 1), on the kernel grid
KN_NAMES = ["e1", "e2", "e3"]
AB_SCALE = float(os.environ.get("PMHD_AB_SCALE", "1"))   # rough recoil bound: A-bar, B-bar times this (as tables.ab_scale on r07-test)


def _background(z):
    z = np.asarray(z, dtype=float)
    H = pars.H(z); Hp = pars.Hprime(z); R = pars.R(z)
    Y = cons.yhe; xh = 1 - Y; fhe = Y / (4.0 * (1.0 - Y))
    rhob0 = pars.cosmo.Ob0 * pars.cosmo.critical_density0.value
    kT_m = cons.kb * pars.Tcmb(z) / cons.mh
    xHe_tcr = pars.xe_full_He(z)
    eta = (4 / 45) / (pars.nh(z) * cons.sigmat * xHe_tcr)          # pars.eta(z, xe_full_He)
    xS = pars.xesaha_full(z); xSHe = pars.xesaha_full_He(z)
    xT = pars.xe_full(z); xTHe = pars.xe_full_He(z)
    fl = pars.f_lambda(z)
    out = dict(
        tA=-Hp / H + H * R / (H * (1 + z) * (1 + R)),
        tE=cons.c * (1 + z) ** 2 * eta / (H * (1 + z) * (1 + R)),
        tQ=cons.c ** 2 / (H ** 2 * (1 + R)),
        dragSahaHe=-Hp / H + (H + fl * (1.0 - Y) * xSHe) / (H * (1 + z)),
        fQ=cons.c ** 2 / (H ** 2 * R),
        grav=pars.GRAVITY * 4 * np.pi * cons.G * rhob0 * (1 + z) / H ** 2,
        sP=((1.0 + fhe + xSHe) - xS * (1.0 - xS) / (2.0 - xS)) * (1.0 - Y) * kT_m / H ** 2,
        dragTLAHe=-Hp / H + (H + fl * (1.0 - Y) * xTHe) / (H * (1 + z)),
        tP=xh * (1 + fhe + xTHe) * kT_m / H ** 2,
        tX=xh * kT_m / H ** 2,
    )
    return out


def _tla_background(z):
    z = np.asarray(z, dtype=float)
    H = pars.H(z)
    return dict(b1=pars.B1con(z) / (H * (1 + z)), b2=pars.B2con(z) / (H * (1 + z)), Acon=pars.Acon(z))


def _kernels(z, kind, abar, bbar, cbar, freeze_ab=False, ab_scale=1.0):
    """e1, e2, e3 of FSRTLAmag for one wavenumber index (same expressions as pars.FSRTLAmag)."""
    z = np.asarray(z, dtype=float)
    ka = len(abar) - 1 if freeze_ab else kind
    A = ab_scale * splev(z, abar[ka]); Bb = ab_scale * splev(z, bbar[ka]); C = splev(z, cbar[kind])
    pab = pars.pab(z); H = pars.H(z); x = pars.xe_full(z); nh = pars.nh(z)
    alphab = pars.alphab(z); betab = pars.betab(z)
    pesc = (1 - pab * C) / (1 + (1 - pab) * C)
    P3 = (3 * cons.Alya * pesc + cons.L2s1s) / (3 * cons.Alya * pesc + cons.L2s1s + 4 * betab)
    sigA = 3 * (1 - P3) * cons.Alya * A / (1 + (1 - pab) * C)
    sigB = 3 * (1 - P3) * cons.Alya * Bb / (1 + (1 - pab) * C)
    feq = pars.feq(z, pars.xe_full)
    e1 = -(1 - x) * sigB / H
    e2 = (P3 * nh * x ** 2 * alphab - (1 - x) * sigA) / (H * (1 + z))
    e3 = (-(1 - P3) * nh * (x ** 2 / (1 - x)) * alphab + 2 * P3 * nh * x * alphab + 4 * feq * betab + sigA) / (H * (1 + z))
    return dict(e1=e1, e2=e2, e3=e3)


def _pieces(s, y):
    """not-a-knot cubic spline on the uniform grid s -> coefficients c[4, N-1] (highest power first, scipy PPoly)."""
    return CubicSpline(s, y).c


def build(path, freeze_ab=None):
    """Tabulate and save to `path` (.npz)."""
    if freeze_ab is None:
        freeze_ab = os.environ.get("PMHD_FREEZE_AB", "0") != "0"
    s_bg = np.arange(np.log(BG_ZMIN), np.log(BG_ZMAX) + BG_DS, BG_DS)
    bg = _background(np.exp(s_bg))
    s_kn = np.arange(np.log(KN_ZMIN), np.log(KN_ZMAX) + KN_DS, KN_DS)
    td = tables_dir()
    with open(td / "abarinterpmaster.pkl", "rb") as f: abar = pickle.load(f)
    with open(td / "bbarinterpmaster.pkl", "rb") as f: bbar = pickle.load(f)
    with open(td / "cbarinterpmaster.pkl", "rb") as f: cbar = pickle.load(f)
    nk = len(abar)
    kn = {n: np.zeros((nk, 4, len(s_kn) - 1)) for n in KN_NAMES}
    for kind in range(nk):
        e = _kernels(np.exp(s_kn), kind, abar, bbar, cbar, freeze_ab, AB_SCALE)
        for n in KN_NAMES:
            kn[n][kind] = _pieces(s_kn, e[n])
    meta = dict(bg_s0=s_bg[0], bg_ds=BG_DS, bg_n=len(s_bg), kn_s0=s_kn[0], kn_ds=KN_DS, kn_n=len(s_kn),
                freeze_ab=bool(freeze_ab), ab_scale=AB_SCALE, gravity=float(pars.GRAVITY), tables_dir=str(td),
                env={k: v for k, v in os.environ.items() if k.startswith("PMHD_")})
    np.savez(path, meta=json.dumps(meta),
             **{"bg_" + n: _pieces(s_bg, bg[n]) for n in BG_NAMES},
             **{"kn_" + n: kn[n] for n in KN_NAMES},
             **{"tl_" + n: _pieces(s_kn, v) for n, v in _tla_background(np.exp(s_kn)).items()})
    return path


def check(path, nsample=4000, seed=1):
    """Max relative interpolation error of every table against the CPU functions at random points."""
    d = np.load(path)
    meta = json.loads(str(d["meta"]))
    rng = np.random.default_rng(seed)
    res = {}
    s = rng.uniform(np.log(BG_ZMIN) + 1e-3, np.log(BG_ZMAX) - 1e-3, nsample)
    ref = _background(np.exp(s))
    for n in BG_NAMES:
        c = d["bg_" + n]; i = np.clip(((s - meta["bg_s0"]) / meta["bg_ds"]).astype(int), 0, c.shape[1] - 1)
        t = s - (meta["bg_s0"] + i * meta["bg_ds"])
        v = ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i]
        res[n] = float(np.max(np.abs(v - ref[n]) / np.maximum(np.abs(ref[n]), 1e-300)))
    s2 = rng.uniform(np.log(600.0), np.log(1900.0), nsample)
    ref = _tla_background(np.exp(s2))
    for n in TL_NAMES:
        c = d["tl_" + n]; i = np.clip(((s2 - meta["kn_s0"]) / meta["kn_ds"]).astype(int), 0, c.shape[1] - 1)
        t = s2 - (meta["kn_s0"] + i * meta["kn_ds"])
        v = ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i]
        res[n] = float(np.max(np.abs(v - ref[n]) / np.maximum(np.abs(ref[n]), 1e-300)))
    td = Path(meta["tables_dir"])
    with open(td / "abarinterpmaster.pkl", "rb") as f: abar = pickle.load(f)
    with open(td / "bbarinterpmaster.pkl", "rb") as f: bbar = pickle.load(f)
    with open(td / "cbarinterpmaster.pkl", "rb") as f: cbar = pickle.load(f)
    s = rng.uniform(np.log(600.0), np.log(1900.0), nsample // 4)
    for kind in [0, 20, 40, 68]:
        e = _kernels(np.exp(s), kind, abar, bbar, cbar, meta["freeze_ab"], meta.get("ab_scale", 1.0))
        for n in KN_NAMES:
            c = d["kn_" + n][kind]; i = np.clip(((s - meta["kn_s0"]) / meta["kn_ds"]).astype(int), 0, c.shape[1] - 1)
            t = s - (meta["kn_s0"] + i * meta["kn_ds"])
            v = ((c[0, i] * t + c[1, i]) * t + c[2, i]) * t + c[3, i]
            scale = np.max(np.abs(e[n]))
            res[f"{n}[{kind}]"] = float(np.max(np.abs(v - e[n])) / scale)
    return res


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "gpu_tables.npz"
    build(p)
    for k, v in check(p).items():
        print(f"{k:14s} max rel err {v:.2e}")
