"""Recoil-on A0bar vs the VH15 (2015) kernel tables at z = 800-1150 (VH15 z nodes), k -> 0.
A_ship: shipped d8f7f36 table, kind 68 (k = 0.0307/Mpc, flat regime), recoil off.
Recoil factor R(z) = A0(eta)/A0(0) from the k -> 0 line solve on the table grid (+-1000, 100001; blue boundary f_bb(0),
as PMHD_HOMPSD_BB_CENTER=1), eta = h nu_Lya Delta_H/(k_B T_CMB) -- the solve that matches the GPU recoil tables'
kind-68 A0 to 7 digits (builder, tables_8435_recoil).  VH15: Abar.dat at its smallest k (0.01/Mpc), read-only.
Usage: python r07/vh15_recoil.py VH15_DIR"""
import sys, pickle, numpy as np
from scipy.interpolate import splev
sys.path.insert(0, "/tmp/claude-118805/s/377619774023/scratchpad/abar_check")
from fp2 import kernels0                       # k -> 0 Fokker-Planck line solve with recoil drift eta
from pmhd import pars, cons
from pmhd.data.tables import tables_dir
D = sys.argv[1]
with open(D + "/Abar.dat") as f: h = f.readline()
zs = np.array([float(t.replace("z=", "")) for t in h.split()[2:]]); a = np.loadtxt(D + "/Abar.dat"); kv = a[:, 0]; A = a[:, 1:]
i0 = int(np.argmin(kv)); A_ship = pickle.load(open(tables_dir() / "abarinterpmaster.pkl", "rb"))[68]
print(f"VH15 k = {kv[i0]:.3g}/Mpc;  repo kind 68")
print("   z     ship/VH   recoil R   recoil-on/VH   residual")
res = []
for z in zs[(zs >= 799) & (zs <= 1151)]:
    j = int(np.argmin(abs(zs - z))); xe = pars.xe_full
    tau = pars.taus(z, xe); feq = pars.feq(z, xe); f0 = pars.fbb(np.array([0.0]), np.array([z]), 0)[0]
    eta = cons.h * cons.nuly * pars.Deltah(z) / (cons.kb * pars.Tcmb(z))
    R = kernels0(z, tau, feq, f0, eta=eta)[0] / kernels0(z, tau, feq, f0, eta=0.0)[0]
    s = splev(z, A_ship) / A[i0, j]; res.append((z, s, R, s * R))
    print(f"{z:7.1f}  {s:.4f}    {R:.4f}     {s*R:.4f}      {s*R-1:+.4f}")
r = np.array(res); print(f"residual recoil-on/VH - 1: mean {np.mean(r[:,3]-1):+.4f}, range [{np.min(r[:,3]-1):+.4f}, {np.max(r[:,3]-1):+.4f}]; "
                        f"recoil-off: mean {np.mean(r[:,1]-1):+.4f}, range [{np.min(r[:,1]-1):+.4f}, {np.max(r[:,1]-1):+.4f}]")
