"""GPU (JAX) first-order transfer-function stages: TCR, FSR Saha, FSR TLA, batched over (bind, kind, theta).

Same initial conditions, integration ranges and 10^4-point log-spaced output grids as TCR_Tfs.py, FSR_saha_Tfs.py and
FSR_TLA_Tfs.py; outputs in the same layout ((17, ncomp, 10^4) per (bind, kind)).  Tolerances: the production ones by
default (TCR: rtol 1e-7 / atol 1e-9 Alfven, rtol 1e-9 / atol 1e-10 magnetosonic; Saha and TLA: rtol 1e-6 / atol 1e-9),
multiplied by PMHD_GPU_TOL_SCALE.  The TLA stage starts from the Saha solution at z_start = min(1900, z_fs),
interpolated from the Saha output grid by a local cubic (the CPU code uses a cubic spline through the same points).

Usage (validation):  python -m pmhd.gpu.stages TABLES.npz OUTDIR BIND [KIND ...]
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from pmhd import pars
from pmhd.data.grids import k_grid, theta_grid, load_or_generate_z_arrays, load_or_generate_B0arr
from pmhd.gpu.background import Tables
from pmhd.gpu.systems import SYSTEMS
from pmhd.gpu.magnus import make_integrator
from pmhd.gpu import batching
import json

NOUT = 10 ** 4
TOL_SCALE = float(os.environ.get("PMHD_GPU_TOL_SCALE", "1.0"))
TOLS = dict(tcr_alf=(1e-7, 1e-9), tcr_mag=(1e-9, 1e-10), saha_alf=(1e-6, 1e-9), saha_mag=(1e-6, 1e-9),
            tla_alf=(1e-6, 1e-9), tla_mag=(1e-6, 1e-9))


class Pipeline:
    def __init__(self, tables_path):
        self.T = Tables(tables_path)
        self.karr = k_grid(); self.theta = theta_grid()
        self.zcross, self.zfs = load_or_generate_z_arrays()
        self.B0arr = load_or_generate_B0arr()
        i0 = np.argwhere(self.zfs <= 1900)[0, 0]
        self.zstart = np.append(np.full(i0, 1900.0), self.zfs[i0:])
        self._int = {}

    def integrator(self, name):
        if name not in self._int:
            T = self.T; f = SYSTEMS[name]
            rtol, atol = TOLS[name]
            self._int[name] = make_integrator(lambda s, p: f(T, s, p), NOUT, rtol * TOL_SCALE, atol * TOL_SCALE)
        return self._int[name]

    def params(self, binds, kinds):
        """Flattened instances over (bind, kind) pairs x 17 angles."""
        bi = np.repeat(np.asarray(binds), len(self.theta)); ki = np.repeat(np.asarray(kinds), len(self.theta))
        th = np.tile(self.theta, len(binds))
        p = dict(k=jnp.asarray(self.karr[ki]), B=jnp.asarray(pars.Btild(self.B0arr[bi])),
                 mu=jnp.asarray(np.cos(th)), nu=jnp.asarray(np.sin(th)), kind=jnp.asarray(ki, dtype=jnp.int32))
        return p, ki

    def _run(self, name, s0, s1, y0, p):
        h0 = (s1 - s0) / (NOUT - 1)
        ys, nacc, nrej, ok = self.integrator(name)(jnp.asarray(s0), jnp.asarray(s1), jnp.asarray(y0), p, jnp.asarray(h0))
        return ys, nacc, nrej, ok

    def run(self, binds, kinds, stages=("tcr", "saha", "tla")):
        """binds, kinds: equal-length lists of pairs.  Returns dict name -> (batch, ncomp, NOUT) numpy, and stats."""
        p, ki = self.params(binds, kinds)
        b = len(ki); out = {}; stats = {}
        one = lambda *v: np.tile(np.array(v, float), (b, 1))
        for name in [n for st in stages for n in (st + "_alf", st + "_mag")]:
            t0 = time.time()
            if name.startswith("tcr"):
                s0, s1 = np.log(self.zcross[ki]), np.log(self.zfs[ki])
                y0 = one(0, 1) if name.endswith("alf") else one(0, 0, 0, 1)
            elif name.startswith("saha"):
                s0, s1 = np.log(self.zfs[ki]), np.full(b, np.log(600.0))
                y0 = one(0, 1) if name.endswith("alf") else one(0, 0, 0, 1)
            else:
                s0, s1 = np.log(self.zstart[ki]), np.full(b, np.log(600.0))
                src = out["saha_alf" if name.endswith("alf") else "saha_mag"]
                y0 = self.handoff(src, np.log(self.zfs[ki]), np.log(600.0), s0)
                if name.endswith("mag"):
                    xs = pars.xesaha_full(self.zstart[ki])
                    y0 = np.concatenate([y0, (-xs * (1 - xs) / (2 - xs) * y0[:, 0])[:, None]], axis=1)
            ys, nacc, nrej, ok = self._run(name, s0, s1, y0, p)
            ys = np.asarray(ys)                                # (NOUT, batch, n)
            out[name] = np.transpose(ys, (1, 2, 0))
            stats[name] = dict(sec=time.time() - t0, nacc=np.asarray(nacc), nrej=np.asarray(nrej), ok=np.asarray(ok))
        return out, stats

    @staticmethod
    def handoff(Y, s0, s1, st):
        """Local cubic interpolation of Y (batch, n, NOUT) on the uniform grid s0 -> s1 at st (batch,)."""
        u = (st - s0) / (s1 - s0) * (NOUT - 1)
        i = np.clip(np.floor(u).astype(int) - 1, 0, NOUT - 4)
        t = u - i                                               # position relative to node i, in [1, 2] normally
        w = np.stack([-(t - 1) * (t - 2) * (t - 3) / 6, t * (t - 2) * (t - 3) / 2,
                      -t * (t - 1) * (t - 3) / 2, t * (t - 1) * (t - 2) / 6], axis=1)
        b = np.arange(Y.shape[0])
        pts = np.stack([Y[b, :, i + m] for m in range(4)], axis=-1)      # (batch, n, 4)
        return np.einsum("bnm,bm->bn", pts, w)


NCOMP_TOTAL = 2 + 4 + 2 + 4 + 2 + 5      # components stored per instance over the six stages


def run_grid(P, binds, kinds, outdir, budget_gb=16.0, base_bucket=64, write=True, log=print):
    """All first-order stages for the (bind, kind) units given, batched across fields: units sorted by stiffness,
    chunked by a device-memory budget for the stored outputs, padded to geometric buckets.  Writes per-unit files
    (CPU layout) and outdir/run_meta.json.  Returns the metadata."""
    binds = np.asarray(binds); kinds = np.asarray(kinds)
    nth = len(P.theta)
    unit_bytes = nth * NCOMP_TOTAL * NOUT * 8
    cost = batching.stiffness_cost(P.karr, pars.Btild(P.B0arr), kinds, binds)
    chunks = batching.plan(cost, unit_bytes, budget_gb * 1e9)
    buckets = batching.buckets_upto(max(len(c) for c in chunks), base=base_bucket)
    meta = dict(budget_gb=budget_gb, unit_bytes=unit_bytes, buckets=buckets, nunits=int(len(binds)), chunks=[],
                tol_scale=TOL_SCALE, tables=P.T.meta, devices=[str(d) for d in jax.devices()])
    t_all = time.time()
    for ci, idx in enumerate(chunks):
        size = batching.bucket_for(len(idx), buckets)
        pidx, nreal = batching.pad(idx, size)
        t0 = time.time()
        out, stats = P.run(list(binds[pidx]), list(kinds[pidx]))
        dt = time.time() - t0
        if write:
            save({n: a[:nreal * nth] for n, a in out.items()}, list(binds[idx]), list(kinds[idx]), outdir)
        rec = dict(chunk=ci, units=int(nreal), padded=int(size), instances=int(size * nth), sec=dt,
                   cost_range=[float(cost[idx].min()), float(cost[idx].max())],
                   stages={n: dict(sec=st["sec"], max_acc=int(st["nacc"][:nreal * nth].max()),
                                   max_rej=int(st["nrej"][:nreal * nth].max()), ok=bool(st["ok"][:nreal * nth].all()))
                           for n, st in stats.items()})
        meta["chunks"].append(rec)
        log(f"chunk {ci}: {nreal} units ({size} padded, {size*nth} instances) {dt:.1f} s; "
            + " ".join(f"{n}:{v['sec']:.0f}s/{v['max_acc']}" for n, v in rec["stages"].items()))
    meta["total_sec"] = time.time() - t_all
    meta["units_per_sec"] = len(binds) / meta["total_sec"]
    Path(outdir).mkdir(parents=True, exist_ok=True)
    with open(Path(outdir) / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def save(out, binds, kinds, outdir):
    """Write per-(bind, kind) files in the CPU layout under outdir/Tfs/B_{pG}pG/."""
    B0arr = load_or_generate_B0arr(); nth = 17
    names = dict(tcr_alf="TCRalf", tcr_mag="TCRmag", saha_alf="FSRsahaalf", saha_mag="FSRsahamag",
                 tla_alf="FSRTLAalf", tla_mag="FSRTLAmag")
    for j, (bd, kd) in enumerate(zip(binds, kinds)):
        d = Path(outdir) / "Tfs" / f"B_{round(1e12 * B0arr[bd])}pG"; d.mkdir(parents=True, exist_ok=True)
        for n, arr in out.items():
            np.save(d / f"{names[n]}_k{kd}.npy", arr[j * nth:(j + 1) * nth])


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "grid":
    # python -m pmhd.gpu.stages grid TABLES OUTDIR BUDGET_GB BINDSPEC   (BINDSPEC e.g. 0-60 or 10 or 0,10,20)
    tab, outdir, budget, spec = sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
    bl = sorted({int(b) for part in spec.split(",") for b in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1)
                                                                 if "-" in part else [int(part)])})
    print(jax.devices(), flush=True)
    P = Pipeline(tab)
    B, K = np.meshgrid(bl, np.arange(len(P.karr)), indexing="ij")
    meta = run_grid(P, B.ravel(), K.ravel(), outdir, budget_gb=budget, log=lambda m: print(m, flush=True))
    print(f"total {meta['total_sec']:.1f} s, {meta['units_per_sec']:.3f} units/s "
          f"({meta['units_per_sec'] * len(P.theta):.1f} ODE instances/s, 6 stages each)")
    sys.exit(0)

if __name__ == "__main__":
    tab, outdir, bind = sys.argv[1], sys.argv[2], int(sys.argv[3])
    kinds = [int(a) for a in sys.argv[4:]] or list(range(69))
    print(jax.devices(), flush=True)
    P = Pipeline(tab)
    t0 = time.time()
    out, stats = P.run([bind] * len(kinds), kinds)
    for n, s in stats.items():
        print(f"{n:9s} {s['sec']:8.1f} s  steps acc max {s['nacc'].max()} mean {s['nacc'].mean():.0f}  "
              f"rej max {s['nrej'].max()}  ok {s['ok'].all()}", flush=True)
    save(out, [bind] * len(kinds), kinds, outdir)
    print("total", time.time() - t0, "s")
    nth = len(P.theta)
    print("per-kind max accepted steps (over theta):")
    print("kind " + " ".join(f"{n:>9s}" for n in stats))
    for j, kd in enumerate(kinds):
        print(f"{kd:4d} " + " ".join(f"{int(st['nacc'][j*nth:(j+1)*nth].max()):9d}" for st in stats.values()))
    np.savez(Path(outdir) / f"stats_b{bind}.npz", kinds=np.array(kinds), **{n + "_" + q: st[q] for n, st in stats.items() for q in ("nacc", "nrej", "ok")},
             **{n + "_sec": st["sec"] for n, st in stats.items()})
