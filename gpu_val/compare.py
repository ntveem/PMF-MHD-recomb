"""Compare GPU and CPU first-order outputs for one field: per stage/component, max |gpu - cpu| over z and theta,
relative to max |cpu| of that component over z (per theta), and the end-point value used downstream."""
import sys, numpy as np
from pathlib import Path
gdir, cdir = Path(sys.argv[1]), Path(sys.argv[2]); kinds = [int(a) for a in sys.argv[3:]]
names = ["TCRalf", "TCRmag", "FSRsahaalf", "FSRsahamag", "FSRTLAalf", "FSRTLAmag"]
for k in kinds:
    for n in names:
        fg, fc = gdir / f"{n}_k{k}.npy", cdir / f"{n}_k{k}.npy"
        if not (fg.exists() and fc.exists()): continue
        g, c = np.load(fg), np.load(fc)
        sc = np.abs(c).max(axis=2, keepdims=True); sc[sc == 0] = 1
        rel = np.abs(g - c) / sc                       # (17, ncomp, NOUT)
        worst = rel.max(axis=(0, 2)); endrel = (np.abs(g[..., -1] - c[..., -1]) / sc[..., 0]).max(axis=0)
        print(f"k{k:2d} {n:11s} max rel diff per comp {np.array2string(worst, precision=1, floatmode='maxprec')}  "
              f"end {np.array2string(endrel, precision=1)}")
