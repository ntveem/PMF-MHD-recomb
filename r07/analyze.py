"""R07 sign test: collect Delta x_e(z) at 2506 pG, eps = -0.10 for every variant and k range, print minima, plot.

Reads $OUT/{variant}[_k44]/xe2/xe2_B_2506pG_e-0.1.npy and $OUT/base/r07_local_B2506pG.npz; compares the baseline
with paper_data_plots/manuscript_sync/final_results.npz.  Usage: python r07/analyze.py OUT
"""
import sys
from pathlib import Path
import numpy as np

OUT = Path(sys.argv[1]); REPO = Path(__file__).resolve().parents[1]
z = np.arange(1900, 600, -1)
fr = np.load(REPO / "paper_data_plots/manuscript_sync/final_results.npz")
pub = fr["xe2_B2506pG_all_eps"][9]

curves = {}
for v in ["base", "frozen", "frozen_src", "base_src"]:
    for kr, suf in [("all k", ""), ("k>=7.7/Mpc", "_k44")]:
        f = OUT / (v + suf) / "xe2" / "xe2_B_2506pG_e-0.1.npy"
        if f.exists():
            curves[(v, kr)] = np.load(f)
loc = OUT / "base" / "r07_local_B2506pG.npz"
if loc.exists():
    L = np.load(loc); i = list(L["epsinds"]).index(9)
    curves[("local 3LA", "k>=7.7/Mpc")] = L["local3la"][i]
    curves[("local Saha", "all k")] = L["localsaha"][i]
    curves[("local Saha", "k>=7.7/Mpc")] = L["localsaha_k44"][i]
curves[("published RT (final_results.npz)", "all k")] = pub

print(f"{'curve':36s} {'k range':12s} {'min Delta x_e':>14s} {'z_min':>6s}")
for (v, kr), x in curves.items():
    j = int(np.argmin(x))
    print(f"{v:36s} {kr:12s} {x[j]:14.6e} {z[j]:6d}")
if ("base", "all k") in curves:
    d = curves[("base", "all k")] - pub
    print(f"\nbaseline vs published: max |diff| = {np.abs(d).max():.3e} (relative to |min| {np.abs(d).max()/abs(pub.min()):.2e})")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, kr in zip(axs, ["all k", "k>=7.7/Mpc"]):
        for (v, r), x in curves.items():
            if r == kr:
                ax.plot(z, x, label=v, ls="--" if "local" in v else ("-" if "base" in v or "published" in v else "-."))
        ax.set_title(f"2506 pG, eps = -0.10, {kr}  (PRELIMINARY)"); ax.set_xlabel("z"); ax.legend(fontsize=7)
        ax.invert_xaxis()
    axs[0].set_ylabel(r"$\Delta x_e$")
    plt.tight_layout(); plt.savefig(OUT / "r07_sign_test.png", dpi=130)
    print("saved", OUT / "r07_sign_test.png")
except Exception as e:
    print("plot failed:", e)
