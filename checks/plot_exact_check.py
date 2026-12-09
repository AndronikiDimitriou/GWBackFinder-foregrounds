"""Plots of the checks, from saved files (run from the repository root).

1. fig4_fisher_exact_posterior.png: Fig. 4 layout. SBI (bars, std over 20 realisations), MCMC (Table II),
   Fisher (exact method) with and without priors, Fisher of the paper, and at 1e-12 the exact posterior
   and SBI on the same dataset (seed 42).
2. posterior_m12_exact_vs_sbi.png: log10 G mu posterior at 1e-12, exact likelihood (grid) vs SBI vs Fisher.
"""
import glob

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gwbf_foregrounds import stats
from gwbf_foregrounds.plotting.precision import ORANGE, ORANGE_EDGE, _load, _select

FISHER_PAPER = {-16: 1.85e5, -15: 183.78, -14: 68.73, -13: 41.90, -12: 18.81, -11: 7.99, -10: 4.02}
full = _load("results/sbi_fg_summary_with_errors.npz")
mc = np.load("results/mcmc_precision_paper.npz")
fp = np.load("results/fisher_priors_95_intervals.npz")
fc = np.load("results/fisher_95_intervals.npz")
lo, hi = -16, -10
m = _select(full, lo, hi, integers_only=True)
x, p, e = full["logGmu_inj"][m], full["precision_mean"][m], full["precision_std"][m]
g = fp["logGmu_inj"]
k = (g >= lo - 1e-9) & (g <= hi + 1e-9) & np.isclose(g, np.round(g))

# exact posterior and SBI on the same dataset
ex = []
for f in sorted(glob.glob("checks/exact_posterior/grid_exact_logGmu_*.npz")):
    d = np.load(f)
    tag = f.split("grid_exact_")[1][:-4]
    lg = -float(tag.split("_m")[1].replace("p", "."))
    sbi = np.load(f"checks/exact_posterior/sbi_logGmu_samples_{tag}.npy")
    ex.append((lg, float(d["precision"]), stats.precision_from_samples(sbi, lg)[0], d, sbi))

fig, ax = plt.subplots(figsize=(7, 6.5))
ax.bar(x, p, width=0.4, color=ORANGE, edgecolor=ORANGE_EDGE, linewidth=1.2, label="SBI", zorder=1)
km = (mc["logGmu_inj"] >= lo) & (mc["logGmu_inj"] <= hi)
ax.scatter(mc["logGmu_inj"][km], mc["precision"][km], marker="o", s=30, color="red", label="MCMC", zorder=3)
ax.scatter(g[k] - 0.1, fp["precision"][k], marker="*", s=90, color="#149331", edgecolor="black", lw=0.8,
           label="Fisher + priors", zorder=4)
ax.scatter(g[k] - 0.1, fc["precision"][k], marker="*", s=90, color="white", edgecolor="#149331", lw=0.8,
           label="Fisher (no priors)", zorder=4)
xp = np.array(sorted(FISHER_PAPER)); xp = xp[(xp >= lo) & (xp <= hi)]
ax.scatter(xp + 0.1, [FISHER_PAPER[v] for v in xp], marker="x", s=40, color="0.35", label="Fisher (paper)", zorder=4)
if ex:
    ax.scatter([v[0] for v in ex], [v[1] for v in ex], marker="D", s=45, color="black", zorder=5,
               label="exact posterior (1 dataset)")
    ax.scatter([v[0] + 0.12 for v in ex], [v[2] for v in ex], marker="D", s=45, color=ORANGE,
               edgecolor="black", zorder=5, label="SBI, same dataset")
ax.errorbar(x, p, yerr=e, fmt="none", ecolor="black", elinewidth=1.2, capsize=3, capthick=1.2, zorder=10)
ax.set_yscale("log"); ax.set_ylim(3e0, 2e3)
ax.set_xticks(x); ax.set_xticklabels([f"$10^{{{int(v)}}}$" for v in x], fontsize=11)
ax.set_xlabel(r"$G\mu_{\rm inj}$", fontsize=13); ax.set_ylabel(r"$\delta G\mu~\%$", fontsize=13)
ax.grid(axis="y", linestyle="-", alpha=0.3); ax.legend(fontsize=9, loc="upper right")
fig.tight_layout(); fig.savefig("checks/fig4_fisher_exact_posterior.png", dpi=150)
print("saved checks/fig4_fisher_exact_posterior.png")

for lg, pex, psbi, d, sbi in ex:
    i = int(np.argmin(np.abs(g - lg)))
    sdF = float(fp["sigma_logGmu"][i])
    xx = np.linspace(lg - 0.1, lg + 0.12, 400)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(sbi, bins=np.linspace(xx[0], xx[-1], 70), density=True, color=ORANGE, alpha=0.6,
            label=f"SBI, 95% HDI → {psbi:.1f}%")
    ax.plot(d["fine"], d["dens"], "k", lw=1.5, label=f"exact likelihood (grid) → {pex:.1f}%")
    mu = float(d["mean"])
    ax.plot(xx, np.exp(-0.5 * ((xx - mu) / sdF) ** 2) / (sdF * np.sqrt(2 * np.pi)), "--", color="#0072B2",
            label=f"Fisher + priors → {float(fp['precision'][i]):.1f}%")
    ax.axvline(lg, color="r", lw=1, label="injected")
    ax.set_xlim(xx[0], xx[-1]); ax.set_xlabel(r"$\log_{10} G\mu$"); ax.legend(fontsize=8, frameon=False)
    ax.set_title(rf"$G\mu=10^{{{lg:.0f}}}$, one dataset (seed 42)", fontsize=10)
    fig.tight_layout()
    name = f"checks/posterior_m{abs(lg):.0f}_exact_vs_sbi.png"
    fig.savefig(name, dpi=150); print("saved", name)
