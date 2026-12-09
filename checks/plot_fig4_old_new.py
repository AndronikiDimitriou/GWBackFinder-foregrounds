"""Paper Fig. 4 style (SBI bars, MCMC dots, Fisher stars) with old and new (simulator-exact) Fisher."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gwbf_foregrounds.plotting.precision import ORANGE, ORANGE_EDGE, _load, _select

full = _load("results/sbi_fg_summary_with_errors.npz")
mc = np.load("results/mcmc_precision_paper.npz")
fn = np.load("checks/fisher_old_new.npz")
lo, hi = -16, -10
m = _select(full, lo, hi, integers_only=True)
x, p, e = full["logGmu_inj"][m], full["precision_mean"][m], full["precision_std"][m]
g = fn["logGmu"]
k = (g >= lo - 1e-9) & (g <= hi + 1e-9) & np.isclose(g, np.round(g))
dx = 0.12   # small horizontal offset so old/new do not overlap

fig, ax = plt.subplots(figsize=(7, 6.5))
ax.bar(x, p, width=0.4, color=ORANGE, edgecolor=ORANGE_EDGE, linewidth=1.2, label="SBI", zorder=1)
km = (mc["logGmu_inj"] >= lo) & (mc["logGmu_inj"] <= hi)
ax.scatter(mc["logGmu_inj"][km], mc["precision"][km], marker="o", s=30, color="red", label="MCMC", zorder=3)
sets = [("Fisher old + priors", "old_pri", -dx, dict(marker="*", s=90, color="#149331", edgecolor="black")),
        ("Fisher old (no priors)", "old", -dx, dict(marker="*", s=90, color="white", edgecolor="#149331")),
        ("Fisher new + priors", "new_pri", +dx, dict(marker="*", s=90, color="#0072B2", edgecolor="black")),
        ("Fisher new (no priors)", "new", +dx, dict(marker="*", s=90, color="white", edgecolor="#0072B2"))]
for label, key, off, st in sets:
    ax.scatter(g[k] + off, fn[key][k], linewidth=0.8, label=label, zorder=4, **st)
ax.errorbar(x, p, yerr=e, fmt="none", ecolor="black", elinewidth=1.2, capsize=3, capthick=1.2, zorder=10)
ax.set_yscale("log"); ax.set_ylim(3e0, 2e3)
ax.set_xticks(x); ax.set_xticklabels([f"$10^{{{int(v)}}}$" for v in x], fontsize=11)
ax.tick_params(axis="y", labelsize=11)
ax.set_xlabel(r"$G\mu_{\rm inj}$", fontsize=13); ax.set_ylabel(r"$\delta G\mu~\%$", fontsize=13)
ax.grid(axis="y", linestyle="-", alpha=0.3)
ax.legend(fontsize=10, loc="upper right")
fig.tight_layout()
fig.savefig("checks/fig4_fisher_old_vs_new.png", dpi=150); fig.savefig("checks/fig4_fisher_old_vs_new.pdf")
print("saved checks/fig4_fisher_old_vs_new.png/.pdf")
