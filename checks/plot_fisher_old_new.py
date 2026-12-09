"""Old (method="approx") vs new (method="exact") Fisher precision, with SBI and MCMC (Table II)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = np.load("checks/fisher_old_new.npz")      # from results/fisher*_95_intervals.npz (exact / approx)
grid = d["logGmu"]
out = {k: d[k] for k in ("old", "old_pri", "new", "new_pri")}

sbi = np.load("results/sbi_fg_summary_with_errors.npz")
mc = np.load("results/mcmc_precision_paper.npz")
fig, (ax, axr) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3]))
ax.fill_between(sbi["logGmu_inj"], sbi["precision_p16"], sbi["precision_p84"], color="0.85", label="SBI 16–84%")
ax.plot(sbi["logGmu_inj"], sbi["precision_p50"], color="k", lw=1.5, label="SBI median")
ax.plot(mc["logGmu_inj"], mc["precision"], "s", color="#E69F00", ms=6, label="MCMC (Table II)")
ax.plot(grid, out["old"], "--", color="#0072B2", label="Fisher old")
ax.plot(grid, out["old_pri"], "-", color="#0072B2", label="Fisher old + priors")
ax.plot(grid, out["new"], "--", color="#D55E00", label="Fisher new (simulator-exact)")
ax.plot(grid, out["new_pri"], "-", color="#D55E00", label="Fisher new + priors")
ax.set_yscale("log"); ax.set_ylim(3, 3e3); ax.set_ylabel("precision on $G\\mu$ [%]")
ax.axhline(100, color="0.6", lw=0.7, ls=":")
ax.legend(fontsize=8, frameon=False)
axr.plot(grid, np.array(out["new"]) / np.array(out["old"]), "--", color="k", label="no priors")
axr.plot(grid, np.array(out["new_pri"]) / np.array(out["old_pri"]), "-", color="k", label="with priors")
axr.axhline(1, color="0.6", lw=0.7)
axr.set_ylim(0.8, 1.4); axr.set_ylabel("new / old"); axr.set_xlabel("$\\log_{10} G\\mu_{\\rm inj}$")
axr.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig("checks/fisher_old_vs_new.png", dpi=150)
print("saved checks/fisher_old_vs_new.png")
