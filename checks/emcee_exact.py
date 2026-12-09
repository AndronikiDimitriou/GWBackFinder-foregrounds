"""emcee (mcmc.run_mcmc) with the exact likelihood on CPU, one injected log10 G mu.
Run: JAX_PLATFORMS=cpu PYTHONPATH=src python checks/emcee_exact.py -12"""
import sys, time
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from gwbf_foregrounds import data, mcmc, stats

LG = float(sys.argv[1])
tag = data.tag_from_logGmu(LG)
ds = data.Dataset.load(f"checks/exact_posterior/dataset_{tag}_seed42.npz")
t0 = time.time()
S, logp, tau, burn = mcmc.run_mcmc(ds, output_file=f"checks/exact_posterior/emcee_exact_{tag}.npz",
                                   start_logGmu=LG, min_tau_multiple=20, likelihood="exact", progress=True)
prec, lo, hi = stats.precision_from_samples(S[:, 0], LG)
fp = np.load("results/fisher_priors_95_intervals.npz")
i = int(np.argmin(np.abs(fp["logGmu_inj"] - LG)))
print(f"\nlogGmu={LG}  emcee exact: n={len(S)} tau={np.round(tau,1)} burn={burn}  mean={S[:,0].mean():.4f} sd={S[:,0].std():.4f}"
      f"  95% HDI=[{lo:.4f},{hi:.4f}]  precision={prec:.2f}%  | Fisher+priors exact={fp['precision'][i]:.2f}%"
      f"  ({(time.time()-t0)/60:.0f} min)", flush=True)
