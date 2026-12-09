# Checks of the likelihood and the Fisher forecast

| File | What |
|---|---|
| `check_fisher.py` | derivative in log Gμ: autodiff vs finite differences |
| `check_fisher_sim.py` | Monte Carlo: simulated datasets → score of the exact and the approx likelihood. Exact: Cov(score) = Fisher. Approx: bias and real scatter |
| `check_fisher_sim.log`, `.npz` | result, 150 datasets at log Gμ = −14, −12, −11, −10 |
| `plot_fisher_old_new.py` → `fisher_old_vs_new.png` | Fisher exact vs approx vs Gμ, with SBI and MCMC |
| `plot_fig4_old_new.py` → `fig4_fisher_old_vs_new.png` | the same in the style of Fig. 4 |

Result (150 datasets per point):

| log Gμ | σ Fisher exact | σ from simulations | Cov(score)/F | approx: bias in log Gμ | approx: real σ / its Fisher σ |
|---|---|---|---|---|---|
| −14 | 0.113 | 0.123 | 0.93 | −0.053 (−0.42σ) | 1.10 |
| −12 | 0.031 | 0.033 | 1.02 | −0.013 (−0.37σ) | 1.15 |
| −11 | 0.017 | 0.017 | 1.06 | −0.006 (−0.35σ) | 1.19 |
| −10 | 0.011 | 0.011 | 1.04 | −0.004 (−0.32σ) | 1.24 |

(σ here with the one-sided slope of the string table at these table points; `fisher.py` now uses the mean of left and right slopes.)

Run from the repository root: `PYTHONPATH=src python checks/check_fisher_sim.py 150 checks/check_fisher_sim.npz -14,-12,-11,-10`
