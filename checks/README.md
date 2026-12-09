# Checks of the likelihood and the Fisher forecast

Run from the repository root with `PYTHONPATH=src`.

| File | What |
|---|---|
| `check_fisher.py` | derivative in log Gμ: autodiff vs finite differences |
| `check_fisher_sim.py` | Monte Carlo: simulated datasets → score of the likelihood; Cov(score) = Fisher |
| `check_fisher_sim.log`, `.npz` | result, 150 datasets at log Gμ = −14, −12, −11, −10 |
| `grid_exact.py` | exact marginal posterior of log Gμ on a grid (other 6 parameters integrated with Laplace) |
| `emcee_exact.py` | emcee (`mcmc.run_mcmc`) with the exact likelihood |
| `exact_posterior/` | dataset (seed 42), exact posterior and SBI samples at Gμ = 1e-12 |
| `plot_exact_check.py` | the two plots below |

## Fisher vs simulations (150 datasets per point)

| log Gμ | σ Fisher | σ from simulations | Cov(score)/F |
|---|---|---|---|
| −14 | 0.113 | 0.123 | 0.93 |
| −12 | 0.031 | 0.033 | 1.02 |
| −11 | 0.017 | 0.017 | 1.06 |
| −10 | 0.011 | 0.011 | 1.04 |

The likelihood of the paper's MCMC (channels independent, model at the bin frequency) is biased by
≈ −0.35σ in log Gμ on these datasets and ≈ 10–25% too narrow; `mcmc.run_mcmc` now uses the exact one.

## Exact posterior at Gμ = 1e-12 (one dataset, seed 42)

| | 95% precision |
|---|---|
| Fisher + priors | 26.0% |
| exact posterior | 23.5% |
| SBI, same dataset | 20.9% |
| SBI, mean of 20 datasets | 22.1 ± 1.5% |

The posterior is skewed, so its 95% interval is ~10% narrower than the Gaussian (Fisher) one.
The string spectrum is a table linear in log Gμ (0.2-dex steps); the posterior ridge bends at the
table points, which slows down MCMC samplers.

![](fig4_fisher_exact_posterior.png)
![](posterior_m12_exact_vs_sbi.png)
