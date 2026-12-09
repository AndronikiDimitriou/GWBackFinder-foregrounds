"""Exact marginal posterior of log10 G mu on a grid (CPU), one injected log10 G mu.

For each log10 G mu on a fine grid: maximise the exact log posterior (likelihood.py + FULL prior)
over the other 6 parameters and integrate them out with the Laplace approximation:
    log p(lg | D) = max_others log post - 1/2 log det H_others + const.
The string table is linear in log10 G mu between points 0.2 apart, so the posterior ridge bends
at table points; the grid resolves this exactly. At fixed G mu the other 6 parameters are smooth.
Run: JAX_PLATFORMS=cpu PYTHONPATH=src python checks/grid_exact.py -12
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

from gwbf_foregrounds import data, fisher, likelihood, stats  # noqa: E402
from gwbf_foregrounds.models import FULL as M  # noqa: E402

LG = float(sys.argv[1])
tag = data.tag_from_logGmu(LG)
ds = data.Dataset.load(f"checks/exact_posterior/dataset_{tag}_seed42.npz")
ll = likelihood.make_log_likelihood(M, ds.D_AA, ds.D_EE, ds.D_TT)
names = M.param_names
gmu = np.array([M.prior[n][1] if M.prior[n][0] == "gaussian" else 0.0 for n in names])
gsd = np.array([M.prior[n][2] if M.prior[n][0] == "gaussian" else np.inf for n in names])


def log_post(th):
    return ll(th) - 0.5 * jnp.sum(jnp.where(jnp.isfinite(gsd), ((th - gmu) / gsd) ** 2, 0.0))


th0 = np.array(M.theta(ds.params))
F = fisher.fisher_matrix(M, ds.params, with_priors=True)
L6 = np.linalg.cholesky(np.linalg.inv(F[1:, 1:]))        # whitening of the 6 others at fixed G mu


def full(lg, z, x0):
    return jnp.concatenate([jnp.array([lg]), jnp.asarray(x0) + jnp.asarray(L6) @ z])


vg = jax.jit(jax.value_and_grad(lambda z, lg, x0: -log_post(full(lg, z, x0))))
hess6 = jax.jit(jax.hessian(lambda x, lg: log_post(jnp.concatenate([jnp.array([lg]), x]))))

t0 = time.time()
sd_f = np.sqrt(np.linalg.inv(F)[0, 0])
grid = list(np.arange(LG - 3 * sd_f, LG + 3 * sd_f + 1e-12, sd_f / 20))
rows = {}


def evaluate(lg, x_start):
    x0 = np.array(x_start, float)
    res = minimize(lambda z: tuple(np.asarray(a, float) for a in vg(jnp.asarray(z), lg, x0)),
                   np.zeros(6), jac=True, method="L-BFGS-B", options=dict(maxiter=300, gtol=1e-7))
    x = x0 + L6 @ res.x
    H = -np.asarray(hess6(jnp.asarray(x), lg))
    sign, logdet = np.linalg.slogdet(H)
    rows[lg] = (-res.fun - 0.5 * logdet if sign > 0 else np.nan, x, res.success)
    return x


def sweep(points, x_start):
    x = x_start
    for k, lg in enumerate(points):
        x = evaluate(lg, x)
        if k % 10 == 0:
            print(f"  lg={lg:.4f}  log p={rows[lg][0]:.2f}  ok={rows[lg][2]}  ({time.time()-t0:.0f}s)", flush=True)


# start at the injected value, sweep down and up (warm starts)
mid = int(np.argmin(np.abs(np.array(grid) - LG)))
sweep(grid[mid::-1], th0[1:])
sweep(grid[mid + 1:], rows[grid[mid]][1])
# extend until the edges are negligible (log p 12 below the peak)
step = sd_f / 20
for side in (-1, 1):
    while True:
        g = np.array(sorted(rows)); lp = np.array([rows[x][0] for x in g])
        edge = g[0] if side < 0 else g[-1]
        if rows[edge][0] < np.nanmax(lp) - 12:
            break
        sweep([edge + side * step * (i + 1) for i in range(10)], rows[edge][1])

g = np.array(sorted(rows)); lp = np.array([rows[x][0] for x in g])
fine = np.linspace(g[0], g[-1], 20001)
dens = np.exp(np.interp(fine, g, lp - np.nanmax(lp)))
dens /= np.trapezoid(dens, fine)
mean = np.trapezoid(fine * dens, fine)
sd = np.sqrt(np.trapezoid((fine - mean) ** 2 * dens, fine))
# 95% HDI: highest-density threshold
order = np.argsort(dens)[::-1]
cum = np.cumsum(dens[order]) * (fine[1] - fine[0])
sel = fine[order[: np.searchsorted(cum, 0.95) + 1]]
lo, hi = sel.min(), sel.max()
prec = float(stats.precision(lo, hi, LG))
fp = np.load("results/fisher_priors_95_intervals.npz")
i = int(np.argmin(np.abs(fp["logGmu_inj"] - LG)))
np.savez(f"checks/exact_posterior/grid_exact_{tag}.npz", logGmu=g, logp=lp, fine=fine, dens=dens,
         precision=prec, hdi=np.array([lo, hi]), mean=mean, sd=sd)
print(f"\nlogGmu={LG}  grid exact: {len(g)} points, all converged={all(rows[x][2] for x in g)}"
      f"  mean={mean:.4f} sd={sd:.4f}  95% HDI=[{lo:.4f},{hi:.4f}]  precision={prec:.2f}%"
      f"  | Fisher+priors={fp['precision'][i]:.2f}%  ({(time.time()-t0)/60:.1f} min)",
      flush=True)
