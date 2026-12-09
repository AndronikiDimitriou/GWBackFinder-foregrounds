"""Fisher-matrix forecast of the precision on G mu, for any of the three models.

Two versions (``method=``):

* ``"exact"`` (default): Fisher matrix of the data the simulator actually produces
  (``likelihood.py``): exact mean and 3x3 covariance (AA, EE, TT) of every coarse bin,
  including the noise-weighted log binning and the signal realisation shared by the three
  channels,

      F_ij = sum_k  dmu_k/dtheta_i^T  C_k^-1  dmu_k/dtheta_j .

  Checked against simulations: Cov(score) = F within the Monte Carlo error (``checks/``).

* ``"approx"`` (the paper's first version): channels independent, model at the bin frequency,

      F_ij = N_c * sum_k n_k * sum_{c in AA, EE, TT} dln(Omega_c)/dtheta_i * dln(Omega_c)/dtheta_j .

  It agrees with "exact" to ~1% for log10 G mu <= -13 and is too optimistic above
  (precision ~10% too small at 1e-11, ~15-25% at 1e-10 - 1e-9), because it counts the
  shared signal fluctuation once per channel.

Derivatives with ``jax``. The string spectrum is a table linear in log10 G mu (0.2-dex steps);
at a table point "exact" uses the mean of the left and right slopes (``_fisher_exact``).
Optionally the Gaussian foreground priors are added (``with_priors=True``).
"""
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import data
from .models import get_model
from .physics import lisa
from .spectra import N_CHUNKS, total_signal
from .stats import sigma_to_precision

DEFAULT_GRID = np.arange(-17.0, -9.0 + 0.125, 0.25)
METHODS = ("exact", "approx")


def _prediction(f_GeV, theta_vec, model):
    p = dict(zip(model.param_names, theta_vec))
    sig = total_signal(f_GeV, p, model)
    AA = lisa.h2Omega_noise_AA(f_GeV, p["A_acc"], p["A_p"]) + sig
    TT = lisa.h2Omega_noise_TT(f_GeV, p["A_acc"], p["A_p"]) + sig
    return jnp.stack([AA, AA, TT])          # EE = AA


def prior_fisher(model):
    """Fisher matrix of the Gaussian priors: diag(1/sigma^2) for the foreground amplitudes,
    0 for parameters with uniform priors (log G mu, A_p, A_acc)."""
    m = get_model(model)
    return np.diag([1.0 / m.prior[n][2] ** 2 if m.prior[n][0] == "gaussian" else 0.0
                    for n in m.param_names])


_EXACT_CACHE = {}


def _exact_fns(m):
    if m.name not in _EXACT_CACHE:
        from .likelihood import make_moments

        moments = make_moments(m)
        _EXACT_CACHE[m.name] = (jax.jit(jax.jacfwd(lambda th: moments(th)[0])),
                                jax.jit(lambda th: moments(th)[1]))
    return _EXACT_CACHE[m.name]


def _fisher_exact(m, theta, eps=1e-7):
    """The string table is piecewise linear in log10 G mu: at a table point the slope jumps
    (and which side autodiff takes depends on the jax version). Use the mean of the slopes
    just left and right of theta; elsewhere this equals the derivative."""
    jac_fn, cov_fn = _exact_fns(m)
    e = jnp.zeros(len(theta)).at[0].set(eps)
    J = 0.5 * (np.asarray(jac_fn(theta - e)) + np.asarray(jac_fn(theta + e)))   # (3, K, ndim)
    Ci = np.linalg.inv(np.asarray(cov_fn(theta)))     # (K, 3, 3)
    return np.einsum("cki,kcd,dkj->ij", J, Ci, J)


def _fisher_approx(m, theta, f_obs, n_k):
    f = jnp.asarray(f_obs)
    fid = np.asarray(_prediction(f, theta, m))                           # (3, n_f)
    jac = np.asarray(jax.jacrev(lambda v: _prediction(f, v, m))(theta))  # (3, n_f, ndim)
    dln = jac / fid[:, :, None]
    return N_CHUNKS * np.einsum("k,cki,ckj->ij", np.asarray(n_k), dln, dln)


def fisher_matrix(model, params, f_obs=None, n_k=None, with_priors=False, method="exact"):
    """Fisher matrix at ``params``.

    method="exact" : Fisher of the simulator's data (default; ``f_obs``, ``n_k`` not used).
    method="approx": channels independent, model at the bin frequency (paper's first version).
    with_priors=False: Fisher of the likelihood only.
    with_priors=True : adds the Gaussian foreground priors (``prior_fisher``), the same
                       prior information SBI and MCMC use.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    m = get_model(model)
    theta = jnp.array(m.theta(params))
    if method == "exact":
        F = _fisher_exact(m, theta)
    else:
        if f_obs is None:
            f_obs, n_k = data.frequency_grid(m)
        F = _fisher_approx(m, theta, f_obs, n_k)
    return F + prior_fisher(m) if with_priors else F


def sigma_logGmu(F):
    try:
        var = np.linalg.inv(F)[0, 0]
    except np.linalg.LinAlgError:
        return np.nan
    return float(np.sqrt(var)) if var > 0 else np.nan


def run_fisher(model="full", logGmu_values=DEFAULT_GRID, output_dir=".", output_name=None,
               with_priors=False, method="exact", verbose=True):
    """Fisher precision for each injected log10 G mu. Saves the same keys as
    ``fisher_95_intervals.npz`` / ``fisher_nofg_95_intervals.npz``.
    File names: fisher[_<model>][_priors][_approx]_95_intervals.npz."""
    m = get_model(model)
    f_obs, n_k = data.frequency_grid(m)
    rows = []
    for lg in np.asarray(logGmu_values, float):
        F = fisher_matrix(m, m.fiducial(logGmu=lg), f_obs, n_k, with_priors=with_priors, method=method)
        sig = sigma_logGmu(F)
        prec, lo, hi = sigma_to_precision(sig, lg)
        rows.append(dict(logGmu_inj=lg, sigma_logGmu=sig, lo_logGmu=lo, hi_logGmu=hi,
                         lo_Gmu=10 ** lo, hi_Gmu=10 ** hi, precision=prec, fisher_matrices=F))
        if verbose:
            print(f"[fisher {m.name} {method}] logGmu={lg:6.2f}  sigma={sig:.4f}  precision={prec:.4g} %")
    out = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    out["Gmu_inj"] = 10 ** out["logGmu_inj"]
    out["method"] = np.array(method)
    tag = ("_priors" if with_priors else "") + ("_approx" if method == "approx" else "")
    name = output_name or (f"fisher{tag}_95_intervals.npz" if m.name == "full"
                           else f"fisher_{m.name}{tag}_95_intervals.npz")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    np.savez(path, **out)
    if verbose:
        print(f"Saved -> {path}")
    return out
