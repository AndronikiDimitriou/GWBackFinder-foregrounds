"""Likelihood that matches the simulator (``physics.lisa.generate_lisa_mock_data_matrix``).

The simulator, per fine frequency i and channel c (AA, EE, TT):
    D_c,i = S_i U_S,i + N_c,i U_c,i ,   U ~ Gamma(N_c, 1)/N_c ,   U_S shared by the 3 channels,
then coarse-grains: f < 1 mHz kept as is; above, log bins averaged with weights 1/Omega_noise_c.

So the coarse data in bin k have exactly
    mean  mu_c,k  = sum_i w_c (S + N_c) / sum_i w_c
    cov   C_cd,k  = [sum_i w_c w_d S^2 + delta_cd sum_i w_c^2 N_c^2] / (N_c sum_i w_c sum_i w_d)
and the likelihood is the Gaussian with this mean and covariance (3x3 per bin, channels
correlated through the shared signal). With the exact first two moments its score has zero
mean at the truth, so it is unbiased; checked against simulations in ``checks/``.

The approximate likelihood of ``mcmc.py`` (model at the bin frequency, channels independent,
1/3 Gaussian + 2/3 log-normal) is biased by about -0.35 sigma in log10 G mu on this simulator.
"""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .models import get_model
from .physics import lisa
from .spectra import N_CHUNKS, total_signal


@lru_cache(maxsize=1)
def _binning():
    """Fine grid and the simulator's (fixed) bin assignment."""
    g2h = lisa.units["GeV_to_Hz"]
    f_fine = np.asarray(lisa.defaultlisaparams["f_lisa"])
    f_hz = f_fine * g2h
    fc = lisa.defaultlisaparams["f_coarse"] * g2h
    idx_lo = np.where((f_hz >= 3e-5) & (f_hz < fc[0]))[0]
    idx_hi = np.where((f_hz >= fc[0]) & (f_hz <= fc[-1]))[0]
    edges = np.logspace(np.log10(fc[0]), np.log10(fc[-1]), lisa.defaultlisaparams["N_macro"] + 1)
    b = np.digitize(f_hz[idx_hi], edges) - 1
    valid = (b >= 0) & (b < len(edges) - 1)
    nb = len(edges) - 1
    b_safe = np.where(valid, b, 0)
    keep = np.bincount(b_safe[valid], minlength=nb) > 0     # the simulator drops empty bins
    return dict(f_fine=f_fine, idx_lo=idx_lo, idx_hi=idx_hi, seg=b_safe, valid=valid.astype(float),
                nb=nb, keep=keep, n_obs=len(idx_lo) + int(keep.sum()))


def make_moments(model):
    """theta (model order) -> (mean (3, K), covariance (K, 3, 3)) of the simulator's coarse data."""
    m = get_model(model)
    B = _binning()
    f = jnp.asarray(B["f_fine"])
    f_hi = f[B["idx_hi"]]
    idx_lo, idx_hi = B["idx_lo"], B["idx_hi"]
    seg, vmask, keep, nb = jnp.asarray(B["seg"]), jnp.asarray(B["valid"]), B["keep"], B["nb"]
    total_signal(f[:4], m.fiducial(logGmu=-12.0), m)       # build the string-table cache outside jit

    def bsum(x):
        return jax.ops.segment_sum(x * vmask, seg, num_segments=nb)[keep]

    def moments(theta):
        p = {**m.fixed, **dict(zip(m.param_names, theta))}
        S = total_signal(f, p, m)
        nA = lisa.h2Omega_noise_AA(f, p["A_acc"], p["A_p"])          # as the simulator: full grid
        nT = lisa.h2Omega_noise_TT(f, p["A_acc"], p["A_p"])
        wA = 1.0 / lisa.h2Omega_noise_AA(f_hi, p["A_acc"], p["A_p"])  # weights: >= 1 mHz slice
        wT = 1.0 / lisa.h2Omega_noise_TT(f_hi, p["A_acc"], p["A_p"])
        Sh, W, Nh = S[idx_hi], (wA, wA, wT), (nA[idx_hi], nA[idx_hi], nT[idx_hi])
        sw = [bsum(w) for w in W]
        mu_hi = jnp.stack([bsum(W[c] * (Sh + Nh[c])) / sw[c] for c in range(3)])
        C_hi = jnp.stack([jnp.stack([
            (bsum(W[c] * W[d] * Sh ** 2) + (c == d) * bsum(W[c] ** 2 * Nh[c] ** 2)) / (sw[c] * sw[d])
            for d in range(3)]) for c in range(3)]) / N_CHUNKS
        Sl, Nl = S[idx_lo], (nA[idx_lo], nA[idx_lo], nT[idx_lo])
        mu_lo = jnp.stack([Sl + Nl[c] for c in range(3)])
        C_lo = jnp.stack([jnp.stack([Sl ** 2 + (c == d) * Nl[c] ** 2 for d in range(3)])
                          for c in range(3)]) / N_CHUNKS
        mu = jnp.concatenate([mu_lo, mu_hi], axis=1)
        C = jnp.concatenate([C_lo, C_hi], axis=2).transpose(2, 0, 1)
        return mu, C

    return moments


def make_log_likelihood(model, D_AA, D_EE, D_TT):
    """Exact (Gaussian, simulator-moment) log-likelihood theta -> float, JAX-differentiable."""
    if len(D_AA) != _binning()["n_obs"]:
        raise ValueError("data do not have the simulator's coarse frequency grid")
    moments = make_moments(model)
    D = jnp.stack([jnp.asarray(D_AA), jnp.asarray(D_EE), jnp.asarray(D_TT)])

    def loglike(theta):
        mu, C = moments(jnp.asarray(theta))
        r = (D - mu).T[:, :, None]                                   # (K, 3, 1)
        L = jnp.linalg.cholesky(C)
        z = jax.scipy.linalg.solve_triangular(L, r, lower=True)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diagonal(L, axis1=1, axis2=2)))
        return -0.5 * jnp.sum(z ** 2) - 0.5 * logdet

    return loglike
