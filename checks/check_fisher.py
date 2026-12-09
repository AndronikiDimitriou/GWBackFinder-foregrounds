"""Checks of the Fisher forecast (fisher.py).

1. Derivatives: jacrev vs central finite differences in logGmu (table is linear in 0.2-dex steps).
2. Monte Carlo: simulate N datasets at the truth, compute the score of the MCMC likelihood,
   J = Cov(score). Sandwich sigma = sqrt[(H^-1 J H^-1)_00], H = Fisher. If the likelihood
   matches the simulator, J = H and sandwich = Fisher.
   Done twice: with the simulator as is (shared signal U_S across AA/EE/TT) and with an
   independent signal draw per channel.
Run: JAX_PLATFORMS=cpu PYTHONPATH=src python checks/check_fisher.py [N]
"""
import sys
import time

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

jax.config.update("jax_enable_x64", True)

from gwbf_foregrounds import data, fisher  # noqa: E402
from gwbf_foregrounds.models import FULL as M  # noqa: E402
from gwbf_foregrounds.physics import lisa  # noqa: E402
from gwbf_foregrounds.spectra import N_CHUNKS  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
LOGGMU = [-14.0, -12.5, -11.0]
f_obs, n_k = data.frequency_grid(M)
f = jnp.asarray(f_obs)
w = jnp.asarray(N_CHUNKS * n_k)

_orig_gen = lisa.generate_lisa_mock_data


def gen_independent(frequencies, h2Omega_GW_total, A_acc, A_p, key=1, N_chunks=N_CHUNKS):
    """Same as lisa.generate_lisa_mock_data but an independent signal draw per channel."""
    key = jr.PRNGKey(key) if isinstance(key, int) else key
    fr = jnp.asarray(frequencies)
    S = jnp.asarray(h2Omega_GW_total)
    nA = lisa.h2Omega_noise_AA(fr, A_acc, A_p)
    nT = lisa.h2Omega_noise_TT(fr, A_acc, A_p)
    ks = jr.split(key, 6)
    g = [jr.gamma(k, a=float(N_chunks), shape=fr.shape) / N_chunks for k in ks]
    return (jnp.zeros_like(S), S * g[0] + nA * g[1], S * g[2] + nA * g[3], S * g[4] + nT * g[5])


def loglike(th, D):
    """MCMC likelihood (mcmc.make_vectorized_log_posterior)."""
    return jnp.sum(w * (-0.5 * ((D - fisher._prediction(f, th, M)) / fisher._prediction(f, th, M)) ** 2 / 3.0
                        - 0.5 * jnp.log(fisher._prediction(f, th, M) / D) ** 2 * 2.0 / 3.0))


score = jax.jit(jax.grad(loglike))


def sig0(C):
    return float(np.sqrt(C[0, 0]))


# ---------------------------------------------------------------- 1. derivatives
print("== 1. d ln Omega / d logGmu: jacrev vs central differences ==")
for lg in LOGGMU + [-10.0]:
    th = jnp.array(M.theta(M.fiducial(logGmu=lg)))
    F = fisher.fisher_matrix(M, M.fiducial(logGmu=lg), f_obs, n_k, method="approx")
    out = [f"logGmu={lg:6.2f}  sigma(jacrev)={sig0(np.linalg.inv(F)):.5f}"]
    fid = np.asarray(fisher._prediction(f, th, M))
    jac = np.asarray(jax.jacrev(lambda v: fisher._prediction(f, v, M))(th)) / fid[:, :, None]
    for h in (0.01, 0.1, 0.2):
        e = jnp.zeros(M.ndim).at[0].set(h)
        d = (np.log(np.asarray(fisher._prediction(f, th + e, M)))
             - np.log(np.asarray(fisher._prediction(f, th - e, M)))) / (2 * h)
        jf = jac.copy()
        jf[:, :, 0] = d
        Ff = N_CHUNKS * np.einsum("k,cki,ckj->ij", n_k, jf, jf)
        out.append(f"h={h}: {sig0(np.linalg.inv(Ff)):.5f}")
    print("  " + "  ".join(out))

# ---------------------------------------------------------------- 2. Monte Carlo
print(f"\n== 2. Monte Carlo sandwich, N={N} datasets per case ==")
P = fisher.prior_fisher(M)
for sim_name, gen in (("shared U_S (as is)", _orig_gen), ("independent signal", gen_independent)):
    lisa.generate_lisa_mock_data = gen
    for lg in LOGGMU:
        t0 = time.time()
        params = M.fiducial(logGmu=lg)
        th = jnp.array(M.theta(params))
        _, fc, res = lisa.generate_lisa_mock_data_matrix([params] * N, key=1234, special_arg_dict=M.special_arg_dict)
        assert len(fc) == len(f_obs)
        S = np.array([np.asarray(score(th, jnp.stack([jnp.asarray(r["data"][c]) for c in ("D_AA", "D_EE", "D_TT")])))
                      for r in res])
        J = np.cov(S.T)
        H = fisher.fisher_matrix(M, params, f_obs, n_k, method="approx")
        Hi = np.linalg.inv(H)
        Hp = np.linalg.inv(H + P)
        s_f, s_s = sig0(Hi), sig0(Hi @ J @ Hi)
        s_fp, s_sp = sig0(Hp), sig0(Hp @ J @ Hp)
        z = S.mean(0) / (S.std(0) / np.sqrt(N))
        print(f"  [{sim_name}] logGmu={lg:6.2f}  no priors: Fisher={s_f:.4f} MC={s_s:.4f} (ratio {s_s/s_f:.2f})"
              f" | priors: Fisher={s_fp:.4f} MC={s_sp:.4f} (ratio {s_sp/s_fp:.2f})"
              f" | J/H diag={np.round(np.diag(J)/np.diag(H), 2)} | mean-score z max={np.abs(z).max():.1f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
lisa.generate_lisa_mock_data = _orig_gen
