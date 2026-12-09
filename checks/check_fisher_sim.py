"""Fisher forecast that follows the simulator exactly, compared 1-1 with fisher.py.

Simulator (lisa.generate_lisa_mock_data_matrix), per fine frequency i and channel c:
    D_c,i = S_i * U_S,i + N_c,i * U_c,i,   U ~ Gamma(Nc, 1)/Nc,  U_S shared by AA, EE, TT
then coarse-graining: f < 1 mHz kept as is; above, log bins, weights 1/Omega_noise_c.
So per bin k:  mu_c,k   = sum w_c (S + N_c) / sum w_c
               C_cd,k   = [sum w_c w_d S^2 + delta_cd sum w_c^2 N_c^2] / (Nc sum w_c sum w_d)
Fisher (mean term) F = sum_k dmu_k^T C_k^-1 dmu_k   (the covariance term is left out, as in
fisher.py: for a Gamma variable the mean term alone is the exact Fisher).

Monte Carlo check: N simulated datasets; score of
  (a) the MCMC likelihood (mcmc.py)           -> its bias and real sigma (sandwich)
  (b) the exact Gaussian likelihood above     -> should reproduce the new Fisher
Run: JAX_PLATFORMS=cpu PYTHONPATH=src python checks/check_fisher_sim.py [N] [out.npz]
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from gwbf_foregrounds import data, fisher  # noqa: E402
from gwbf_foregrounds.models import FULL as M  # noqa: E402
from gwbf_foregrounds.physics import lisa  # noqa: E402
from gwbf_foregrounds.spectra import N_CHUNKS, total_signal  # noqa: E402
from gwbf_foregrounds.stats import sigma_to_precision  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
OUT = sys.argv[2] if len(sys.argv) > 2 else "checks/check_fisher_sim.npz"
GRID = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [-16.0, -15.0, -14.0, -13.0, -12.0, -11.0, -10.0]
SEED = 2026

# ------------------------------------------------------- simulator binning (fixed)
G2H = lisa.units["GeV_to_Hz"]
f_fine = jnp.asarray(lisa.defaultlisaparams["f_lisa"])
fHz = np.asarray(f_fine) * G2H
fc_def = lisa.defaultlisaparams["f_coarse"] * G2H
idx_lo = np.where((fHz >= 3e-5) & (fHz < fc_def[0]))[0]
idx_hi = np.where((fHz >= fc_def[0]) & (fHz <= fc_def[-1]))[0]
edges = np.logspace(np.log10(fc_def[0]), np.log10(fc_def[-1]), lisa.defaultlisaparams["N_macro"] + 1)
b = np.digitize(fHz[idx_hi], edges) - 1
valid = (b >= 0) & (b < len(edges) - 1)
nb = len(edges) - 1
b_safe = np.where(valid, b, 0)
keep = np.bincount(b_safe[valid], minlength=nb) > 0        # simulator drops empty bins
f_obs, n_k = data.frequency_grid(M)
assert len(idx_lo) + keep.sum() == len(f_obs)
f_hi = f_fine[idx_hi]
f_lo = f_fine[idx_lo]
vmask = jnp.asarray(valid, float)
seg = jnp.asarray(b_safe)


def _bsum(x):
    return jax.ops.segment_sum(x * vmask, seg, num_segments=nb)[keep]


def moments(th):
    """Exact mean (3, K) and covariance (K, 3, 3) of the simulator's coarse data."""
    p = {**M.fixed, **dict(zip(M.param_names, th))}
    S = total_signal(f_fine, p, M)
    nA = lisa.h2Omega_noise_AA(f_fine, p["A_acc"], p["A_p"])     # simulator: median on full grid
    nT = lisa.h2Omega_noise_TT(f_fine, p["A_acc"], p["A_p"])
    # coarse-graining weights: noise evaluated on the >=1 mHz slice only (as the simulator)
    wA = 1.0 / lisa.h2Omega_noise_AA(f_hi, p["A_acc"], p["A_p"])
    wT = 1.0 / lisa.h2Omega_noise_TT(f_hi, p["A_acc"], p["A_p"])
    Sh, nAh, nTh = S[idx_hi], nA[idx_hi], nT[idx_hi]
    W = [wA, wA, wT]
    Nh = [nAh, nAh, nTh]
    sw = [_bsum(w) for w in W]
    mu_hi = jnp.stack([_bsum(W[c] * (Sh + Nh[c])) / sw[c] for c in range(3)])
    C_hi = jnp.stack([jnp.stack([
        (_bsum(W[c] * W[d] * Sh ** 2) + (c == d) * _bsum(W[c] ** 2 * Nh[c] ** 2)) / (sw[c] * sw[d])
        for d in range(3)]) for c in range(3)]) / N_CHUNKS            # (3, 3, K)
    Sl, nAl, nTl = S[idx_lo], nA[idx_lo], nT[idx_lo]
    mu_lo = jnp.stack([Sl + nAl, Sl + nAl, Sl + nTl])
    Nl = [nAl, nAl, nTl]
    C_lo = jnp.stack([jnp.stack([(Sl ** 2 + (c == d) * Nl[c] ** 2) for d in range(3)])
                      for c in range(3)]) / N_CHUNKS
    mu = jnp.concatenate([mu_lo, mu_hi], axis=1)
    C = jnp.concatenate([C_lo, C_hi], axis=2).transpose(2, 0, 1)    # (K, 3, 3)
    return mu, C


mean_fn = jax.jit(lambda th: moments(th)[0])
cov_fn = jax.jit(lambda th: moments(th)[1])
jac_fn = jax.jit(jax.jacfwd(lambda th: moments(th)[0]))


def fisher_sim(th):
    J = np.asarray(jac_fn(th))                       # (3, K, ndim)
    Ci = np.linalg.inv(np.asarray(cov_fn(th)))       # (K, 3, 3)
    return np.einsum("cki,kcd,dkj->ij", J, Ci, J)


# ------------------------------------------------------- likelihoods for the MC scores
wk = jnp.asarray(N_CHUNKS * n_k)
fo = jnp.asarray(f_obs)


def ll_mcmc(th, D):
    mu = fisher._prediction(fo, th, M)
    return jnp.sum(wk * (-0.5 * ((D - mu) / mu) ** 2 / 3.0 - 0.5 * jnp.log(mu / D) ** 2 * 2.0 / 3.0))


score_mcmc = jax.jit(jax.grad(ll_mcmc))


def make_score_exact(th0):
    Ci0 = jnp.linalg.inv(cov_fn(th0))                # covariance fixed at truth (mean-term score)
    return jax.jit(jax.grad(lambda th, D: -0.5 * jnp.einsum(
        "ck,kcd,dk->", D - mean_fn(th), Ci0, D - mean_fn(th))))


def s0(C):
    return float(np.sqrt(C[0, 0])) if C[0, 0] > 0 else np.nan


P = fisher.prior_fisher(M)
rows = []
print(f"N={N} datasets per point, seed={SEED}, grid={GRID}", flush=True)
for lg in GRID:
    t0 = time.time()
    params = M.fiducial(logGmu=lg)
    th = jnp.array(M.theta(params))
    F_old = fisher.fisher_matrix(M, params, f_obs, n_k, method="approx")
    F_new = fisher_sim(th)
    mu_ex = np.asarray(mean_fn(th))
    mu_old = np.asarray(fisher._prediction(fo, th, M))
    _, fc, res = lisa.generate_lisa_mock_data_matrix([params] * N, key=SEED, special_arg_dict=M.special_arg_dict)
    Ds = np.stack([np.stack([np.asarray(r["data"][c]) for c in ("D_AA", "D_EE", "D_TT")]) for r in res])
    sc_ex = make_score_exact(th)
    Sm = np.array([np.asarray(score_mcmc(th, jnp.asarray(D))) for D in Ds])
    Se = np.array([np.asarray(sc_ex(th, jnp.asarray(D))) for D in Ds])
    # checks of the exact mean against the simulated data
    zmean = (Ds.mean(0) - mu_ex) / (Ds.std(0) / np.sqrt(N))
    r = dict(logGmu=lg)
    for tag, F in (("old", F_old), ("new", F_new)):
        for pr, FF in (("", F), ("_pri", F + P)):
            sg = s0(np.linalg.inv(FF))
            r[f"sig_{tag}{pr}"] = sg
            r[f"prec_{tag}{pr}"] = sigma_to_precision(sg, lg)[0]
    # MCMC likelihood: estimator ~ theta + H^-1 s  (H = old Fisher), bias + real sigma
    for pr, H in (("", F_old), ("_pri", F_old + P)):
        Hi = np.linalg.inv(H)
        est = (Hi @ Sm.T).T
        r[f"mcmcL_bias{pr}"] = float(est[:, 0].mean())
        r[f"mcmcL_sig{pr}"] = float(est[:, 0].std())
        r[f"mcmcL_prec{pr}"] = sigma_to_precision(r[f"mcmcL_sig{pr}"], lg)[0]
    # exact likelihood: Cov(score) should equal F_new
    Je = np.cov(Se.T)
    r["exact_sig_MC"] = s0(np.linalg.inv(F_new) @ Je @ np.linalg.inv(F_new))
    r["J_over_F_new_00"] = float(Je[0, 0] / F_new[0, 0])
    r["mu_old_vs_exact_maxrel"] = float(np.max(np.abs(mu_old / mu_ex - 1)))
    r["mu_exact_z_rms"] = float(np.sqrt(np.mean(zmean ** 2)))
    rows.append(r)
    print(f"logGmu={lg:6.1f} | sigma old={r['sig_old']:.4f} new={r['sig_new']:.4f} MC(exact L)={r['exact_sig_MC']:.4f}"
          f" | MCMC-L: bias={r['mcmcL_bias']:+.4f} sig={r['mcmcL_sig']:.4f}"
          f" | prec% old={r['prec_old']:.1f} new={r['prec_new']:.1f} MCMC-L={r['mcmcL_prec']:.1f}"
          f" | priors: old={r['prec_old_pri']:.1f} new={r['prec_new_pri']:.1f} MCMC-L={r['mcmcL_prec_pri']:.1f}"
          f" | J/F={r['J_over_F_new_00']:.2f} mu z_rms={r['mu_exact_z_rms']:.2f}"
          f" mu old/exact max dev={r['mu_old_vs_exact_maxrel']:.3f} ({time.time()-t0:.0f}s)", flush=True)
np.savez(OUT, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
print("saved", OUT)
