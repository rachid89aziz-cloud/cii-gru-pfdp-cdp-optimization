"""
Importance sampling scenario generation utilities (kept behaviorally identical).
"""
import numpy as np


def _logsumexp(a):
    a = np.asarray(a, dtype=float)
    a_max = np.max(a)
    return float(a_max + np.log(np.sum(np.exp(a - a_max))))


def _normalize_weights(weights):
    w = np.asarray(weights, dtype=float).ravel()
    s = w.sum()
    if s <= 0:
        raise ValueError("weights must sum to a positive value.")
    return w / s


def _summarize_weights(weights):
    w = _normalize_weights(weights)
    ess = 1.0 / np.sum(w**2)
    return {"ess": float(ess), "ess_ratio": float(ess / w.size), "w_max": float(np.max(w)), "w_min": float(np.min(w))}


def simulate_paths_from_increments(dB_S, dB_Z, S0, Z0):
    dB_S = np.asarray(dB_S, dtype=float)
    dB_Z = np.asarray(dB_Z, dtype=float)
    N, T = dB_S.shape

    S_paths = np.zeros((N, T + 1), dtype=float)
    Z_paths = np.zeros((N, T + 1), dtype=float)
    S_paths[:, 0] = float(S0)
    Z_paths[:, 0] = float(Z0)

    for t in range(T):
        Z_paths[:, t + 1] = Z_paths[:, t] + dB_Z[:, t]
        S_paths[:, t + 1] = S_paths[:, t] * (1.0 + Z_paths[:, t] + dB_S[:, t])

    return S_paths, Z_paths


def _compute_log_weights_gaussian(dB_S, dB_Z, *, sigma_S, sigma_Z, sigma_S_prime, sigma_Z_prime):
    N, T = dB_S.shape
    sum_sq_S = np.sum(dB_S**2, axis=1)
    sum_sq_Z = np.sum(dB_Z**2, axis=1)
    log2pi = np.log(2.0 * np.pi)

    log_p_S = -0.5 * (T * (log2pi + np.log(sigma_S**2)) + (sum_sq_S / (sigma_S**2)))
    log_p_Z = -0.5 * (T * (log2pi + np.log(sigma_Z**2)) + (sum_sq_Z / (sigma_Z**2)))
    log_p = log_p_S + log_p_Z

    log_q_S = -0.5 * (T * (log2pi + np.log(sigma_S_prime**2)) + (sum_sq_S / (sigma_S_prime**2)))
    log_q_Z = -0.5 * (T * (log2pi + np.log(sigma_Z_prime**2)) + (sum_sq_Z / (sigma_Z_prime**2)))
    log_q = log_q_S + log_q_Z

    return log_p - log_q


def generate_weighted_scenarios(
    T, N, *, S0, Z0, sigma_S, sigma_Z,
    seed,
    auto_tune=True,
    target_ess_ratio=0.10,
    candidate_factors=(1.00, 1.01, 1.02, 1.03, 1.04, 1.05, 1.06, 1.07, 1.08, 1.09, 1.10, 1.12, 1.15),
    importance_factor=1.0,
    verbose=True,
):
    rng = np.random.default_rng(seed)

    def one_run(factor, run_seed):
        r = np.random.default_rng(run_seed)
        sigma_S_prime = factor * sigma_S
        sigma_Z_prime = factor * sigma_Z

        dB_S = r.normal(0.0, sigma_S_prime, size=(N, T))
        dB_Z = r.normal(0.0, sigma_Z_prime, size=(N, T))

        S_paths, Z_paths = simulate_paths_from_increments(dB_S, dB_Z, S0=S0, Z0=Z0)
        returns = Z_paths[:, :T] + dB_S

        log_w = _compute_log_weights_gaussian(
            dB_S, dB_Z,
            sigma_S=sigma_S, sigma_Z=sigma_Z,
            sigma_S_prime=sigma_S_prime, sigma_Z_prime=sigma_Z_prime
        )

        log_w = log_w - np.max(log_w)  # stabilize
        log_Z = _logsumexp(log_w)
        weights = np.exp(log_w - log_Z)

        diag = _summarize_weights(weights)
        diag.update({"importance_factor": float(factor), "sigma_S_prime": float(sigma_S_prime), "sigma_Z_prime": float(sigma_Z_prime)})
        return {"returns": returns, "weights": weights, "diagnostics": diag}

    if auto_tune:
        best = None
        best_factor = None
        for k, f in enumerate(candidate_factors):
            # derived seeds so tuning is reproducible
            out = one_run(float(f), run_seed=int(seed) + 1000 + k)
            d = out["diagnostics"]
            if verbose:
                print(f"[auto_tune] factor={f:.3f}  ESS={d['ess']:.2f}  ESS/N={d['ess_ratio']:.6f}  w_max={d['w_max']:.4f}")
            if d["ess_ratio"] >= target_ess_ratio:
                if best_factor is None or float(f) > best_factor:
                    best_factor = float(f)
                    best = out
        if best is None:
            # fallback to factor=1.0
            best = one_run(1.0, run_seed=int(seed) + 999)
            best_factor = 1.0
            if verbose:
                print(f"[auto_tune] No factor met target; fallback factor={best_factor:.3f}")
        if verbose:
            print(f"[auto_tune] Selected factor={best_factor:.3f} meeting target ESS/N={target_ess_ratio}.")
        return best
    else:
        return one_run(float(importance_factor), run_seed=int(seed))
