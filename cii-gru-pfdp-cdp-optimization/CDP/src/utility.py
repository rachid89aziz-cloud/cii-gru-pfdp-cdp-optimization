from __future__ import annotations

import numpy as np


def compute_model_arrays(T: int, params: dict, *, time_offset: int = 0):
    gamma = float(params.get("gamma", 0.02))
    v = float(params.get("v", 0.005))
    A = float(params.get("A", 0.001))
    B = float(params.get("B", 0.09))
    risk_multiplier = float(params.get("risk_multiplier", 2.0))
    delta = float(params.get("delta", 0.5))
    epsilon = float(params.get("epsilon", 0.9))
    K_base_legacy = float(params.get("K_base_legacy", 40_000))

    t_idx = time_offset + np.arange(T, dtype=float)
    hazard_vals = risk_multiplier * A * np.exp(B * t_idx)
    p_d = 1.0 - np.exp(-hazard_vals)

    surv = np.empty(T + 1, dtype=float)
    surv[0] = 1.0
    surv[1:] = np.cumprod(1.0 - p_d)

    D = np.exp(-gamma * (time_offset + np.arange(T + 1, dtype=float)))
    alphat = p_d / (1.0 - v)
    R_t = 40_000 * (1.0 + t_idx * 0.005)
    K = (delta / epsilon) * (K_base_legacy ** (epsilon - delta))
    return p_d, surv, D, alphat, R_t, K


def make_lookup(delta: float, epsilon: float, K: float, y_min=1e-12, y_max=500000, N_lookup=10000):
    """Return direct utility evaluators, matching the shared PFDP solver."""
    del y_max, N_lookup

    def lookup_Vc(y):
        y_safe = float(y) if float(y) >= y_min else y_min
        return float((y_safe ** delta) / delta)

    def lookup_Vx(y):
        y_safe = float(y) if float(y) >= y_min else y_min
        return float((y_safe ** epsilon) / (K * epsilon))

    return lookup_Vc, lookup_Vx


def realized_path_utility(returns, x0, rho_path, b_path, c_path, params, *, time_offset: int = 0):
    """Evaluate a realized strategy path with the model utility.

    The strategy is fixed before this evaluator is called. Realized returns are
    used here only to simulate the path and score it, not to choose controls.
    Terminal utility uses survival probability at T, i.e. surv[T].
    """
    returns = np.asarray(returns, dtype=float).ravel()
    rho_path = np.asarray(rho_path, dtype=float).ravel()
    b_path = np.asarray(b_path, dtype=float).ravel()
    c_path = np.asarray(c_path, dtype=float).ravel()
    T = returns.size

    r = float(params.get("r", 0.02))
    delta = float(params.get("delta", 0.5))
    epsilon = float(params.get("epsilon", 0.9))
    y_min = float(params.get("y_min", 1e-12))
    y_max = float(params.get("y_max", 500000))
    N_lookup = int(params.get("N_lookup", 10000))

    p_d, surv, D, alphat, R_t, K = compute_model_arrays(T, params, time_offset=time_offset)
    lookup_Vc, lookup_Vx = make_lookup(delta, epsilon, K, y_min, y_max, N_lookup)

    X_path = np.zeros(T + 1, dtype=float)
    used_return_path = np.zeros(T, dtype=float)
    utility_contrib = np.zeros(T, dtype=float)
    X_path[0] = float(x0)

    for t in range(T):
        Xi = float(X_path[t])
        rho_t = float(np.clip(rho_path[t], 0.0, 1.0))
        b_t = float(max(b_path[t], 0.0))
        c_t = float(max(c_path[t], 0.0))
        used_return = r + rho_t * (float(returns[t]) - r)
        used_return_path[t] = used_return

        X_path[t + 1] = Xi * (1.0 + used_return - b_t - c_t) + R_t[t]

        E1 = lookup_Vc(c_t * Xi) * surv[t] * D[t]
        temp2 = Xi + (b_t * Xi) / (alphat[t] if alphat[t] != 0.0 else 1e-12)
        E2 = lookup_Vx(temp2) * p_d[t] * D[t]
        utility_contrib[t] = E1 + E2

    terminal_utility = lookup_Vx(X_path[T]) * surv[T] * D[T]
    utility = float(np.sum(utility_contrib) + terminal_utility)
    utility_path = np.cumsum(utility_contrib)
    if T > 0:
        utility_path[-1] += terminal_utility

    return {
        "X_path": X_path,
        "used_return_path": used_return_path,
        "utility_contrib": utility_contrib,
        "terminal_utility": float(terminal_utility),
        "utility": utility,
        "utility_path": utility_path,
    }
