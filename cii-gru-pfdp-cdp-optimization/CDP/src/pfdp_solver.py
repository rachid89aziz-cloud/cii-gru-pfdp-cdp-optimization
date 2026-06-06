import numpy as np
from scipy.optimize import brentq

# ============================================================
# Functional Interface (light-weight optimized version)
# ============================================================

DEFAULT_PARAMS = {
    "X0": 200_000,
    "r": 0.02,
    "S0": 0.04,                 # used only in the example generator, not required by the solver
    "T": None,                  # if None, solver sets T = len(return_path)
    "M1": 60,
    "delta": 0.5,
    "epsilon": 0.9,
    "gamma": 0.02,
    "v": 0.005,
    "K_base_legacy": 40_000,
    "risk_multiplier": 2.0,
    "A": 0.001,
    "B": 0.09,
    "y_min": 1e-12,
    "y_max": 500000,
    "N_lookup": 10000,
    "tol": 1e-10,
    "plot": False,
    "verbose": False,
}


def functional_interface(return_path, params=None):
    """
    Same external interface as original but optimized for speed.
    """
    # Merge params
    p = DEFAULT_PARAMS.copy()
    if params is not None:
        if not isinstance(params, dict):
            raise TypeError("params must be a dict (e.g., {'M1': 80, 'plot': True}).")
        p.update(params)

    X0 = p["X0"]
    r = p["r"]
    T = p["T"]
    M1 = p["M1"]
    delta = p["delta"]
    epsilon = p["epsilon"]
    gamma = p["gamma"]
    v = p["v"]
    K_base_legacy = p["K_base_legacy"]
    risk_multiplier = p["risk_multiplier"]
    A = p["A"]
    B = p["B"]
    y_min = p["y_min"]
    y_max = p["y_max"]
    N_lookup = p["N_lookup"]
    tol = p["tol"]

    # return_path handling
    rp_in = np.asarray(return_path, dtype=float).ravel()
    if rp_in.size == 0:
        raise ValueError("return_path must contain at least one return value.")

    if T is None:
        T = int(rp_in.size)
    else:
        T = int(T)
        if T <= 0:
            raise ValueError("T must be a positive integer.")

    if rp_in.size >= T:
        rp = rp_in[:T].copy()
    else:
        rp = np.empty(T, dtype=float)
        rp[:rp_in.size] = rp_in
        rp[rp_in.size:] = rp_in[-1]

    # Precompute arrays
    # rho_t indicates whether the risky path return rp_t is selected over the
    # risk-free rate r when forming the best available return for that period.
    # Convention used here:
    #   rho_t = 1 if rp_t >= r
    #   rho_t = 0 otherwise
    # This matches the rule: used_return_t = max(r, rp_t).
    used_return = np.maximum(r, rp)
    rho_path = (rp >= r).astype(float)

    # Vectorized hazard and death probabilities
    time_offset = int(p.get("time_offset", 0))
    t_idx = time_offset + np.arange(T)

    # Income path
    R_t = 40_000 * (1.0 + t_idx * 0.005)

    hazard_vals = risk_multiplier * A * np.exp(B * t_idx)
    p_d = 1.0 - np.exp(-hazard_vals)

    # survival prob at start of each period (Pd_bar)
    surv = np.empty(T + 1, dtype=float)
    surv[0] = 1.0
    surv[1:] = np.cumprod(1.0 - p_d)
    Pd_bar = surv[:-1]

    # discount factors
    D = np.exp(-gamma * np.arange(T + 1, dtype=float))

    # alpha_t array
    alphat = p_d / (1.0 - v)

    # Some constants for utility
    w1 = (delta - 1.0) / (epsilon - 1.0)
    w2 = (delta - epsilon) / (epsilon - 1.0)
    w4 = 1.0 / (epsilon - 1.0)

    # scale legacy utility constant
    K = (delta / epsilon) * (K_base_legacy ** (epsilon - delta))

    # precompute w34 per t (vectorized with safe handling)
    safe_mask = p_d > 0
    w34 = np.zeros(T, dtype=float)
    if np.any(safe_mask):
        p_d_safe = p_d[safe_mask]
        w3_safe = (K * (p_d_safe ** (epsilon - 1.0)) * Pd_bar[safe_mask]) / ((1.0 - v) ** epsilon)
        w34[safe_mask] = w3_safe ** w4

    # Mt and X grid setup
    Mt = np.zeros(T + 1, dtype=int)
    Mt[0] = 1
    Mt[1:] = M1
    M_max = Mt[-1]

    # ============================================================
    # UPDATED WEALTH GRID (robust across randomized X0)
    #
    # Old behavior:
    # - computed Xmax[t] and then used a linear scaling tied to Xmax[t]
    # - this tends to be "scale-sensitive" and can waste grid resolution
    #
    # New behavior:
    # - compute Xmax[t] as before (upper reachable wealth bound)
    # - compute a reachable Xmin[t] based on the model constraint that
    #   you can always choose c+b=1 (consume/insure everything), leading to:
    #       X_{t+1} = R_t[t]
    # - build a geometric (log-spaced) grid between Xmin[t] and Xmax[t]
    #   so grid resolution is good across wide wealth ranges.
    #
    # This improves DP stability and yields richer state coverage for ML training.
    # ============================================================

    # compute Xmax iteratively (upper bound: no consumption/insurance)
    Xmax = np.empty(T + 1, dtype=float)
    Xmax[0] = float(X0)
    for t in range(T):
        Xmax[t + 1] = Xmax[t] * (1.0 + used_return[t]) + R_t[t]

    # compute Xmin iteratively (lower reachable bound)
    # If you choose c+b=1, then the multiplicative term is 0, so:
    #   X_{t+1} = R_t[t]
    Xmin = np.empty(T + 1, dtype=float)
    Xmin[0] = float(X0)
    for t in range(T):
        Xmin[t + 1] = max(1e-6, float(R_t[t]))

    # construct X grid
    X = np.zeros((T + 1, M_max), dtype=float)
    X[0, 0] = float(X0)

    for t in range(1, T + 1):
        m = Mt[t]
        lo = float(Xmin[t])
        hi = float(Xmax[t])

        if m == 1:
            X[t, 0] = hi
        else:
            # If lo >= hi (degenerate), fall back to constant grid
            if lo >= hi:
                X[t, :m] = hi
            else:
                # Geometric spacing gives proportional resolution across scales
                X[t, :m] = np.geomspace(lo, hi, num=m)

    # Precompute X_recip and x_power per t for active indices
    X_recip = np.zeros((T, M_max), dtype=float)
    x_power = np.zeros((T, M_max), dtype=float)
    for t in range(T):
        m = Mt[t]
        if m > 0:
            Xi = X[t, :m]
            X_recip[t, :m] = 1.0 / Xi
            x_power[t, :m] = Xi ** w2

    # W2 per (t,i)
    W2 = np.zeros((T, M_max), dtype=float)
    for t in range(T):
        m = Mt[t]
        if m > 0:
            W2[t, :m] = x_power[t, :m] * w34[t]

    # Precompute Vc_table and Vx_table vectorized
    dy = (y_max - y_min) / (N_lookup - 1)
    y_grid = y_min + np.arange(N_lookup) * dy
    y_for_power = np.maximum(y_grid, 1e-2)
    Vc_table = (y_for_power ** delta) / delta
    Vx_table = (y_for_power ** epsilon) / (K * epsilon)

    # local references for speed
    Vc_tbl = Vc_table
    Vx_tbl = Vx_table
    dy_local = dy
    y_min_local = y_min
    y_max_local = y_max
    N_lookup_local = N_lookup
    tol_local = tol
    brentq_local = brentq

    def lookup_Vc(y):
        y_clipped = y if y >= y_min_local else y_min_local
        if y_clipped > y_max_local:
            y_clipped = y_max_local
        k = int(round((y_clipped - y_min_local) / dy_local))
        if k < 0:
            k = 0
        elif k >= N_lookup_local:
            k = N_lookup_local - 1
        return Vc_tbl[k]

    def lookup_Vx(y):
        y_clipped = y if y >= y_min_local else y_min_local
        if y_clipped > y_max_local:
            y_clipped = y_max_local
        k = int(round((y_clipped - y_min_local) / dy_local))
        if k < 0:
            k = 0
        elif k >= N_lookup_local:
            k = N_lookup_local - 1
        return Vx_tbl[k]

    # FOC root solve helper (use local brentq)
    def solve_b(q, W2_ti, alpha_t):
        if q <= 0.0 or q > 1.0:
            return None

        lo = 1e-10
        hi = q - 1e-10
        if not (lo < hi):
            return 0.0 if 0.0 <= q <= 1.0 else None

        def foc(b, q_local=q, alpha_local=alpha_t, W2_local=W2_ti):
            c = q_local - b
            if c <= 0.0:
                c = 1e-12
            ba_safe = b + alpha_local
            if ba_safe <= 0.0:
                ba_safe = 1e-12
            return (c ** w1) * W2_local - ba_safe

        try:
            f_lo = foc(lo)
            f_hi = foc(hi)
        except Exception:
            return None

        b_star = None
        if np.sign(f_lo) != np.sign(f_hi):
            try:
                b_star = brentq_local(foc, lo, hi, xtol=tol_local, rtol=tol_local, maxiter=200)
            except Exception:
                b_star = None

        candidates = []
        if b_star is not None:
            candidates.append(b_star)
        candidates.extend([0.0, q])

        for b in candidates:
            c_opt = q - b
            if 0.0 <= b <= 1.0 and 0.0 <= c_opt <= 1.0 and (c_opt + b) <= 1.0:
                return b
        return None

    # Precompute optimal (c,b) transitions
    optimal_cb_set = np.full((T, M_max, M_max, 2), np.nan, dtype=float)

    for t in range(T):
        alpha_t = alphat[t]
        Rnow = R_t[t]
        W2_t = W2[t]
        Xnext = X[t + 1]
        Xrecip_t = X_recip[t]

        for i in range(Mt[t]):
            x_inv = Xrecip_t[i]
            if x_inv <= 0.0:
                continue
            W2_ti = W2_t[i]
            for j in range(Mt[t + 1]):
                x_next = Xnext[j]
                q = 1.0 + used_return[t] - ((x_next - Rnow) * x_inv)
                if not (0.0 <= q <= 1.0):
                    continue
                b_opt = solve_b(q, W2_ti, alpha_t)
                if b_opt is None:
                    continue
                c_opt = q - b_opt
                if not (0.0 <= c_opt <= 1.0 and 0.0 <= b_opt <= 1.0 and (c_opt + b_opt) <= 1.0):
                    continue
                optimal_cb_set[t, i, j, 0] = c_opt
                optimal_cb_set[t, i, j, 1] = b_opt

    # Backward DP
    EVals = np.zeros((T + 1, M_max), dtype=float)
    Cstar = np.zeros((T + 1, M_max), dtype=float)
    Bstar = np.zeros((T + 1, M_max), dtype=float)
    Jstar = np.zeros((T + 1, M_max), dtype=float)

    Pd_bar_local = Pd_bar
    D_local = D

    for t in range(T - 1, -1, -1):
        alpha_t = alphat[t]
        Pd_t = Pd_bar_local[t]
        Pt = p_d[t]
        for i in range(Mt[t]):
            best_E = None
            best_c = 0.0
            best_b = 0.0
            best_j = 0
            Xi = X[t, i]
            for j in range(Mt[t + 1]):
                c_opt = optimal_cb_set[t, i, j, 0]
                b_opt = optimal_cb_set[t, i, j, 1]
                if np.isnan(c_opt) or np.isnan(b_opt):
                    continue

                E1 = lookup_Vc(c_opt * Xi) * Pd_t * D_local[t]
                temp2 = Xi + (b_opt * Xi) / (alpha_t if alpha_t != 0.0 else 1e-12)
                E2 = lookup_Vx(temp2) * Pt * D_local[t]

                if t == T - 1:
                    nextwealth = X[t + 1, j]
                    pd_next = Pd_bar_local[t + 1] if (t + 1) < Pd_bar_local.shape[0] else Pd_bar_local[-1]
                    E3 = lookup_Vx(nextwealth) * pd_next * D_local[t + 1]
                else:
                    E3 = EVals[t + 1, j]

                E_val = E1 + E2 + E3
                if (best_E is None) or (E_val > best_E):
                    best_E = E_val
                    best_c = c_opt
                    best_b = b_opt
                    best_j = j

            if best_E is not None:
                EVals[t, i] = best_E
                Cstar[t, i] = best_c
                Bstar[t, i] = best_b
                Jstar[t, i] = best_j

    # Forward trace
    X_path = np.zeros(T + 1, dtype=float)
    X_path[0] = X0
    c_path = np.zeros(T, dtype=float)
    b_path = np.zeros(T, dtype=float)
    utility_path = np.zeros(T, dtype=float)

    i = 0
    for t in range(T):
        c_opt = Cstar[t, i]
        b_opt = Bstar[t, i]
        j_opt = int(Jstar[t, i])

        c_path[t] = c_opt
        b_path[t] = b_opt
        X_path[t + 1] = X[t + 1, j_opt]

        Xi = X[t, i]
        E1 = lookup_Vc(c_opt * Xi) * Pd_bar[t] * D[t]
        temp2 = Xi + (b_opt * Xi) / (alphat[t] if alphat[t] != 0.0 else 1e-12)
        E2 = lookup_Vx(temp2) * p_d[t] * D[t]
        if t == T - 1:
            pd_next = Pd_bar[t + 1] if (t + 1) < Pd_bar.shape[0] else Pd_bar[-1]
            E3 = lookup_Vx(X[t + 1, j_opt]) * pd_next * D[t + 1]
        else:
            E3 = EVals[t + 1, j_opt]

        utility_path[t] = E1 + E2 + E3
        i = j_opt

    utility = EVals[0, 0]

    return {
        "X_path": X_path,
        "c_path": c_path,
        "b_path": b_path,
        "rho_path": rho_path,
        "used_return_path": used_return,
        "utility": utility,
        "utility_path": utility_path,
        "EVals": EVals,
        "Cstar": Cstar,
        "Bstar": Bstar,
        "Jstar": Jstar,
        "return_path_used": rp,
        "params_used": p,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    rp = rng.normal(loc=DEFAULT_PARAMS["S0"], scale=0.03, size=20)
    out = functional_interface(rp, {"plot": False, "verbose": False})
    print(out["utility"])
