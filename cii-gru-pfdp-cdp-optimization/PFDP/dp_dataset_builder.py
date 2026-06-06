"""
Build DP datasets by running the provided functional_interface over scenarios.
"""
from datetime import datetime, timezone
import numpy as np


def build_dp_dataset(
    returns,
    weights,
    *,
    functional_interface,
    dp_params,
    header,
    dataset_name,
    progress_every=2,
    X0_values=None,
):
    returns = np.asarray(returns, dtype=float)
    weights = np.asarray(weights, dtype=float).ravel()

    N, T = returns.shape

    # NEW: validate X0_values if provided
    if X0_values is not None:
        X0_values = np.asarray(X0_values, dtype=float).ravel()
        if X0_values.shape[0] != N:
            raise ValueError(f"X0_values must have length N={N}, got {X0_values.shape[0]}")

    X_all = np.full((N, T + 1), np.nan, dtype=float)
    c_all = np.full((N, T), np.nan, dtype=float)
    b_all = np.full((N, T), np.nan, dtype=float)
    a_all = np.full((N, T), np.nan, dtype=float)
    rho_all = np.full((N, T), np.nan, dtype=float)
    used_return_all = np.full((N, T), np.nan, dtype=float)
    U_all = np.full((N,), np.nan, dtype=float)

    # optional (your solver returns it)
    Upath_all = np.full((N, T), np.nan, dtype=float)

    errors = []
    started = datetime.now(timezone.utc)

    for i in range(N):
        try:
            # ------------------------------------------------------------
            # NEW: per-scenario X0 injection into DP params
            # ------------------------------------------------------------
            params_i = dict(dp_params)  # copy so we do NOT mutate shared dict
            if X0_values is not None:
                params_i["X0"] = float(X0_values[i])

            # Run DP solver for this scenario
            out = functional_interface(returns[i], params_i)

            X_all[i] = np.asarray(out["X_path"], dtype=float)
            c_all[i] = np.asarray(out["c_path"], dtype=float)
            b_all[i] = np.asarray(out["b_path"], dtype=float)
            a_all[i] = np.asarray(out["a_path"], dtype=float)
            if "rho_path" in out:
                rho_all[i] = np.asarray(out["rho_path"], dtype=float)
            else:
                rho_all[i] = (returns[i] >= float(params_i.get("r", 0.02))).astype(float)
            if "used_return_path" in out:
                used_return_all[i] = np.asarray(out["used_return_path"], dtype=float)
            else:
                used_return_all[i] = np.maximum(float(params_i.get("r", 0.02)), returns[i])
            U_all[i] = float(out["utility"])

            if "utility_path" in out:
                Upath_all[i] = np.asarray(out["utility_path"], dtype=float)

        except Exception as e:
            errors.append({"i": i, "err": repr(e)})

        if progress_every and (i + 1) % progress_every == 0:
            print(f"[{dataset_name}] DP solved {i+1}/{N} (errors: {len(errors)})")

    finished = datetime.now(timezone.utc)

    dataset = {
        "header": {
            **header,
            "dataset_name": dataset_name,
            "created_utc": started.isoformat(timespec="seconds"),
            "finished_utc": finished.isoformat(timespec="seconds"),
            "N": int(N),
            "T": int(T),

            # dp_params are now "base" params; X0 may vary per scenario
            "dp_params_base": dict(dp_params),
            "X0_randomized": bool(X0_values is not None),
        },

        # ------------------------------------------------------------
        # NEW: store X0 explicitly for each scenario (preferred for ML)
        # ------------------------------------------------------------
        "X0": X0_values if X0_values is not None else np.full(N, np.nan, dtype=float),

        "returns": returns,
        "weights": weights,
        "X_path": X_all,
        "c_path": c_all,
        "b_path": b_all,
        "a_path": a_all,
        "rho_path": rho_all,
        "used_return_path": used_return_all,
        "utility": U_all,
        "utility_path": Upath_all,
        "errors": errors,
    }

    ok = N - len(errors)
    print(f"[{dataset_name}] done. ok={ok}/{N}, errors={len(errors)}")
    return dataset
