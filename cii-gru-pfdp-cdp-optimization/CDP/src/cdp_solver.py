from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np

from utility import realized_path_utility


STATE_FIELD_CANDIDATES = ("S_path", "S", "Z_path", "Z")


def _load_shared_pfdp_solver():
    """Load the shared PFDP solver wrapper so CDP has one solver source."""
    env_path = os.environ.get("PFDP_SOLVER_PATH") or os.environ.get("GOLD_DP_SOLVER_PATH")
    candidate_paths = []
    if env_path:
        candidate_paths.append(Path(env_path))

    for parent in Path(__file__).resolve().parents:
        candidate_paths.append(parent / "task2_solver_compat_wrapper.py")
        candidate_paths.append(parent / "PFDP" / "task2_solver_compat_wrapper.py")

    for path in candidate_paths:
        if not path.exists():
            continue
        spec = importlib.util.spec_from_file_location("shared_pfdp_solver", path)
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    raise FileNotFoundError(
        "Could not find shared PFDP solver. Set PFDP_SOLVER_PATH to task2_solver_compat_wrapper.py."
    )


_SHARED_PFDP_SOLVER = _load_shared_pfdp_solver()
DEFAULT_PARAMS = dict(getattr(_SHARED_PFDP_SOLVER, "DEFAULT_PARAMS", {}))
solve_flat_dp_subproblem = _SHARED_PFDP_SOLVER.functional_interface


def _first_rho_from_subproblem(sub_out: dict, flat_future_returns, r: float) -> float:
    if "rho_path" in sub_out:
        return float(np.asarray(sub_out["rho_path"], dtype=float).ravel()[0])
    if "used_return_path" in sub_out:
        used = float(np.asarray(sub_out["used_return_path"], dtype=float).ravel()[0])
        forecast = float(np.asarray(flat_future_returns, dtype=float).ravel()[0])
        if forecast == r:
            return 0.0
        return float(np.clip((used - r) / (forecast - r), 0.0, 1.0))
    return 1.0 if float(np.asarray(flat_future_returns, dtype=float).ravel()[0]) > r else 0.0


def model_state_from_split(split: dict):
    """Return the model state path if the source pickle exposes one.

    The DP implementation available in this project accepts a return path as
    its exogenous path. No separate S_t or Z_t transition/return converter is
    present in the codebase, so returns are the operative model state here.
    """
    for key in STATE_FIELD_CANDIDATES:
        if key in split:
            return key, np.asarray(split[key], dtype=float)
    return "returns", np.asarray(split["returns"], dtype=float)


def cdp_rollout(
    return_path,
    *,
    x0: float,
    params: dict | None = None,
    state_path=None,
    state_name: str = "returns",
):
    """Roll CDP forward on one realized scenario.

    At decision time t, the subproblem receives only current wealth X_t and a
    flat forecast formed from information available through t-1. The realized
    return return_path[t] is applied only after the first decision is selected.
    """
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    p["X0"] = float(x0)

    returns = np.asarray(return_path, dtype=float).ravel()
    state = returns if state_path is None else np.asarray(state_path, dtype=float).ravel()
    if state.size != returns.size:
        raise ValueError("state_path and return_path must have the same length.")
    if state_name != "returns":
        raise ValueError(
            f"Found model state '{state_name}', but this project's DP solver only accepts returns. "
            "Add the original S/Z-to-return model transition before generating CDP."
        )

    T = returns.size
    r = float(p.get("r", 0.02))

    c_path = np.zeros(T, dtype=float)
    b_path = np.zeros(T, dtype=float)
    rho_path = np.zeros(T, dtype=float)
    forecast_state_path = np.zeros(T, dtype=float)
    audit = []

    current_X = float(x0)

    for t in range(T):
        horizon_rem = T - t
        if t == 0:
            forecast_state = r
            latest_state_index_used = -1
        else:
            forecast_state = float(state[t - 1])
            latest_state_index_used = t - 1

        forecast_state_path[t] = forecast_state
        flat_future_returns = np.full(horizon_rem, forecast_state, dtype=float)

        sub_params = dict(p)
        sub_params["X0"] = float(current_X)
        sub_params["T"] = int(horizon_rem)
        sub_params["time_offset"] = int(t)
        sub_params["plot"] = False
        sub_params["verbose"] = False

        sub_out = solve_flat_dp_subproblem(flat_future_returns, sub_params)

        c_path[t] = float(np.asarray(sub_out["c_path"])[0])
        b_path[t] = float(np.asarray(sub_out["b_path"])[0])
        rho_path[t] = _first_rho_from_subproblem(sub_out, flat_future_returns, r)

        audit.append(
            {
                "t": int(t),
                "state_name": state_name,
                "latest_state_index_used": int(latest_state_index_used),
                "used_return_t_for_decision": False,
                "flat_forecast_value": float(forecast_state),
                "subproblem_horizon": int(horizon_rem),
                "subproblem_X0": float(current_X),
            }
        )

        partial = realized_path_utility(
            returns[: t + 1],
            x0,
            rho_path[: t + 1],
            b_path[: t + 1],
            c_path[: t + 1],
            p,
        )
        current_X = float(partial["X_path"][-1])

    realized = realized_path_utility(returns, x0, rho_path, b_path, c_path, p)

    return {
        "X_path": realized["X_path"],
        "c_path": c_path,
        "b_path": b_path,
        "rho_path": rho_path,
        "used_return_path": realized["used_return_path"],
        "forecast_state_path": forecast_state_path,
        "utility": realized["utility"],
        "utility_path": realized["utility_path"],
        "terminal_utility": realized["terminal_utility"],
        "return_path_used": returns,
        "information_audit": audit,
        "params_used": p,
    }


def audit_uses_no_future_information(audit) -> bool:
    return all(int(row["latest_state_index_used"]) <= int(row["t"]) - 1 for row in audit)
