from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from config import EvalParams


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PFDP = PROJECT_ROOT / "outputs" / "results_direct_utility_M1_100_8000train_2000test.pkl"
DEFAULT_CDP = PROJECT_ROOT / "outputs" / "results_practical_direct_utility_M1_100_8000train_2000test.pkl"

REQUIRED_KEYS = ["returns", "X_path", "b_path", "c_path"]


def load_pickle(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find pickle file: {path}")
    with path.open("rb") as f:
        return pickle.load(f)


def validate_split(data: dict, split: str, label: str) -> dict:
    if split not in data:
        raise KeyError(f"{label} pickle is missing split: {split}")

    split_data = data[split]
    missing = [k for k in REQUIRED_KEYS if k not in split_data]
    if missing:
        raise KeyError(f"{label} pickle split '{split}' is missing keys: {missing}")

    return split_data


def extract_model_params(pfdp: dict, split: str, args) -> EvalParams:
    values = {}
    for container in (pfdp.get("header", {}), pfdp.get(split, {}).get("header", {})):
        for key in ("dp_params_base", "dp_params", "params"):
            if isinstance(container.get(key), dict):
                values.update(container[key])

    return EvalParams(
        r=float(values.get("r", args.r)),
        delta=float(values.get("delta", args.delta)),
        epsilon=float(values.get("epsilon", args.epsilon)),
        gamma=float(values.get("gamma", args.gamma)),
        v=float(values.get("v", args.v)),
        K_base_legacy=float(values.get("K_base_legacy", args.k_base_legacy)),
        risk_multiplier=float(values.get("risk_multiplier", args.risk_multiplier)),
        A=float(values.get("A", args.A)),
        B=float(values.get("B", args.B)),
        y_min=float(values.get("y_min", args.y_min)),
        violation_tol=float(args.tol),
    )


def compute_model_arrays(T: int, params: EvalParams, *, time_offset: int = 0):
    t_idx = time_offset + np.arange(T, dtype=float)
    hazard_vals = params.risk_multiplier * params.A * np.exp(params.B * t_idx)
    p_d = 1.0 - np.exp(-hazard_vals)

    surv = np.empty(T + 1, dtype=float)
    surv[0] = 1.0
    surv[1:] = np.cumprod(1.0 - p_d)

    D = np.exp(-params.gamma * (time_offset + np.arange(T + 1, dtype=float)))
    alphat = p_d / (1.0 - params.v)
    R_t = 40_000 * (1.0 + t_idx * 0.005)
    K = (params.delta / params.epsilon) * (
        params.K_base_legacy ** (params.epsilon - params.delta)
    )
    return p_d, surv, D, alphat, R_t, K


def make_direct_utility(params: EvalParams, K: float):
    def Vc(y):
        y_safe = float(y) if float(y) >= params.y_min else params.y_min
        return float((y_safe ** params.delta) / params.delta)

    def Vx(y):
        y_safe = float(y) if float(y) >= params.y_min else params.y_min
        return float((y_safe ** params.epsilon) / (K * params.epsilon))

    return Vc, Vx


def stack_controls(split_data: dict, params: EvalParams) -> np.ndarray:
    if "rho_path" in split_data:
        rho_path = split_data["rho_path"]
    else:
        rho_path = (np.asarray(split_data["returns"], dtype=float) >= params.r).astype(float)

    return np.stack(
        [rho_path, split_data["b_path"], split_data["c_path"]],
        axis=-1,
    )


def evaluate_policy_on_path(
    returns: np.ndarray,
    X0: np.ndarray,
    controls: np.ndarray,
    params: EvalParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate controls with the same realized-path objective used by CDP."""
    N, T = returns.shape

    if controls.shape != (N, T, 3):
        raise ValueError(f"Expected controls shape {(N, T, 3)}, but got {controls.shape}")

    p_d, surv, D, alphat, R_t, K = compute_model_arrays(T, params)
    Vc, Vx = make_direct_utility(params, K)

    total_utilities = np.zeros(N, dtype=float)
    wealth_paths = np.zeros((N, T + 1), dtype=float)
    step_utilities = np.zeros((N, T), dtype=float)
    used_return_paths = np.zeros((N, T), dtype=float)
    wealth_paths[:, 0] = X0

    for i in range(N):
        X = float(X0[i])
        total = 0.0

        for t in range(T):
            rho, b, c = controls[i, t]
            rho = float(np.clip(rho, 0.0, 1.0))
            b = float(max(b, 0.0))
            c = float(max(c, 0.0))

            used_return = params.r + rho * (float(returns[i, t]) - params.r)
            used_return_paths[i, t] = used_return

            E1 = Vc(c * X) * surv[t] * D[t]
            temp2 = X + (b * X) / (alphat[t] if alphat[t] != 0.0 else 1e-12)
            E2 = Vx(temp2) * p_d[t] * D[t]
            u_t = E1 + E2

            step_utilities[i, t] = u_t
            total += u_t

            X = X * (1.0 + used_return - b - c) + R_t[t]
            wealth_paths[i, t + 1] = X

        terminal = Vx(wealth_paths[i, T]) * surv[T] * D[T]
        step_utilities[i, T - 1] += terminal
        total_utilities[i] = total + terminal

    return total_utilities, wealth_paths, step_utilities, used_return_paths


def print_violation_debug(
    idx: int,
    returns: np.ndarray,
    pfdp_controls: np.ndarray,
    cdp_controls: np.ndarray,
    X_pfdp: np.ndarray,
    X_cdp: np.ndarray,
    u_pfdp_steps: np.ndarray,
    u_cdp_steps: np.ndarray,
) -> None:
    print("\nFirst violation details")
    print("-----------------------")
    print(f"Scenario index: {idx}")
    print()
    print(
        "t | return | "
        "PFDP(rho,b,c) | CDP(rho,b,c) | "
        "PFDP X_t -> X_next | CDP X_t -> X_next | "
        "PFDP u_t | CDP u_t"
    )
    print("-" * 150)

    T = returns.shape[1]
    for t in range(T):
        grho, gb, gc = pfdp_controls[idx, t]
        prho, pb, pc = cdp_controls[idx, t]

        print(
            f"{t:2d} | "
            f"{returns[idx, t]: .8f} | "
            f"({grho:.6f}, {gb:.6f}, {gc:.6f}) | "
            f"({prho:.6f}, {pb:.6f}, {pc:.6f}) | "
            f"{X_pfdp[idx, t]:.8f} -> {X_pfdp[idx, t + 1]:.8f} | "
            f"{X_cdp[idx, t]:.8f} -> {X_cdp[idx, t + 1]:.8f} | "
            f"{u_pfdp_steps[idx, t]: .8f} | "
            f"{u_cdp_steps[idx, t]: .8f}"
        )


def save_plots(
    split: str,
    U_pfdp: np.ndarray,
    U_cdp: np.ndarray,
    diff: np.ndarray,
    plots_dir: Path,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"\nSkipping plots; matplotlib unavailable: {e!r}")
        return

    plots_dir.mkdir(parents=True, exist_ok=True)

    lo = float(np.nanmin([np.nanmin(U_pfdp), np.nanmin(U_cdp)]))
    hi = float(np.nanmax([np.nanmax(U_pfdp), np.nanmax(U_cdp)]))

    plt.figure(figsize=(6, 6))
    plt.scatter(U_pfdp, U_cdp, s=18, alpha=0.55)
    plt.plot([lo, hi], [lo, hi], color="black", linewidth=1)
    plt.xlabel("PFDP Utility")
    plt.ylabel("CDP Utility")
    plt.title(f"PFDP vs CDP Utility ({split.title()})")
    plt.tight_layout()
    scatter_path = plots_dir / f"{split}_pfdp_vs_cdp_utility_scatter.png"
    plt.savefig(scatter_path, dpi=160)
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(diff, bins=40)
    plt.axvline(0.0, color="black", linewidth=1)
    plt.xlabel("PFDP utility minus CDP utility")
    plt.ylabel("Scenario count")
    plt.title(f"Utility gap ({split})")
    plt.tight_layout()
    gap_path = plots_dir / f"{split}_utility_gap_hist.png"
    plt.savefig(gap_path, dpi=160)
    plt.close()

    ratio = U_cdp / np.where(U_pfdp == 0.0, np.nan, U_pfdp)
    plt.figure(figsize=(7, 4))
    plt.hist(ratio[np.isfinite(ratio)], bins=40)
    plt.axvline(1.0, color="black", linewidth=1)
    plt.xlabel("CDP utility / PFDP utility")
    plt.ylabel("Scenario count")
    plt.title(f"Utility ratio ({split})")
    plt.tight_layout()
    ratio_path = plots_dir / f"{split}_utility_ratio_hist.png"
    plt.savefig(ratio_path, dpi=160)
    plt.close()

    print("\nSaved plots:")
    print(f"  {scatter_path}")
    print(f"  {gap_path}")
    print(f"  {ratio_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare PFDP vs CDP using the updated shared model evaluator."
    )
    parser.add_argument("--pfdp", default=str(DEFAULT_PFDP), help="Path to PFDP pickle file")
    parser.add_argument("--cdp", default=str(DEFAULT_CDP), help="Path to CDP pickle file")
    parser.add_argument("--split", default="test", choices=["train", "test"])
    parser.add_argument("--tol", type=float, default=1e-8)
    parser.add_argument("--r", type=float, default=0.02)
    parser.add_argument("--delta", type=float, default=0.5)
    parser.add_argument("--epsilon", type=float, default=0.9)
    parser.add_argument("--gamma", type=float, default=0.02)
    parser.add_argument("--v", type=float, default=0.005)
    parser.add_argument("--k-base-legacy", type=float, default=40_000)
    parser.add_argument("--risk-multiplier", type=float, default=2.0)
    parser.add_argument("--A", type=float, default=0.001)
    parser.add_argument("--B", type=float, default=0.09)
    parser.add_argument("--y-min", type=float, default=1e-12)
    parser.add_argument("--plots-dir", default=str(PROJECT_ROOT / "outputs" / "pfdp_vs_cdp_plots"))

    args = parser.parse_args()

    pfdp = load_pickle(args.pfdp)
    cdp = load_pickle(args.cdp)
    params = extract_model_params(pfdp, args.split, args)

    pfdp_data = validate_split(pfdp, args.split, "PFDP")
    cdp_data = validate_split(cdp, args.split, "CDP")

    returns_pfdp = np.asarray(pfdp_data["returns"], dtype=float)
    returns_cdp = np.asarray(cdp_data["returns"], dtype=float)
    X0_pfdp = np.asarray(pfdp_data["X_path"][:, 0], dtype=float)
    X0_cdp = np.asarray(cdp_data["X_path"][:, 0], dtype=float)

    if returns_pfdp.shape != returns_cdp.shape:
        raise ValueError(
            f"Return shape mismatch: PFDP {returns_pfdp.shape}, CDP {returns_cdp.shape}"
        )
    if not np.allclose(returns_pfdp, returns_cdp):
        raise ValueError("PFDP and CDP returns do not match.")
    if not np.allclose(X0_pfdp, X0_cdp):
        raise ValueError("PFDP and CDP initial wealth values do not match.")

    pfdp_controls = stack_controls(pfdp_data, params)
    cdp_controls = stack_controls(cdp_data, params)

    U_pfdp, X_pfdp, u_pfdp_steps, _ = evaluate_policy_on_path(
        returns_pfdp, X0_pfdp, pfdp_controls, params
    )
    U_cdp, X_cdp, u_cdp_steps, _ = evaluate_policy_on_path(
        returns_pfdp, X0_pfdp, cdp_controls, params
    )

    diff = U_pfdp - U_cdp
    violations = np.where(diff < -params.violation_tol)[0]

    print("PFDP vs CDP")
    print("===========")
    print(f"Split: {args.split}")
    print(f"PFDP file: {args.pfdp}")
    print(f"CDP file: {args.cdp}")
    print(f"Scenarios: {len(diff)}")
    print(f"Time steps: {returns_pfdp.shape[1]}")
    print()
    print("Utility difference: PFDP - CDP")
    print(f"Min:  {diff.min(): .12f}")
    print(f"Mean: {diff.mean(): .12f}")
    print(f"Max:  {diff.max(): .12f}")
    print(f"Violations where CDP > PFDP beyond tolerance {params.violation_tol}: {len(violations)}")

    stored_pfdp = np.asarray(pfdp_data.get("utility", np.full_like(U_pfdp, np.nan)), dtype=float)
    stored_cdp = np.asarray(
        cdp_data.get("utility", np.full_like(U_cdp, np.nan)), dtype=float
    )
    print()
    print("Stored-vs-recomputed utility checks")
    print(f"Max abs PFDP diff: {np.nanmax(np.abs(stored_pfdp - U_pfdp)): .12f}")
    print(f"Max abs CDP diff:  {np.nanmax(np.abs(stored_cdp - U_cdp)): .12f}")

    save_plots(args.split, U_pfdp, U_cdp, diff, Path(args.plots_dir))

    if len(violations) == 0:
        print("\nPASS: No CDP > PFDP violations found using this evaluator.")
    else:
        print("\nFAIL: CDP beats PFDP in at least one scenario.")
        print("Inspect utility comparability, controls, and whether PFDP's discrete grid is coarse.")
        print_violation_debug(
            int(violations[0]),
            returns_pfdp,
            pfdp_controls,
            cdp_controls,
            X_pfdp,
            X_cdp,
            u_pfdp_steps,
            u_cdp_steps,
        )


if __name__ == "__main__":
    main()
