from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import pickle

import numpy as np

from cdp_solver import audit_uses_no_future_information, cdp_rollout, model_state_from_split
from validation import compare_pfdp_cdp, validate_cdp_pickle


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pickle(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def extract_params(source: dict):
    header = source.get("header", {})
    params = {}
    for key in ("dp_params_base", "dp_params", "params"):
        if isinstance(header.get(key), dict):
            params.update(header[key])
    for split_name in ("train", "test"):
        split_header = source.get(split_name, {}).get("header", {})
        for key in ("dp_params_base", "dp_params", "params"):
            if isinstance(split_header.get(key), dict):
                params.update(split_header[key])
        if params:
            break
    params.update({"plot": False, "verbose": False})
    return params


def starting_wealth(split: dict, *, start_index: int = 0):
    returns = np.asarray(split["returns"], dtype=float)
    if "X0" in split:
        x0 = np.asarray(split["X0"], dtype=float).ravel()
        if x0.shape[0] == returns.shape[0] and start_index == 0:
            return x0
    if "X_path" not in split:
        raise KeyError("Could not find X0 or X_path in source split.")
    x_path = np.asarray(split["X_path"], dtype=float)
    if x_path.ndim != 2 or x_path.shape[0] != returns.shape[0]:
        raise ValueError("Source X_path must be shaped (N, T+1).")
    if start_index < 0 or start_index >= x_path.shape[1]:
        raise ValueError(f"start_index={start_index} is outside source X_path.")
    return x_path[:, start_index]


def build_split(name: str, source_split: dict, params: dict, *, start_index: int, progress_every: int):
    returns = np.asarray(source_split["returns"], dtype=float)
    weights = np.asarray(
        source_split.get("weights", np.ones(returns.shape[0]) / returns.shape[0]),
        dtype=float,
    ).ravel()
    x0_values = starting_wealth(source_split, start_index=start_index)
    state_name, state_all = model_state_from_split(source_split)
    N, T = returns.shape

    X_all = np.full((N, T + 1), np.nan, dtype=float)
    c_all = np.full((N, T), np.nan, dtype=float)
    b_all = np.full((N, T), np.nan, dtype=float)
    rho_all = np.full((N, T), np.nan, dtype=float)
    used_all = np.full((N, T), np.nan, dtype=float)
    forecast_all = np.full((N, T), np.nan, dtype=float)
    U_all = np.full(N, np.nan, dtype=float)
    Upath_all = np.full((N, T), np.nan, dtype=float)
    no_future = np.ones(N, dtype=bool)
    errors = []

    for i in range(N):
        try:
            out = cdp_rollout(
                returns[i],
                x0=float(x0_values[i]),
                params=params,
                state_path=state_all[i],
                state_name=state_name,
            )
            X_all[i] = out["X_path"]
            c_all[i] = out["c_path"]
            b_all[i] = out["b_path"]
            rho_all[i] = out["rho_path"]
            used_all[i] = out["used_return_path"]
            forecast_all[i] = out["forecast_state_path"]
            U_all[i] = float(out["utility"])
            Upath_all[i] = out["utility_path"]
            no_future[i] = audit_uses_no_future_information(out["information_audit"])
        except Exception as e:
            no_future[i] = False
            errors.append({"i": int(i), "error": repr(e)})

        if progress_every and (i + 1) % progress_every == 0:
            print(f"[{name}] CDP solved {i + 1}/{N} (errors: {len(errors)})")

    return {
        "returns": returns,
        "X_path": X_all,
        "rho_path": rho_all,
        "b_path": b_all,
        "c_path": c_all,
        "weights": weights,
        "utility": U_all,
        "utility_path": Upath_all,
        "used_return_path": used_all,
        "forecast_state_path": forecast_all,
        "X0": x0_values,
        "state_name": state_name,
        "no_future_information_used": bool(np.all(no_future)),
        "errors": errors,
    }


def generate(source_path: Path, output_path: Path, *, splits, start_index: int, progress_every: int):
    source = load_pickle(source_path)
    params = extract_params(source)

    result = {
        "header": {
            "dataset_name": "scenario_practical_dp_results",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source_file": str(source_path),
            "method": "rolling_practical_dp_flat_observed_state",
            "information_constraint": "decision at t uses X_t and model state/history only through t-1; return_t is applied after decision",
            "gold_pickle_usage": "scenario container only; PFDP controls and value-table utilities are not used",
            "start_index": int(start_index),
            "dp_params_base": params,
            "strategy_fields": ["rho", "b", "c"],
        }
    }

    for split_name in splits:
        if split_name not in source:
            print(f"Skipping missing split: {split_name}")
            continue
        result[split_name] = build_split(
            split_name,
            source[split_name],
            params,
            start_index=start_index,
            progress_every=progress_every,
        )

    save_pickle(output_path, result)
    print(f"Saved: {output_path}")
    validate_cdp_pickle(source, result, start_index=start_index)
    compare_pfdp_cdp(source, result, split="test", plots_dir=ROOT / "plots", start_index=start_index)
    return result


def main():
    parser = argparse.ArgumentParser(description="Generate a CDP pickle from PFDP scenarios.")
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT / "outputs" / "results_direct_utility_M1_100_8000train_2000test.pkl"),
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "outputs" / "results_practical_direct_utility_M1_100_8000train_2000test.pkl"),
    )
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--start-index", type=int, default=0, help="Column of source X_path used as CDP starting wealth.")
    parser.add_argument("--progress-every", type=int, default=2)
    args = parser.parse_args()

    generate(
        Path(args.source),
        Path(args.output),
        splits=args.splits,
        start_index=args.start_index,
        progress_every=args.progress_every,
    )


if __name__ == "__main__":
    main()
