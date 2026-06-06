"""
Main runner for Task 4 pipeline.
Usage: python main_run.py
"""
from pathlib import Path
from dp_solver_loader import load_dp_solver_from_file
from dataset_io import create_output_dir, save_json, save_pkl
from importance_sampling_scenarios import generate_weighted_scenarios
from dp_dataset_builder import build_dp_dataset
import pipeline_config as cfg
from datetime import datetime
import numpy as np


# ============================================================
# NEW: helper for log-uniform X0 sampling
# ============================================================
def sample_X0(X0_min, X0_max, rng=None):
    """
    Sample one X0 from a log-uniform distribution.

    Formula (your requirement):
      X0 = exp( Uniform(log(X0_min), log(X0_max)) )

    Using numpy only.
    """
    rng = np.random.default_rng() if rng is None else rng
    return float(np.exp(rng.uniform(np.log(X0_min), np.log(X0_max))))


def sample_X0_values(N, X0_min, X0_max, seed):
    """
    Vectorized sampling: one X0 per scenario.
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.log(X0_min), np.log(X0_max)
    return np.exp(rng.uniform(lo, hi, size=N)).astype(float)


def main_run():
    # PROJECT_ROOT is folder containing this script
    PROJECT_ROOT = Path(__file__).resolve().parent
    OUTPUT_DIR = create_output_dir(PROJECT_ROOT)

    # DP solver path (load-by-path to handle unusual filename)
    DP_SOLVER_PATH = PROJECT_ROOT / "task2_solver_compat_wrapper.py"
    functional_interface = load_dp_solver_from_file(DP_SOLVER_PATH)

    # Seeds
    SEED = cfg.SEED
    master_rng = np.random.default_rng(SEED)
    TRAIN_SEED = int(master_rng.integers(0, 2**31 - 1))
    TEST_SEED = int(master_rng.integers(0, 2**31 - 1))

    # NEW: separate seeds for X0 sampling (so it’s reproducible and auditable)
    X0_TRAIN_SEED = int(master_rng.integers(0, 2**31 - 1))
    X0_TEST_SEED = int(master_rng.integers(0, 2**31 - 1))

    # Scenario parameters
    T = cfg.T
    S0 = cfg.S0
    Z0 = cfg.Z0
    sigma_S = cfg.sigma_S
    sigma_Z = cfg.sigma_Z

    # Generate train scenarios (auto-tune)
    train_out = generate_weighted_scenarios(
        T=T, N=cfg.N_train,
        S0=S0, Z0=Z0, sigma_S=sigma_S, sigma_Z=sigma_Z,
        seed=TRAIN_SEED,
        auto_tune=True,
        target_ess_ratio=cfg.target_ess_ratio,
        candidate_factors=cfg.candidate_factors,
        verbose=True,
    )

    selected_factor = float(train_out["diagnostics"]["importance_factor"])

    # Generate test scenarios (reuse selected factor)
    test_out = generate_weighted_scenarios(
        T=T, N=cfg.N_test,
        S0=S0, Z0=Z0, sigma_S=sigma_S, sigma_Z=sigma_Z,
        seed=TEST_SEED,
        auto_tune=False,
        importance_factor=selected_factor,
        verbose=True,
    )

    # DP params (base params)
    DP_PARAMS = dict(cfg.DP_PARAMS)

    # ============================================================
    # NEW: Sample per-scenario X0 values
    # ============================================================
    if getattr(cfg, "randomize_X0", False):
        if cfg.X0_dist != "loguniform":
            raise ValueError("This project version expects X0_dist='loguniform' as specified.")
        X0_train = sample_X0_values(cfg.N_train, cfg.X0_min, cfg.X0_max, X0_TRAIN_SEED)
        X0_test = sample_X0_values(cfg.N_test, cfg.X0_min, cfg.X0_max, X0_TEST_SEED)
    else:
        # fallback: keep legacy fixed X0 behavior (uses solver default)
        X0_train = None
        X0_test = None

    # Header/meta
    header = {
        "MASTER_SEED": SEED,
        "TRAIN_SEED": TRAIN_SEED,
        "TEST_SEED": TEST_SEED,
        "importance_factor_used": selected_factor,
        "scenario_params": {"T": T, "S0": S0, "Z0": Z0, "sigma_S": sigma_S, "sigma_Z": sigma_Z},
        # NEW: record X0 sampling configuration for reproducibility
        "X0_randomization": {
            "enabled": bool(getattr(cfg, "randomize_X0", False)),
            "dist": getattr(cfg, "X0_dist", None),
            "X0_min": float(getattr(cfg, "X0_min", float("nan"))),
            "X0_max": float(getattr(cfg, "X0_max", float("nan"))),
            "X0_TRAIN_SEED": X0_TRAIN_SEED,
            "X0_TEST_SEED": X0_TEST_SEED,
        }
    }

    # Save header
    save_json(OUTPUT_DIR / "header.json", header)

    # Build datasets (DP solve per scenario)
    train_ds = build_dp_dataset(
        train_out["returns"], train_out["weights"],
        functional_interface=functional_interface,
        dp_params=DP_PARAMS,
        header=header,
        dataset_name="train",
        progress_every=cfg.progress_every,
        X0_values=X0_train,          # NEW: per-scenario X0
    )

    test_ds = build_dp_dataset(
        test_out["returns"], test_out["weights"],
        functional_interface=functional_interface,
        dp_params=DP_PARAMS,
        header=header,
        dataset_name="test",
        progress_every=cfg.progress_every,
        X0_values=X0_test,           # NEW: per-scenario X0
    )

    scenario_dp_results = {
        "header": header,
        "train": train_ds,
        "test": test_ds,
    }
    save_pkl(OUTPUT_DIR / "results_direct_utility_M1_100_8000train_2000test.pkl", scenario_dp_results)

    # Minimal progress prints
    now = datetime.utcnow().isoformat()
    print(f"Datasets saved to: {OUTPUT_DIR} at {now}")


if __name__ == "__main__":
    main_run()
