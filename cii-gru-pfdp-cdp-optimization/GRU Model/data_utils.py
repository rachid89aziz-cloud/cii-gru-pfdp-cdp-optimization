import os
import pickle
from typing import Dict

import numpy as np
import torch


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dp_pickle(pkl_path: str) -> Dict:
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"Pickle not found: {pkl_path}")
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    add_missing_rho_paths(data)
    return data


def ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=np.float64)
    s1 = w.sum() + 1e-12
    s2 = (w * w).sum() + 1e-12
    return float((s1 * s1) / s2)


REQUIRED_SPLIT_KEYS = {"returns", "X_path", "b_path", "c_path", "weights", "utility"}


def add_missing_rho_paths(data: Dict, r: float = 0.02) -> None:
    for split_name in ("train", "test"):
        split = data.get(split_name)
        if not isinstance(split, dict) or "rho_path" in split or "returns" not in split:
            continue
        split["rho_path"] = (np.asarray(split["returns"], dtype=np.float64) >= r).astype(np.float64)


def validate_new_schema(split_dict: Dict, split_name: str = "split"):
    missing = REQUIRED_SPLIT_KEYS - set(split_dict.keys())
    if missing:
        raise KeyError(
            f"{split_name} is missing required keys for the updated schema: {sorted(missing)}"
        )


def get_x0_array(split_dict: Dict) -> np.ndarray:
    if "X0" in split_dict:
        return np.asarray(split_dict["X0"], dtype=np.float64)
    return np.asarray(split_dict["X_path"], dtype=np.float64)[:, 0]
