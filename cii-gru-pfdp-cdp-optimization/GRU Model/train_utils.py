import csv
import json
import os
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


METRIC_FIELDS = [
    "epoch",
    "train_loss",
    "val_mse",
    "val_mae",
    "rho_mae",
    "rho_accuracy",
    "rho_mismatch_rate",
    "b_mae",
    "c_mae",
    "feas_violation",
    "epoch_seconds",
]


def weighted_mse(y_hat: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    per = (y_hat - y) ** 2
    per = per.mean(dim=(1, 2), keepdim=True)
    w = w / (w.mean() + 1e-8)
    return (w * per).mean()


@torch.no_grad()
def evaluate_supervised(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    sums = {
        "mse": 0.0,
        "mae": 0.0,
        "rho_mae": 0.0,
        "rho_accuracy": 0.0,
        "rho_mismatch_rate": 0.0,
        "b_mae": 0.0,
        "c_mae": 0.0,
        "feas_violation": 0.0,
    }
    n = 0

    for r_seq, x_seq, y, _w in loader:
        r_seq = r_seq.to(device)
        x_seq = x_seq.to(device)
        y = y.to(device)

        y_hat = model(r_seq, x_seq)
        mse = ((y_hat - y) ** 2).mean(dim=(1, 2))
        mae = (y_hat - y).abs().mean(dim=(1, 2))
        per_dim_mae = (y_hat - y).abs().mean(dim=1)
        rho_pred = (y_hat[..., 0] >= 0.5).float()
        rho_true = (y[..., 0] >= 0.5).float()
        rho_acc = (rho_pred == rho_true).float().mean(dim=1)
        rho_mismatch = 1.0 - rho_acc
        feas = torch.clamp(y_hat[..., 1] + y_hat[..., 2] - 1.0, min=0.0).mean(dim=1)

        batch_n = r_seq.shape[0]
        sums["mse"] += float(mse.sum().item())
        sums["mae"] += float(mae.sum().item())
        sums["rho_mae"] += float(per_dim_mae[:, 0].sum().item())
        sums["rho_accuracy"] += float(rho_acc.sum().item())
        sums["rho_mismatch_rate"] += float(rho_mismatch.sum().item())
        sums["b_mae"] += float(per_dim_mae[:, 1].sum().item())
        sums["c_mae"] += float(per_dim_mae[:, 2].sum().item())
        sums["feas_violation"] += float(feas.sum().item())
        n += batch_n

    return {k: v / max(n, 1) for k, v in sums.items()}


class UtilityEvaluator:
    def __init__(self, cfg):
        self.cfg = cfg
        self.delta = cfg.delta
        self.epsilon = cfg.epsilon
        self.gamma = cfg.gamma
        self.v = cfg.v
        self.K = (cfg.delta / cfg.epsilon) * (cfg.K_base_legacy ** (cfg.epsilon - cfg.delta))
        self.risk_free_rate = cfg.risk_free_rate
        self.rho_threshold = cfg.rho_threshold
        self.income_base = cfg.income_base
        self.income_growth = cfg.income_growth

        self.y_min = cfg.y_min

    def Vc(self, y: float) -> float:
        y_safe = float(y) if float(y) >= self.y_min else self.y_min
        return float((y_safe ** self.delta) / self.delta)

    def Vx(self, y: float) -> float:
        y_safe = float(y) if float(y) >= self.y_min else self.y_min
        return float((y_safe ** self.epsilon) / (self.K * self.epsilon))

    def prepare_paths(self, T: int, t_start: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # t_start: absolute age of the first period (0 for legacy, 1 for T-1 problem).
        # All hazard, discount, and survival quantities use absolute time throughout.
        t_idx = np.arange(t_start, t_start + T, dtype=float)
        hazard_vals = self.cfg.risk_multiplier * self.cfg.A * np.exp(self.cfg.B * t_idx)
        p_d = 1.0 - np.exp(-hazard_vals)
        surv = np.empty(T + 1, dtype=float)
        surv[0] = 1.0
        surv[1:] = np.cumprod(1.0 - p_d)
        Pd_bar = surv[:-1]
        # D[k] = exp(-gamma * (t_start + k)) for k=0,...,T (includes terminal at T).
        D = np.exp(-self.gamma * (t_start + np.arange(T + 1, dtype=float)))
        alphat = p_d / (1.0 - self.v)
        return p_d, Pd_bar, D, alphat

    def rollout_scenario(self, model: nn.Module, returns: np.ndarray, x1: float, device: torch.device) -> Dict[str, np.ndarray | float]:
        # Decisions at absolute t=1,...,T-1 (T-1 steps).
        # GRU input at step k: returns[k] = r_k (lagged; observed before deciding at t=k+1).
        # Applied return at step k: returns[k+1] = r_{k+1} (the risky return during period k+1).
        # Starting wealth: x1 (wealth at absolute t=1).
        T = int(len(returns))
        T_eff = T - 1
        income_path = self.income_base * (1.0 + np.arange(1, T, dtype=float) * self.income_growth)
        p_d, Pd_bar, D, alphat = self.prepare_paths(T_eff, t_start=1)

        x_in = float(x1)
        x_in_path = np.zeros(T_eff, dtype=np.float64)
        x_realized_path = np.zeros(T_eff, dtype=np.float64)
        rho_pred = np.zeros(T_eff, dtype=np.float64)
        b_pred = np.zeros(T_eff, dtype=np.float64)
        c_pred = np.zeros(T_eff, dtype=np.float64)
        utility_total = 0.0
        h_prev = None

        for k in range(T_eff):
            x_in_path[k] = x_in
            r_t = torch.tensor([[float(returns[k])]], dtype=torch.float32, device=device)
            x_t = torch.tensor([[np.log(max(x_in, self.cfg.eps))]], dtype=torch.float32, device=device)
            y_t, h_prev = model.step(r_t, x_t, h_prev)
            y_np = y_t.squeeze(0).detach().cpu().numpy()

            rho = float(np.clip(y_np[0], 0.0, 1.0))
            b = float(np.clip(y_np[1], 0.0, 1.0))
            c = float(np.clip(y_np[2], 0.0, 1.0 - b))
            rho_bin = 1.0 if rho >= self.rho_threshold else 0.0
            used_return = rho_bin * float(returns[k + 1]) + (1.0 - rho_bin) * self.risk_free_rate

            utility_total += self.Vc(c * x_in) * Pd_bar[k] * D[k]
            legacy_base = x_in + (b * x_in) / (alphat[k] if alphat[k] != 0.0 else 1e-12)
            utility_total += self.Vx(legacy_base) * p_d[k] * D[k]

            x_out = x_in * (1.0 + used_return - b - c) + income_path[k]
            x_out = max(x_out, self.cfg.eps)
            x_realized_path[k] = x_out
            rho_pred[k] = rho_bin
            b_pred[k] = b
            c_pred[k] = c
            x_in = x_out

        utility_total += self.Vx(x_in) * (np.prod(1.0 - p_d)) * D[T_eff]
        return {
            "x_in_path": x_in_path,
            "x_realized_path": x_realized_path,
            "rho_pred": rho_pred,
            "b_pred": b_pred,
            "c_pred": c_pred,
            "utility": float(utility_total),
        }


def _policy_utility_from_t1(evaluator: "UtilityEvaluator", returns: np.ndarray, x1: float,
                            rho_path: np.ndarray, b_path: np.ndarray, c_path: np.ndarray) -> float:
    """
    Recompute the DP utility for the T-1 period problem (absolute t=1,...,T-1) by
    rolling out the stored DP decisions from starting wealth x1.

    This is consistent with rollout_scenario: same absolute-time hazard/discount,
    same wealth dynamics, same income path, same utility lookups.
    Applied return at step k uses returns[k+1] (the risky return during period k+1).
    """
    T = int(len(returns))
    T_eff = T - 1
    income_path = evaluator.income_base * (1.0 + np.arange(1, T, dtype=float) * evaluator.income_growth)
    p_d, Pd_bar, D, alphat = evaluator.prepare_paths(T_eff, t_start=1)

    x_in = float(x1)
    utility_total = 0.0

    for k in range(T_eff):
        rho_bin = 1.0 if float(rho_path[k]) >= evaluator.rho_threshold else 0.0
        b = float(np.clip(b_path[k], 0.0, 1.0))
        c = float(np.clip(c_path[k], 0.0, 1.0 - b))
        used_return = rho_bin * float(returns[k + 1]) + (1.0 - rho_bin) * evaluator.risk_free_rate

        utility_total += evaluator.Vc(c * x_in) * Pd_bar[k] * D[k]
        legacy_base = x_in + (b * x_in) / (alphat[k] if alphat[k] != 0.0 else 1e-12)
        utility_total += evaluator.Vx(legacy_base) * p_d[k] * D[k]

        x_out = x_in * (1.0 + used_return - b - c) + income_path[k]
        x_in = max(x_out, evaluator.cfg.eps)

    utility_total += evaluator.Vx(x_in) * np.prod(1.0 - p_d) * D[T_eff]
    return float(utility_total)


def _dp_utility_from_t1(evaluator: "UtilityEvaluator", returns: np.ndarray, x1: float,
                         rho_dp: np.ndarray, b_dp: np.ndarray, c_dp: np.ndarray) -> float:
    return _policy_utility_from_t1(evaluator, returns, x1, rho_dp, b_dp, c_dp)


@torch.no_grad()
def evaluate_rollout_utility(model: nn.Module, split_dict: dict, cfg, device: torch.device, practical_split_dict: dict | None = None):
    model.eval()
    evaluator = UtilityEvaluator(cfg)

    returns = np.asarray(split_dict["returns"], dtype=np.float64)
    X_path = np.asarray(split_dict["X_path"], dtype=np.float64)
    x1_array = X_path[:, 1]   # starting wealth at absolute t=1 for both NN and DP
    rho_dp_all = np.asarray(split_dict["rho_path"], dtype=np.float64)[:, 1:]  # t=1,...,T-1
    b_dp_all   = np.asarray(split_dict["b_path"],   dtype=np.float64)[:, 1:]
    c_dp_all   = np.asarray(split_dict["c_path"],   dtype=np.float64)[:, 1:]

    practical_available = practical_split_dict is not None
    if practical_available:
        practical_returns = np.asarray(practical_split_dict["returns"], dtype=np.float64)
        if practical_returns.shape != returns.shape or not np.allclose(practical_returns, returns):
            raise ValueError("CDP split returns do not match PFDP split returns.")
        rho_practical_all = np.asarray(practical_split_dict["rho_path"], dtype=np.float64)[:, 1:]
        b_practical_all = np.asarray(practical_split_dict["b_path"], dtype=np.float64)[:, 1:]
        c_practical_all = np.asarray(practical_split_dict["c_path"], dtype=np.float64)[:, 1:]

    rows = []
    for i in range(len(returns)):
        rollout = evaluator.rollout_scenario(model, returns[i], x1_array[i], device)
        nn_u = float(rollout["utility"])
        dp_u = _dp_utility_from_t1(evaluator, returns[i], x1_array[i],
                                    rho_dp_all[i], b_dp_all[i], c_dp_all[i])
        practical_u = np.nan
        if practical_available:
            practical_u = _policy_utility_from_t1(
                evaluator,
                returns[i],
                x1_array[i],
                rho_practical_all[i],
                b_practical_all[i],
                c_practical_all[i],
            )
        ratio = nn_u / dp_u if abs(dp_u) > 1e-12 else np.nan
        practical_ratio = nn_u / practical_u if abs(practical_u) > 1e-12 else np.nan
        rows.append({
            "scenario": i,
            "model_utility": nn_u,
            "gold_utility": dp_u,
            "practical_utility": practical_u,
            "gold_minus_model_gap": dp_u - nn_u,
            "practical_minus_model_gap": practical_u - nn_u,
            "model_to_gold_ratio": ratio,
            "model_to_practical_ratio": practical_ratio,
        })

    model_u = np.array([r["model_utility"] for r in rows], dtype=np.float64)
    dp_u = np.array([r["gold_utility"] for r in rows], dtype=np.float64)
    practical_u = np.array([r["practical_utility"] for r in rows], dtype=np.float64)
    gaps = dp_u - model_u
    practical_gaps = practical_u - model_u
    ratios = np.array([r["model_to_gold_ratio"] for r in rows], dtype=np.float64)
    practical_ratios = np.array([r["model_to_practical_ratio"] for r in rows], dtype=np.float64)

    summary = {
        "mean_model_utility": float(np.nanmean(model_u)),
        "mean_gold_utility": float(np.nanmean(dp_u)),
        "mean_practical_utility": float(np.nanmean(practical_u)),
        "mean_gold_minus_model_gap": float(np.nanmean(gaps)),
        "median_gold_minus_model_gap": float(np.nanmedian(gaps)),
        "max_gold_minus_model_gap": float(np.nanmax(gaps)),
        "mean_practical_minus_model_gap": float(np.nanmean(practical_gaps)),
        "median_practical_minus_model_gap": float(np.nanmedian(practical_gaps)),
        "max_practical_minus_model_gap": float(np.nanmax(practical_gaps)),
        "mean_model_to_gold_ratio": float(np.nanmean(ratios)),
        "median_model_to_gold_ratio": float(np.nanmedian(ratios)),
        "mean_model_to_practical_ratio": float(np.nanmean(practical_ratios)),
        "median_model_to_practical_ratio": float(np.nanmedian(practical_ratios)),
        "pct_model_le_gold": float(np.mean(model_u <= dp_u + 1e-8)),
        "pct_model_le_practical": float(np.nanmean(model_u <= practical_u + 1e-8)),
        "num_scenarios": int(len(rows)),
    }
    return summary, rows


def save_utility_results(rows, summary, csv_path: str, summary_json_path: str):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "scenario",
            "model_utility",
            "gold_utility",
            "practical_utility",
            "gold_minus_model_gap",
            "practical_minus_model_gap",
            "model_to_gold_ratio",
            "model_to_practical_ratio",
        ])
        writer.writeheader()
        writer.writerows(rows)
    with open(summary_json_path, "w") as f:
        json.dump(summary, f, indent=2)


def _init_csv(csv_path: str):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            first_line = f.readline().strip()
        existing_fields = first_line.split(",") if first_line else []
        if existing_fields == METRIC_FIELDS:
            return
        backup_path = csv_path + ".bak_old_header"
        if not os.path.exists(backup_path):
            os.replace(csv_path, backup_path)

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(METRIC_FIELDS)


def _append_csv(csv_path: str, row: Dict[str, float]):
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([row[field] for field in METRIC_FIELDS])


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    grad_clip: float,
    patience: int,
    min_delta: float,
    metrics_csv: str,
):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    _init_csv(metrics_csv)

    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, n_seen = 0.0, 0

        for r_seq, x_seq, y, w in train_loader:
            r_seq = r_seq.to(device)
            x_seq = x_seq.to(device)
            y = y.to(device)
            w = w.to(device)

            optimizer.zero_grad()
            y_hat = model(r_seq, x_seq)
            loss = weighted_mse(y_hat, y, w)
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += float(loss.item()) * r_seq.shape[0]
            n_seen += r_seq.shape[0]

        train_loss = total_loss / max(n_seen, 1)
        val_metrics = evaluate_supervised(model, val_loader, device)
        epoch_seconds = time.time() - t0

        print(
            f"Epoch {epoch:03d} | train_loss={train_loss:.6f} | "
            f"val_mse={val_metrics['mse']:.6f} val_mae={val_metrics['mae']:.6f} | "
            f"rho_mae={val_metrics['rho_mae']:.6f} rho_acc={val_metrics['rho_accuracy']:.4f} "
            f"b_mae={val_metrics['b_mae']:.6f} c_mae={val_metrics['c_mae']:.6f} | "
            f"feas_violation={val_metrics['feas_violation']:.2e} | {epoch_seconds:.1f}s"
        )

        _append_csv(metrics_csv, {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mse": val_metrics["mse"],
            "val_mae": val_metrics["mae"],
            "rho_mae": val_metrics["rho_mae"],
            "rho_accuracy": val_metrics["rho_accuracy"],
            "rho_mismatch_rate": val_metrics["rho_mismatch_rate"],
            "b_mae": val_metrics["b_mae"],
            "c_mae": val_metrics["c_mae"],
            "feas_violation": val_metrics["feas_violation"],
            "epoch_seconds": epoch_seconds,
        })

        current_val = val_metrics["mse"]
        if current_val < best_val - min_delta:
            best_val = current_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
