from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np


def _default_paths():
    from config import TrainConfig
    cfg = TrainConfig()
    return cfg.metrics_csv, cfg.utility_csv, cfg.out_dir


DEFAULT_CSV_PATH, DEFAULT_UTILITY_CSV, DEFAULT_OUT_DIR = _default_paths()

def read_metrics(csv_path: str) -> Dict[str, List[float]]:
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "val_mse": float(row["val_mse"]),
                "val_mae": float(row["val_mae"]),
                "rho_mae": float(row["rho_mae"]),
                "rho_accuracy": float(row.get("rho_accuracy", "nan")),
                "rho_mismatch_rate": float(row.get("rho_mismatch_rate", "nan")),
                "b_mae": float(row["b_mae"]),
                "c_mae": float(row["c_mae"]),
                "feas_violation": float(row["feas_violation"]),
                "epoch_seconds": float(row["epoch_seconds"]),
            })

    # Sort by epoch and keep the last row if an epoch appears more than once
    rows = sorted(rows, key=lambda r: r["epoch"])
    deduped = {}
    for row in rows:
        deduped[row["epoch"]] = row
    rows = [deduped[e] for e in sorted(deduped.keys())]

    metrics = {
        "epoch": [r["epoch"] for r in rows],
        "train_loss": [r["train_loss"] for r in rows],
        "val_mse": [r["val_mse"] for r in rows],
        "val_mae": [r["val_mae"] for r in rows],
        "rho_mae": [r["rho_mae"] for r in rows],
        "rho_accuracy": [r["rho_accuracy"] for r in rows],
        "rho_mismatch_rate": [r["rho_mismatch_rate"] for r in rows],
        "b_mae": [r["b_mae"] for r in rows],
        "c_mae": [r["c_mae"] for r in rows],
        "feas_violation": [r["feas_violation"] for r in rows],
        "epoch_seconds": [r["epoch_seconds"] for r in rows],
    }
    return metrics



def read_utility_rows(csv_path: str):
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(v) for k, v in row.items()})
    return rows


def save_plot(x, y, title: str, xlabel: str, ylabel: str, filename: str):
    plt.figure()
    plt.plot(x, y, marker="o")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH)
    parser.add_argument("--utility-csv", default=DEFAULT_UTILITY_CSV)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    metrics = read_metrics(args.csv)
    epochs = metrics["epoch"]

    save_plot(epochs, metrics["train_loss"], "Training Loss vs Epoch", "Epoch", "Train Loss", os.path.join(args.out_dir, "train_loss.png"))
    save_plot(epochs, metrics["val_mse"], "Validation MSE vs Epoch", "Epoch", "Validation MSE", os.path.join(args.out_dir, "val_mse.png"))
    save_plot(epochs, metrics["val_mae"], "Validation MAE vs Epoch", "Epoch", "Validation MAE", os.path.join(args.out_dir, "val_mae.png"))
    save_plot(epochs, metrics["rho_mae"], "Validation rho MAE vs Epoch", "Epoch", "rho MAE", os.path.join(args.out_dir, "rho_mae.png"))
    if np.isfinite(metrics["rho_accuracy"]).any():
        save_plot(epochs, metrics["rho_accuracy"], "Validation rho Accuracy vs Epoch", "Epoch", "rho Accuracy", os.path.join(args.out_dir, "rho_accuracy.png"))
        save_plot(epochs, metrics["rho_mismatch_rate"], "Validation rho Mismatch Rate vs Epoch", "Epoch", "rho Mismatch Rate", os.path.join(args.out_dir, "rho_mismatch_rate.png"))
    save_plot(epochs, metrics["b_mae"], "Validation b MAE vs Epoch", "Epoch", "b MAE", os.path.join(args.out_dir, "b_mae.png"))
    save_plot(epochs, metrics["c_mae"], "Validation c MAE vs Epoch", "Epoch", "c MAE", os.path.join(args.out_dir, "c_mae.png"))
    save_plot(epochs, metrics["feas_violation"], "Feasibility Violation vs Epoch", "Epoch", "max(0, b+c-1)", os.path.join(args.out_dir, "feas_violation.png"))
    save_plot(epochs, metrics["epoch_seconds"], "Epoch Time vs Epoch", "Epoch", "Seconds", os.path.join(args.out_dir, "epoch_seconds.png"))

    if os.path.exists(args.utility_csv):
        rows = read_utility_rows(args.utility_csv)
        pfdp = np.array([r["gold_utility"] for r in rows])
        cdp = np.array([r["practical_utility"] for r in rows])
        nn = np.array([r["model_utility"] for r in rows])
        pfdp_gap = np.array([r["gold_minus_model_gap"] for r in rows])
        cdp_gap = np.array([r["practical_minus_model_gap"] for r in rows])
        pfdp_ratio = np.array([r["model_to_gold_ratio"] for r in rows])
        cdp_ratio = np.array([r["model_to_practical_ratio"] for r in rows])

        plt.figure()
        plt.scatter(pfdp, nn, s=12)
        lo = min(pfdp.min(), nn.min())
        hi = max(pfdp.max(), nn.max())
        plt.plot([lo, hi], [lo, hi], linestyle="--")
        plt.title("Utility Comparison: GRU vs PFDP")
        plt.xlabel("PFDP Utility")
        plt.ylabel("GRU Utility")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "pfdp_vs_gru_utility_scatter.png"))
        plt.close()

        plt.figure()
        plt.hist(pfdp_gap, bins=30)
        plt.title("PFDP - GRU Utility Gap")
        plt.xlabel("PFDP Utility - GRU Utility")
        plt.ylabel("Count")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "pfdp_minus_gru_utility_gap_hist.png"))
        plt.close()

        plt.figure()
        plt.hist(pfdp_ratio[np.isfinite(pfdp_ratio)], bins=30)
        plt.title("GRU / PFDP Utility Ratio")
        plt.xlabel("GRU Utility / PFDP Utility")
        plt.ylabel("Count")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out_dir, "gru_to_pfdp_utility_ratio_hist.png"))
        plt.close()

        if np.isfinite(cdp).any():
            plt.figure()
            plt.scatter(cdp, nn, s=12)
            mask = np.isfinite(cdp) & np.isfinite(nn)
            lo = min(cdp[mask].min(), nn[mask].min())
            hi = max(cdp[mask].max(), nn[mask].max())
            plt.plot([lo, hi], [lo, hi], linestyle="--")
            plt.title("Utility Comparison: GRU vs CDP")
            plt.xlabel("CDP Utility")
            plt.ylabel("GRU Utility")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "cdp_vs_gru_utility_scatter.png"))
            plt.close()

            plt.figure()
            plt.hist(cdp_gap[np.isfinite(cdp_gap)], bins=30)
            plt.title("CDP - GRU Utility Gap")
            plt.xlabel("CDP Utility - GRU Utility")
            plt.ylabel("Count")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "cdp_minus_gru_utility_gap_hist.png"))
            plt.close()

            plt.figure()
            plt.hist(cdp_ratio[np.isfinite(cdp_ratio)], bins=30)
            plt.title("GRU / CDP Utility Ratio")
            plt.xlabel("GRU Utility / CDP Utility")
            plt.ylabel("Count")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(args.out_dir, "gru_to_cdp_utility_ratio_hist.png"))
            plt.close()

    print(f"Saved plots to {args.out_dir}")


if __name__ == "__main__":
    main()
