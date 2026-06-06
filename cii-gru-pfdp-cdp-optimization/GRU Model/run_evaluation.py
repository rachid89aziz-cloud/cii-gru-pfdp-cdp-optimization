import os

import torch
from torch.utils.data import DataLoader

from config import TrainConfig
from data_utils import ess, load_dp_pickle, validate_new_schema
from dataset import DPSeqDataset
from model import GRUPolicy
from train_utils import evaluate_rollout_utility, evaluate_supervised, save_utility_results


def main():
    cfg = TrainConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    data_path = cfg.resolve_data_path()
    print("Using dataset:", data_path)
    if not os.path.exists(cfg.model_path):
        raise FileNotFoundError(f"Missing trained model weights: {cfg.model_path}")

    data = load_dp_pickle(data_path)
    validate_new_schema(data["test"], "test")
    test_split = data["test"]

    practical_data = None
    practical_path = cfg.resolve_practical_data_path()
    if os.path.exists(practical_path):
        print("Using CDP comparison dataset:", practical_path)
        practical_data = load_dp_pickle(practical_path)
        validate_new_schema(practical_data["test"], "CDP test")
    test_ds = DPSeqDataset(test_split, eps=cfg.eps)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    print(f"Test scenarios: {test_split['returns'].shape[0]} | ESS ~ {ess(test_split['weights']):.1f}")

    model = GRUPolicy(
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        head_size=cfg.head_size,
        dropout=cfg.dropout,
    ).to(device)
    state = torch.load(cfg.model_path, map_location=device)
    model.load_state_dict(state)

    metrics = evaluate_supervised(model, test_loader, device)
    practical_test = practical_data["test"] if practical_data is not None else None
    utility_summary, utility_rows = evaluate_rollout_utility(model, test_split, cfg, device, practical_test)

    print("Supervised TEST metrics:", metrics)
    print("Rollout utility TEST summary:", utility_summary)
    save_utility_results(utility_rows, utility_summary, cfg.utility_csv, cfg.utility_summary_json)


if __name__ == "__main__":
    main()
