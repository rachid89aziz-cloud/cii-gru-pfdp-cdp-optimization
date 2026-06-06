import os

import torch
from torch.utils.data import DataLoader, random_split

from config import TrainConfig
from data_utils import ess, load_dp_pickle, set_seed, validate_new_schema
from dataset import DPSeqDataset
from model import GRUPolicy
from train_utils import evaluate_rollout_utility, evaluate_supervised, save_utility_results, train


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_summary(cfg: TrainConfig, model: torch.nn.Module):
    print("\nModel Summary")
    print("-------------")
    print(f"Architecture: h_t = GRU(r_t, h_(t-1)); (rho_t, b_t, c_t) = Head(x_t, h_t)")
    print(f"Hidden size: {cfg.hidden_size}")
    print(f"Num layers:  {cfg.num_layers}")
    print(f"Head size:   {cfg.head_size}")
    print(f"Parameters:  {count_parameters(model):,}\n")


def main():
    cfg = TrainConfig()
    set_seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    data_path = cfg.resolve_data_path()
    print("Using dataset:", data_path)
    data = load_dp_pickle(data_path)
    validate_new_schema(data["train"], "train")
    validate_new_schema(data["test"], "test")

    practical_data = None
    practical_path = cfg.resolve_practical_data_path()
    if os.path.exists(practical_path):
        print("Using CDP comparison dataset:", practical_path)
        practical_data = load_dp_pickle(practical_path)
        validate_new_schema(practical_data["test"], "CDP test")

    train_full = DPSeqDataset(data["train"], eps=cfg.eps)
    test_ds = DPSeqDataset(data["test"], eps=cfg.eps)

    n_total = len(train_full)
    n_val = max(1, int(round(cfg.val_frac * n_total)))
    n_train = n_total - n_val
    train_ds, val_ds = random_split(
        train_full,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.seed),
    )

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)

    print(f"Train scenarios: {data['train']['returns'].shape[0]} | ESS ~ {ess(data['train']['weights']):.1f}")
    print(f"Test  scenarios: {data['test']['returns'].shape[0]} | ESS ~ {ess(data['test']['weights']):.1f}")

    model = GRUPolicy(
        hidden_size=cfg.hidden_size,
        num_layers=cfg.num_layers,
        head_size=cfg.head_size,
        dropout=cfg.dropout,
    ).to(device)

    print_model_summary(cfg, model)

    train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=cfg.epochs,
        lr=cfg.lr,
        grad_clip=cfg.grad_clip,
        patience=cfg.patience,
        min_delta=cfg.min_delta,
        metrics_csv=cfg.metrics_csv,
    )

    test_metrics = evaluate_supervised(model, test_loader, device)
    print("Supervised TEST metrics:", test_metrics)

    practical_test = practical_data["test"] if practical_data is not None else None
    utility_summary, utility_rows = evaluate_rollout_utility(model, data["test"], cfg, device, practical_test)
    print("Rollout utility TEST summary:", utility_summary)

    os.makedirs(cfg.out_dir, exist_ok=True)
    torch.save(model.state_dict(), cfg.model_path)
    save_utility_results(utility_rows, utility_summary, cfg.utility_csv, cfg.utility_summary_json)
    print(f"Saved model -> {cfg.model_path}")
    print(f"Saved utility CSV -> {cfg.utility_csv}")
    print(f"Saved utility summary -> {cfg.utility_summary_json}")


if __name__ == "__main__":
    main()
