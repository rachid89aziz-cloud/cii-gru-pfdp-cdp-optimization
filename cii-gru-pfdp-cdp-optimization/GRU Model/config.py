import os
from dataclasses import dataclass


@dataclass
class TrainConfig:
    seed: int = 42
    eps: float = 1e-8
    val_frac: float = 0.2
    batch_size: int = 256

    hidden_size: int = 64
    num_layers: int = 1
    head_size: int = 64
    dropout: float = 0.0

    epochs: int = 200
    lr: float = 1e-3
    grad_clip: float = 1.0
    patience: int = 10
    min_delta: float = 1e-6

    # Utility / DP parameters used for rollout evaluation.
    risk_free_rate: float = 0.02
    delta: float = 0.5
    epsilon: float = 0.9
    gamma: float = 0.02
    v: float = 0.005
    K_base_legacy: float = 40_000.0
    risk_multiplier: float = 2.0
    A: float = 0.001
    B: float = 0.09
    y_min: float = 1e-12
    income_base: float = 40_000.0
    income_growth: float = 0.005
    rho_threshold: float = 0.5

    project_root: str = os.path.dirname(os.path.dirname(__file__))
    target_name: str = "pfdp"
    dataset_filename: str = "results_direct_utility_M1_100_8000train_2000test.pkl"
    practical_dataset_filename: str = "results_practical_direct_utility_M1_100_8000train_2000test.pkl"
    run_name: str = "gru_pfdp_cdp_direct_utility_M1_100_8000train_2000test"
    out_dir: str = os.path.join(project_root, "outputs", run_name)

    @property
    def model_path(self) -> str:
        return os.path.join(self.out_dir, "gru_policy_rho_bc.pt")

    @property
    def metrics_csv(self) -> str:
        return os.path.join(self.out_dir, "metrics_rho_bc.csv")

    @property
    def utility_csv(self) -> str:
        return os.path.join(self.out_dir, "utility_eval_test.csv")

    @property
    def utility_summary_json(self) -> str:
        return os.path.join(self.out_dir, "utility_summary_test.json")

    def resolve_data_path(self) -> str:
        candidates = [
            os.path.join(self.project_root, "outputs", self.dataset_filename),
            os.path.join(os.path.dirname(__file__), "data", self.dataset_filename),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

    def resolve_practical_data_path(self) -> str:
        candidates = [
            os.path.join(self.project_root, "outputs", self.practical_dataset_filename),
            os.path.join(os.path.dirname(__file__), "data", self.practical_dataset_filename),
        ]
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]
