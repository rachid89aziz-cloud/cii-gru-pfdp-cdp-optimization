"""
PyTorch dataset for the updated GRU architecture.

Inputs:
- r_seq: returns only, used by the GRU
- x_seq: log wealth, fused with h_t in the decision head

Targets:
- y = [rho_t, b_t, c_t]

Notes:
- a_t is not stored or predicted; it is derived later as 1 - b_t - c_t.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from data_utils import validate_new_schema


class DPSeqDataset(Dataset):
    def __init__(self, split_dict: dict, eps: float = 1e-8):
        validate_new_schema(split_dict, split_name="dataset split")
        self.eps = eps

        self.returns = np.asarray(split_dict["returns"], dtype=np.float32)   # (N, T)
        self.X_path = np.asarray(split_dict["X_path"], dtype=np.float32)     # (N, T+1)
        self.rho_path = np.asarray(split_dict["rho_path"], dtype=np.float32) # (N, T)
        self.b_path = np.asarray(split_dict["b_path"], dtype=np.float32)     # (N, T)
        self.c_path = np.asarray(split_dict["c_path"], dtype=np.float32)     # (N, T)
        self.weights = np.asarray(split_dict["weights"], dtype=np.float32)   # (N,)

        self.N, self.T = self.returns.shape
        if self.X_path.shape != (self.N, self.T + 1):
            raise ValueError(
                f"Expected X_path shape {(self.N, self.T + 1)}, got {self.X_path.shape}"
            )

    def __len__(self):
        return self.N

    def __getitem__(self, idx: int):
        # T-1 period problem: decisions at absolute t=1,...,T-1.
        # GRU input at step k (decision at t=k+1): r_{k} = returns[k], the lagged return.
        # Wealth input at step k: x_{k+1} = X_path[k+1].
        # Targets: DP decisions at t=1,...,T-1.
        r_seq = self.returns[idx, :-1, None].astype(np.float32)          # (T-1, 1): r_0,...,r_{T-2}
        x_t = self.X_path[idx, 1:-1]                                      # (T-1,):   x_1,...,x_{T-1}
        log_x = np.log(np.maximum(x_t, self.eps))
        x_seq = log_x[:, None].astype(np.float32)                         # (T-1, 1)
        y = np.stack([self.rho_path[idx, 1:],
                      self.b_path[idx, 1:],
                      self.c_path[idx, 1:]], axis=1).astype(np.float32)   # (T-1, 3)
        w = np.array([self.weights[idx]], dtype=np.float32)

        return (
            torch.from_numpy(r_seq),
            torch.from_numpy(x_seq),
            torch.from_numpy(y),
            torch.from_numpy(w),
        )
