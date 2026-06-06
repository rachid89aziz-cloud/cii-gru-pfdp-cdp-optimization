"""
Updated architecture:
    h_t = GRU(r_t, h_{t-1})
    (rho_t, b_t, c_t) = Head(x_t, h_t)

Constraints enforced by construction:
- 0 <= rho <= 1
- 0 <= b <= 1
- 0 <= c <= 1 - b

Then a = 1 - b - c is derived, not predicted.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GRUPolicy(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_layers: int,
        head_size: int,
        return_input_dim: int = 1,
        wealth_dim: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.return_input_dim = return_input_dim
        self.wealth_dim = wealth_dim

        self.gru = nn.GRU(
            input_size=return_input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc1 = nn.Linear(hidden_size + wealth_dim, head_size)
        self.fc2 = nn.Linear(head_size, 3)

    @staticmethod
    def _constrain_outputs(raw: torch.Tensor) -> torch.Tensor:
        rho = torch.sigmoid(raw[..., 0:1])
        b = torch.sigmoid(raw[..., 1:2])
        c = (1.0 - b) * torch.sigmoid(raw[..., 2:3])
        return torch.cat([rho, b, c], dim=-1)

    def forward(self, r_seq: torch.Tensor, x_seq: torch.Tensor) -> torch.Tensor:
        if r_seq.dim() != 3 or x_seq.dim() != 3:
            raise ValueError("Expected r_seq and x_seq to have shape (B, T, 1)")
        if r_seq.shape[:2] != x_seq.shape[:2]:
            raise ValueError("r_seq and x_seq must have the same batch/time dimensions")

        h, _ = self.gru(r_seq)                  # (B, T, H)
        fusion = torch.cat([x_seq, h], dim=-1) # (B, T, H+1)
        z = F.relu(self.fc1(fusion))
        raw = self.fc2(z)
        return self._constrain_outputs(raw)

    def step(self, r_t: torch.Tensor, x_t: torch.Tensor, h_prev: torch.Tensor | None = None):
        """
        One-step rollout helper.
        r_t: (B, 1) or (B, 1, 1)
        x_t: (B, 1) or (B, 1, 1)
        h_prev: (num_layers, B, H)
        Returns:
            y_t: (B, 3)
            h_new: (num_layers, B, H)
        """
        if r_t.dim() == 2:
            r_t = r_t.unsqueeze(1)
        if x_t.dim() == 2:
            x_t = x_t.unsqueeze(1)
        h_seq, h_new = self.gru(r_t, h_prev)
        fusion = torch.cat([x_t, h_seq], dim=-1)
        z = F.relu(self.fc1(fusion))
        raw = self.fc2(z)
        y_t = self._constrain_outputs(raw).squeeze(1)
        return y_t, h_new
