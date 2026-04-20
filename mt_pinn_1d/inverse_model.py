"""Baseline inverse network for generic layered MT regression."""

from __future__ import annotations

import torch
from torch import nn


class BoundedRegressionHead(nn.Module):
    def __init__(self, output_bounds: list[tuple[float, float]]) -> None:
        super().__init__()
        self.bounds = output_bounds

    def forward(self, raw: torch.Tensor) -> torch.Tensor:
        outputs = []
        for idx, (low, high) in enumerate(self.bounds):
            outputs.append(low + (high - low) * torch.sigmoid(raw[:, idx:idx + 1]))
        return torch.cat(outputs, dim=-1)


class MTInverseMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_hidden_layers: int, output_bounds: list[tuple[float, float]]) -> None:
        super().__init__()
        layers = [nn.Linear(input_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, len(output_bounds)))
        self.backbone = nn.Sequential(*layers)
        self.head = BoundedRegressionHead(output_bounds)
        self._reset()

    def _reset(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs))
