"""True dataset-level PINN model with coupled parameter and field networks."""

from __future__ import annotations

import torch
from torch import nn

from .constants import MU0
from .inverse_model import MTInverseMLP
from .pinn_utils import log_frequency_norm


class TanhMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, num_hidden_layers: int) -> None:
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)
        self._reset()

    def _reset(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConditionedFieldNet(nn.Module):
    """Shared field network conditioned on predicted layered-earth parameters."""

    def __init__(self, hidden_dim: int, num_hidden_layers: int, alpha: float, frequency_embedding_scale: float, parameter_bounds: list[tuple[float, float]]) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.frequency_embedding_scale = float(frequency_embedding_scale)
        self.backbone = TanhMLP(2 + len(parameter_bounds), hidden_dim, 2, num_hidden_layers)
        log_lows = [torch.log10(torch.tensor(low, dtype=torch.float32)).item() for low, _ in parameter_bounds]
        log_highs = [torch.log10(torch.tensor(high, dtype=torch.float32)).item() for _, high in parameter_bounds]
        self.register_buffer("log_low", torch.tensor(log_lows, dtype=torch.float32))
        self.register_buffer("log_high", torch.tensor(log_highs, dtype=torch.float32))

    def normalize_parameters(self, model_params: torch.Tensor) -> torch.Tensor:
        log_values = torch.log10(model_params.clamp_min(1.0e-8))
        return 2.0 * (log_values - self.log_low) / (self.log_high - self.log_low).clamp_min(1.0e-6) - 1.0

    def forward(self, model_params: torch.Tensor, z_norm: torch.Tensor, log10f_norm: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat([z_norm, self.frequency_embedding_scale * log10f_norm, self.normalize_parameters(model_params)], dim=-1)
        raw = self.backbone(inputs)
        taper = torch.tanh(self.alpha * z_norm)
        e_real = 1.0 - taper * raw[..., :1]
        e_imag = taper * raw[..., 1:]
        return torch.cat([e_real, e_imag], dim=-1)


class DatasetPINNInverseModel(nn.Module):
    """Amortized inverse model with a parameter network and a Maxwell-coupled field network."""

    def __init__(
        self,
        input_dim: int,
        parameter_hidden_dim: int,
        parameter_num_hidden_layers: int,
        field_hidden_dim: int,
        field_num_hidden_layers: int,
        field_alpha: float,
        frequency_embedding_scale: float,
        parameter_bounds: list[tuple[float, float]],
    ) -> None:
        super().__init__()
        self.parameter_net = MTInverseMLP(input_dim, parameter_hidden_dim, parameter_num_hidden_layers, parameter_bounds)
        self.field_net = ConditionedFieldNet(field_hidden_dim, field_num_hidden_layers, field_alpha, frequency_embedding_scale, parameter_bounds)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.parameter_net(inputs)

    def frequency_norm(self, frequencies_hz: torch.Tensor) -> torch.Tensor:
        return log_frequency_norm(frequencies_hz)


def electric_to_magnetic(
    e_real: torch.Tensor,
    e_imag: torch.Tensor,
    d_e_real_dz: torch.Tensor,
    d_e_imag_dz: torch.Tensor,
    omega: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    gradient = torch.complex(d_e_real_dz.squeeze(-1), d_e_imag_dz.squeeze(-1))
    hy = gradient / (1j * omega.squeeze(-1) * MU0)
    return hy.real.unsqueeze(-1), hy.imag.unsqueeze(-1)
