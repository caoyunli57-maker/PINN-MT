"""Utilities for true dataset-level PINN training."""

from __future__ import annotations

import torch


def log_frequency_norm(frequencies_hz: torch.Tensor) -> torch.Tensor:
    logf = torch.log10(frequencies_hz)
    return 2.0 * (logf - logf.min()) / (logf.max() - logf.min()).clamp_min(1.0e-12) - 1.0


def sample_collocation(
    *,
    batch_size: int,
    frequencies_hz: torch.Tensor,
    z_max_m: float,
    n_per_frequency: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n_freq = int(frequencies_hz.shape[0])
    total = n_freq * int(n_per_frequency)
    z_m = torch.rand(batch_size, total, 1, device=device) * float(z_max_m)
    z_norm = z_m / float(z_max_m)
    freq_grid = frequencies_hz.repeat_interleave(int(n_per_frequency)).view(1, total, 1).expand(batch_size, -1, -1)
    logf_grid = log_frequency_norm(frequencies_hz).repeat_interleave(int(n_per_frequency)).view(1, total, 1).expand(batch_size, -1, -1)
    return z_m, z_norm, freq_grid, logf_grid


def conductivity_profile(
    model_params: torch.Tensor,
    z_m: torch.Tensor,
    transition_half_width_m: float,
) -> torch.Tensor:
    n_layers = (model_params.shape[-1] + 1) // 2
    rho = model_params[..., :n_layers]
    thickness = model_params[..., n_layers:]
    sigma_layers = 1.0 / rho.clamp_min(1.0e-8)
    sigma = sigma_layers[..., :1].expand_as(z_m)
    boundary_depth = torch.zeros_like(z_m)
    width = float(transition_half_width_m)
    for idx in range(n_layers - 1):
        boundary_depth = boundary_depth + thickness[..., idx:idx + 1]
        gate = torch.sigmoid((z_m - boundary_depth) / width)
        next_sigma = sigma_layers[..., idx + 1:idx + 2]
        sigma = sigma * (1.0 - gate) + next_sigma * gate
    return sigma
