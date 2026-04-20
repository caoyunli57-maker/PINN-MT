"""Losses for batched supervised MT inversion."""

from __future__ import annotations

import torch

from .mt1d_forward import batched_layered_mt_response


def supervised_parameter_loss(predictions: torch.Tensor, targets: torch.Tensor, epsilon: float = 1.0e-8) -> torch.Tensor:
    n_layers = (predictions.shape[1] + 1) // 2
    pred_log_rho = torch.log10(predictions[:, :n_layers] + epsilon)
    targ_log_rho = torch.log10(targets[:, :n_layers] + epsilon)
    pred_log_h = torch.log10(predictions[:, n_layers:] + epsilon)
    targ_log_h = torch.log10(targets[:, n_layers:] + epsilon)
    return torch.mean((pred_log_rho - targ_log_rho) ** 2) + torch.mean((pred_log_h - targ_log_h) ** 2)


def physics_data_loss(predictions: torch.Tensor, observed_inputs: torch.Tensor, frequencies_hz: torch.Tensor, epsilon: float = 1.0e-8) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    n_freq = frequencies_hz.shape[0]
    observed_log_rho = observed_inputs[:, :n_freq]
    observed_phase_deg = observed_inputs[:, n_freq:] * 90.0
    pred_rho_a, pred_phase_deg = batched_layered_mt_response(predictions, frequencies_hz)
    loss_rho = torch.mean((torch.log10(pred_rho_a + epsilon) - observed_log_rho) ** 2)
    loss_phase = torch.mean(((pred_phase_deg - observed_phase_deg) / 90.0) ** 2)
    return loss_rho + loss_phase, {
        "pred_rho_a": pred_rho_a.detach(),
        "pred_phase_deg": pred_phase_deg.detach(),
        "loss_rho": loss_rho.detach(),
        "loss_phase": loss_phase.detach(),
    }
