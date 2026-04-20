"""Maxwell-coupled losses for true dataset-level MT PINN training."""

from __future__ import annotations

import math

import torch

from .constants import MU0
from .dataset_pinn_model import electric_to_magnetic
from .mt1d_forward import batched_layered_mt_response
from .pinn_utils import conductivity_profile, log_frequency_norm


def pde_residual_loss(
    field_net,
    model_params: torch.Tensor,
    z_m: torch.Tensor,
    z_norm: torch.Tensor,
    log10f_norm: torch.Tensor,
    frequencies_hz: torch.Tensor,
    z_max_m: float,
    transition_half_width_m: float,
) -> torch.Tensor:
    batch_size, total, _ = z_norm.shape
    flat_z_norm = z_norm.reshape(batch_size * total, 1).clone().requires_grad_(True)
    flat_z_m = z_m.reshape(batch_size * total, 1)
    flat_logf = log10f_norm.reshape(batch_size * total, 1)
    flat_freq = frequencies_hz.reshape(batch_size * total, 1)
    flat_params = model_params[:, None, :].expand(-1, total, -1).reshape(batch_size * total, -1)

    field = field_net(flat_params, flat_z_norm, flat_logf)
    e_real = field[:, :1]
    e_imag = field[:, 1:]
    d_e_real_dzn = torch.autograd.grad(e_real.sum(), flat_z_norm, create_graph=True, retain_graph=True)[0]
    d_e_imag_dzn = torch.autograd.grad(e_imag.sum(), flat_z_norm, create_graph=True, retain_graph=True)[0]
    d2_e_real_dzn2 = torch.autograd.grad(d_e_real_dzn.sum(), flat_z_norm, create_graph=True, retain_graph=True)[0]
    d2_e_imag_dzn2 = torch.autograd.grad(d_e_imag_dzn.sum(), flat_z_norm, create_graph=True, retain_graph=True)[0]

    sigma = conductivity_profile(flat_params, flat_z_m, transition_half_width_m)
    omega = 2.0 * math.pi * flat_freq
    e_complex = torch.complex(e_real, e_imag)
    d2_e_complex_dzn2 = torch.complex(d2_e_real_dzn2, d2_e_imag_dzn2)
    coeff = (float(z_max_m) ** 2) * omega * MU0 * sigma
    physics_term = torch.complex(torch.zeros_like(coeff), coeff) * e_complex
    residual = d2_e_complex_dzn2 - physics_term
    denominator = d2_e_complex_dzn2.abs() ** 2 + physics_term.abs() ** 2 + 1.0e-6
    return torch.mean((residual.abs() ** 2) / denominator)


def upper_boundary_loss(field_net, model_params: torch.Tensor, log10f_norm: torch.Tensor) -> torch.Tensor:
    batch_size = model_params.shape[0]
    n_freq = log10f_norm.shape[0]
    z0 = torch.zeros(batch_size * n_freq, 1, device=model_params.device)
    logf = log10f_norm.view(1, n_freq, 1).expand(batch_size, -1, -1).reshape(batch_size * n_freq, 1)
    flat_params = model_params[:, None, :].expand(-1, n_freq, -1).reshape(batch_size * n_freq, -1)
    field = field_net(flat_params, z0, logf)
    e_real = field[:, :1]
    e_imag = field[:, 1:]
    return torch.mean((e_real - 1.0) ** 2 + e_imag ** 2)


def lower_boundary_loss(
    field_net,
    model_params: torch.Tensor,
    log10f_norm: torch.Tensor,
    frequencies_hz: torch.Tensor,
    z_max_m: float,
) -> torch.Tensor:
    batch_size = model_params.shape[0]
    n_freq = log10f_norm.shape[0]
    z1 = torch.ones(batch_size * n_freq, 1, device=model_params.device).requires_grad_(True)
    logf = log10f_norm.view(1, n_freq, 1).expand(batch_size, -1, -1).reshape(batch_size * n_freq, 1)
    flat_params = model_params[:, None, :].expand(-1, n_freq, -1).reshape(batch_size * n_freq, -1)
    field = field_net(flat_params, z1, logf)
    e_real = field[:, :1]
    e_imag = field[:, 1:]

    d_e_real_dzn = torch.autograd.grad(e_real.sum(), z1, create_graph=True, retain_graph=True)[0]
    d_e_imag_dzn = torch.autograd.grad(e_imag.sum(), z1, create_graph=True, retain_graph=True)[0]

    n_layers = (model_params.shape[1] + 1) // 2
    sigma_n = (1.0 / flat_params[:, n_layers - 1:n_layers]).reshape(batch_size * n_freq, 1)
    omega = 2.0 * math.pi * frequencies_hz.view(1, n_freq, 1).expand(batch_size, -1, -1).reshape(batch_size * n_freq, 1)
    gamma = torch.sqrt(torch.complex(torch.zeros_like(omega), omega * MU0 * sigma_n))
    e_complex = torch.complex(e_real.squeeze(-1), e_imag.squeeze(-1))
    d_complex_dzn = torch.complex(d_e_real_dzn.squeeze(-1), d_e_imag_dzn.squeeze(-1))
    decay_term = float(z_max_m) * gamma.squeeze(-1) * e_complex
    residual = d_complex_dzn + decay_term
    denominator = d_complex_dzn.abs() ** 2 + decay_term.abs() ** 2 + 1.0e-6
    return torch.mean((residual.abs() ** 2) / denominator)


def _surface_response_from_field(
    field_net,
    model_params: torch.Tensor,
    frequencies_hz: torch.Tensor,
    z_max_m: float,
    epsilon: float = 1.0e-8,
) -> dict[str, torch.Tensor]:
    batch_size = model_params.shape[0]
    n_freq = frequencies_hz.shape[0]
    log10f_norm = log_frequency_norm(frequencies_hz)

    z0 = torch.zeros(batch_size * n_freq, 1, device=model_params.device).requires_grad_(True)
    logf = log10f_norm.view(1, n_freq, 1).expand(batch_size, -1, -1).reshape(batch_size * n_freq, 1)
    omega = 2.0 * math.pi * frequencies_hz.view(1, n_freq, 1).expand(batch_size, -1, -1).reshape(batch_size * n_freq, 1)
    flat_params = model_params[:, None, :].expand(-1, n_freq, -1).reshape(batch_size * n_freq, -1)
    field = field_net(flat_params, z0, logf)
    e_real = field[:, :1]
    e_imag = field[:, 1:]
    d_e_real_dzn = torch.autograd.grad(e_real.sum(), z0, create_graph=True, retain_graph=True)[0]
    d_e_imag_dzn = torch.autograd.grad(e_imag.sum(), z0, create_graph=True, retain_graph=True)[0]

    h_real, h_imag = electric_to_magnetic(
        e_real=e_real,
        e_imag=e_imag,
        d_e_real_dz=d_e_real_dzn / float(z_max_m),
        d_e_imag_dz=d_e_imag_dzn / float(z_max_m),
        omega=omega,
    )
    e_complex = torch.complex(e_real.squeeze(-1), e_imag.squeeze(-1))
    h_complex = torch.complex(h_real.squeeze(-1), h_imag.squeeze(-1))
    impedance = e_complex / (h_complex + epsilon)
    rho_a = torch.abs(impedance) ** 2 / (MU0 * omega.squeeze(-1) + epsilon)
    phase_deg = torch.angle(impedance) * (180.0 / math.pi)
    pred_log_rho = torch.log10(rho_a.reshape(batch_size, n_freq) + epsilon)
    pred_phase_deg = phase_deg.reshape(batch_size, n_freq)
    return {
        "pred_log_rho": pred_log_rho,
        "pred_phase_deg": pred_phase_deg,
        "pred_rho_a": rho_a.reshape(batch_size, n_freq),
    }


def surface_data_loss(
    field_net,
    model_params: torch.Tensor,
    observed_inputs: torch.Tensor,
    frequencies_hz: torch.Tensor,
    z_max_m: float,
    epsilon: float = 1.0e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    n_freq = frequencies_hz.shape[0]
    observed_log_rho = observed_inputs[:, :n_freq]
    observed_phase_deg = observed_inputs[:, n_freq:] * 90.0
    surface_response = _surface_response_from_field(field_net, model_params, frequencies_hz, z_max_m, epsilon=epsilon)
    pred_log_rho = surface_response["pred_log_rho"]
    pred_phase_deg = surface_response["pred_phase_deg"]

    loss_rho = torch.mean((pred_log_rho - observed_log_rho) ** 2)
    loss_phase = torch.mean(((pred_phase_deg - observed_phase_deg) / 90.0) ** 2)
    total = loss_rho + loss_phase
    return total, {
        "pred_rho_a": surface_response["pred_rho_a"].detach(),
        "pred_phase_deg": pred_phase_deg.detach(),
        "loss_rho": loss_rho.detach(),
        "loss_phase": loss_phase.detach(),
    }


def surface_consistency_loss(
    field_net,
    model_params: torch.Tensor,
    frequencies_hz: torch.Tensor,
    z_max_m: float,
    epsilon: float = 1.0e-8,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    surface_response = _surface_response_from_field(field_net, model_params, frequencies_hz, z_max_m, epsilon=epsilon)
    target_rho_a, target_phase_deg = batched_layered_mt_response(model_params, frequencies_hz, epsilon=epsilon)
    target_log_rho = torch.log10(target_rho_a.detach() + epsilon)
    target_phase_deg = target_phase_deg.detach()
    loss_rho = torch.mean((surface_response["pred_log_rho"] - target_log_rho) ** 2)
    loss_phase = torch.mean(((surface_response["pred_phase_deg"] - target_phase_deg) / 90.0) ** 2)
    total = loss_rho + loss_phase
    return total, {
        "target_rho_a": target_rho_a.detach(),
        "target_phase_deg": target_phase_deg.detach(),
        "pred_rho_a": surface_response["pred_rho_a"].detach(),
        "pred_phase_deg": surface_response["pred_phase_deg"].detach(),
        "loss_rho": loss_rho.detach(),
        "loss_phase": loss_phase.detach(),
    }
