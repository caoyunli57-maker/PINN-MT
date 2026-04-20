"""Analytic 1D MT forward utilities for generic layered earth."""

from __future__ import annotations

import cmath
import math

import numpy as np
import torch

from .constants import MU0
from .layered_model import LayeredModel


def _layer_propagation_gamma(freq_hz: float, sigma_s_per_m: float) -> complex:
    omega = 2.0 * math.pi * freq_hz
    return cmath.sqrt(1j * omega * MU0 * sigma_s_per_m)


def surface_impedance_te(model: LayeredModel, freq_hz: float) -> complex:
    sigmas = model.sigma_s_per_m
    thicknesses = model.h_m
    gamma_bottom = _layer_propagation_gamma(freq_hz, float(sigmas[-1]))
    omega = 2.0 * math.pi * freq_hz
    impedance = 1j * omega * MU0 / gamma_bottom

    for sigma, thickness in zip(sigmas[-2::-1], thicknesses[::-1]):
        gamma = _layer_propagation_gamma(freq_hz, float(sigma))
        intrinsic = 1j * omega * MU0 / gamma
        tanh_term = cmath.tanh(gamma * float(thickness))
        impedance = intrinsic * (impedance + intrinsic * tanh_term) / (intrinsic + impedance * tanh_term)
    return impedance


def apparent_resistivity_phase_from_impedance(impedance: complex, freq_hz: float) -> tuple[float, float]:
    omega = 2.0 * math.pi * freq_hz
    rho_a = abs(impedance) ** 2 / (MU0 * omega)
    phase_deg = math.degrees(cmath.phase(impedance))
    return float(rho_a), float(phase_deg)


def model_mt_response(model: LayeredModel, frequencies_hz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    frequencies_hz = np.asarray(frequencies_hz, dtype=np.float64)
    impedance = np.asarray([surface_impedance_te(model, float(freq)) for freq in frequencies_hz], dtype=np.complex128)
    rho_phase = np.asarray(
        [apparent_resistivity_phase_from_impedance(z, float(freq)) for z, freq in zip(impedance, frequencies_hz)],
        dtype=np.float64,
    )
    return impedance, rho_phase[:, 0], rho_phase[:, 1]


def add_relative_gaussian_noise(values: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    if std <= 0.0:
        return values.copy()
    return values * (1.0 + rng.normal(loc=0.0, scale=std, size=values.shape))


def _complex_sqrt_imag(x: torch.Tensor) -> torch.Tensor:
    return torch.sqrt(torch.complex(torch.zeros_like(x), x))


def batched_layered_mt_response(model_params: torch.Tensor, frequencies_hz: torch.Tensor, epsilon: float = 1.0e-8) -> tuple[torch.Tensor, torch.Tensor]:
    n_layers = (model_params.shape[1] + 1) // 2
    rho = model_params[:, :n_layers]
    thickness = model_params[:, n_layers:]
    sigma = 1.0 / rho
    omega = 2.0 * math.pi * frequencies_hz[None, :]

    gamma_bottom = _complex_sqrt_imag(omega * MU0 * sigma[:, -1:])
    impedance = 1j * omega * MU0 / gamma_bottom

    for layer_idx in range(n_layers - 2, -1, -1):
        sigma_i = sigma[:, layer_idx:layer_idx + 1]
        thickness_i = thickness[:, layer_idx:layer_idx + 1]
        gamma = _complex_sqrt_imag(omega * MU0 * sigma_i)
        intrinsic = 1j * omega * MU0 / gamma
        tanh_term = torch.tanh(gamma * thickness_i)
        impedance = intrinsic * (impedance + intrinsic * tanh_term) / (intrinsic + impedance * tanh_term + epsilon)

    rho_a = torch.abs(impedance) ** 2 / (MU0 * omega + epsilon)
    phase_deg = torch.angle(impedance) * (180.0 / math.pi)
    return rho_a.real, phase_deg.real
