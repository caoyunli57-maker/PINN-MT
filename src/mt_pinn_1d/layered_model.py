"""Generic layered-earth parameterization utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LayeredModel:
    rho_ohm_m: tuple[float, ...]
    thickness_m: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.rho_ohm_m) < 2:
            raise ValueError("LayeredModel requires at least two resistivity values.")
        if len(self.thickness_m) != len(self.rho_ohm_m) - 1:
            raise ValueError("thickness_m must have one fewer element than rho_ohm_m.")

    @property
    def num_layers(self) -> int:
        return len(self.rho_ohm_m)

    @property
    def sigma_s_per_m(self) -> np.ndarray:
        return 1.0 / np.asarray(self.rho_ohm_m, dtype=np.float64)

    @property
    def h_m(self) -> np.ndarray:
        return np.asarray(self.thickness_m, dtype=np.float64)

    def parameter_vector(self) -> np.ndarray:
        return np.asarray([*self.rho_ohm_m, *self.thickness_m], dtype=np.float64)

    def conductivity_profile(self, z_m: np.ndarray) -> np.ndarray:
        z_m = np.asarray(z_m, dtype=np.float64)
        sigma = np.full_like(z_m, self.sigma_s_per_m[-1], dtype=np.float64)
        top = 0.0
        for idx, thickness in enumerate(self.h_m):
            bottom = top + float(thickness)
            sigma = np.where((z_m >= top) & (z_m < bottom), self.sigma_s_per_m[idx], sigma)
            top = bottom
        return sigma


def ten_layer_benchmarks() -> dict[str, LayeredModel]:
    return {
        "descending_resistive": LayeredModel(
            rho_ohm_m=(40.0, 60.0, 80.0, 120.0, 180.0, 260.0, 380.0, 550.0, 800.0, 1200.0),
            thickness_m=(80.0, 120.0, 160.0, 220.0, 300.0, 420.0, 600.0, 850.0, 1200.0),
        ),
        "conductive_channel": LayeredModel(
            rho_ohm_m=(200.0, 180.0, 150.0, 20.0, 12.0, 18.0, 110.0, 250.0, 420.0, 700.0),
            thickness_m=(60.0, 90.0, 130.0, 180.0, 260.0, 360.0, 520.0, 760.0, 1100.0),
        ),
        "alternating_stack": LayeredModel(
            rho_ohm_m=(50.0, 400.0, 70.0, 500.0, 90.0, 650.0, 120.0, 800.0, 160.0, 950.0),
            thickness_m=(70.0, 90.0, 110.0, 150.0, 220.0, 320.0, 470.0, 700.0, 1000.0),
        ),
    }
