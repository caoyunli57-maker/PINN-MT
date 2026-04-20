"""Synthetic dataset generation for 10-layer MT models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .layered_model import LayeredModel, ten_layer_benchmarks
from .mt1d_forward import add_relative_gaussian_noise, model_mt_response


@dataclass(frozen=True)
class DatasetSplit:
    models: np.ndarray
    rho_a: np.ndarray
    phase_deg: np.ndarray
    conductivity_profiles: np.ndarray


def _sample_uniform_model(ranges: dict[str, list[float]], num_layers: int, rng: np.random.Generator) -> LayeredModel:
    rho = [float(rng.uniform(*ranges[f"rho{idx + 1}_range_ohm_m"])) for idx in range(num_layers)]
    thickness = [float(rng.uniform(*ranges[f"h{idx + 1}_range_m"])) for idx in range(num_layers - 1)]
    return LayeredModel(tuple(rho), tuple(thickness))


def _sample_from_modes(modes: list[dict], rng: np.random.Generator) -> LayeredModel:
    weights = np.asarray([float(mode.get("weight", 1.0)) for mode in modes], dtype=np.float64)
    weights = weights / weights.sum()
    mode = modes[int(rng.choice(len(modes), p=weights))]
    base_rho = np.asarray(mode["base_rho_ohm_m"], dtype=np.float64)
    base_h = np.asarray(mode["base_thickness_m"], dtype=np.float64)
    log_rho_std = float(mode.get("log10_rho_std", 0.06))
    log_h_std = float(mode.get("log10_h_std", 0.05))
    smooth_strength = float(mode.get("smooth_strength", 0.35))

    log_rho = np.log10(base_rho) + rng.normal(0.0, log_rho_std, size=base_rho.shape[0])
    log_h = np.log10(base_h) + rng.normal(0.0, log_h_std, size=base_h.shape[0])

    for idx in range(1, log_rho.shape[0]):
        delta = log_rho[idx] - log_rho[idx - 1]
        log_rho[idx] = log_rho[idx - 1] + (1.0 - smooth_strength) * delta
    for idx in range(1, log_h.shape[0]):
        delta = log_h[idx] - log_h[idx - 1]
        log_h[idx] = log_h[idx - 1] + (1.0 - smooth_strength) * delta

    rho = np.clip(np.power(10.0, log_rho), float(mode.get("rho_min_ohm_m", 3.0)), float(mode.get("rho_max_ohm_m", 3000.0)))
    thickness = np.clip(np.power(10.0, log_h), float(mode.get("h_min_m", 20.0)), float(mode.get("h_max_m", 2500.0)))
    return LayeredModel(tuple(float(v) for v in rho), tuple(float(v) for v in thickness))


def _sample_model(ranges: dict[str, list[float]], num_layers: int, rng: np.random.Generator) -> LayeredModel:
    mode = str(ranges.get("sampling_mode", "uniform")).lower()
    if mode == "structured":
        modes = list(ranges.get("modes", []))
        if not modes:
            raise ValueError("Structured sampling requires a non-empty 'modes' list.")
        return _sample_from_modes(modes, rng)
    return _sample_uniform_model(ranges, num_layers, rng)


def _generate_split(
    num_samples: int,
    ranges: dict[str, list[float]],
    num_layers: int,
    z_grid_m: np.ndarray,
    frequencies_hz: np.ndarray,
    noise_std: float,
    rng: np.random.Generator,
) -> DatasetSplit:
    models = []
    rho_a_values = []
    phase_values = []
    sigma_profiles = []
    for _ in range(num_samples):
        model = _sample_model(ranges, num_layers, rng)
        _, rho_a, phase_deg = model_mt_response(model, frequencies_hz)
        models.append(model.parameter_vector())
        rho_a_values.append(add_relative_gaussian_noise(rho_a, noise_std, rng))
        phase_values.append(add_relative_gaussian_noise(phase_deg, noise_std, rng))
        sigma_profiles.append(model.conductivity_profile(z_grid_m))
    return DatasetSplit(
        models=np.stack(models, axis=0),
        rho_a=np.stack(rho_a_values, axis=0),
        phase_deg=np.stack(phase_values, axis=0),
        conductivity_profiles=np.stack(sigma_profiles, axis=0),
    )


def build_dataset(config: dict) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(config["seed"]))
    num_layers = int(config["modeling"]["num_layers"])
    frequencies_hz = np.asarray(config["frequencies_hz"], dtype=np.float64)
    z_grid_m = np.linspace(
        0.0,
        float(config["depth"]["z_max_m"]),
        int(config["depth"]["n_depths"]),
        dtype=np.float64,
    )
    noise_std = float(config["noise"]["relative_gaussian_std"])

    train = _generate_split(
        num_samples=int(config["num_train"]),
        ranges=config["models"]["train"],
        num_layers=num_layers,
        z_grid_m=z_grid_m,
        frequencies_hz=frequencies_hz,
        noise_std=noise_std,
        rng=rng,
    )
    test = _generate_split(
        num_samples=int(config["num_test"]),
        ranges=config["models"]["test"],
        num_layers=num_layers,
        z_grid_m=z_grid_m,
        frequencies_hz=frequencies_hz,
        noise_std=noise_std,
        rng=rng,
    )

    benchmark_names = []
    benchmark_models = []
    benchmark_rho = []
    benchmark_phase = []
    benchmark_sigma = []
    for name, model in ten_layer_benchmarks().items():
        _, rho_a, phase_deg = model_mt_response(model, frequencies_hz)
        benchmark_names.append(name)
        benchmark_models.append(model.parameter_vector())
        benchmark_rho.append(rho_a)
        benchmark_phase.append(phase_deg)
        benchmark_sigma.append(model.conductivity_profile(z_grid_m))

    return {
        "num_layers": np.asarray(num_layers, dtype=np.int64),
        "frequencies_hz": frequencies_hz,
        "z_grid_m": z_grid_m,
        "train_models": train.models,
        "train_rho_a": train.rho_a,
        "train_phase_deg": train.phase_deg,
        "train_sigma": train.conductivity_profiles,
        "test_models": test.models,
        "test_rho_a": test.rho_a,
        "test_phase_deg": test.phase_deg,
        "test_sigma": test.conductivity_profiles,
        "benchmark_names": np.asarray(benchmark_names),
        "benchmark_models": np.stack(benchmark_models, axis=0),
        "benchmark_rho_a": np.stack(benchmark_rho, axis=0),
        "benchmark_phase_deg": np.stack(benchmark_phase, axis=0),
        "benchmark_sigma": np.stack(benchmark_sigma, axis=0),
    }


def save_dataset(dataset: dict[str, np.ndarray], output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output_path, **dataset)
    return output_path
