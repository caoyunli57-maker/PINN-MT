"""Dataset utilities for train/validation/test MT inversion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class DatasetBundle:
    train_inputs: np.ndarray
    train_targets: np.ndarray
    val_inputs: np.ndarray
    val_targets: np.ndarray
    test_inputs: np.ndarray
    test_targets: np.ndarray
    frequencies_hz: np.ndarray
    z_grid_m: np.ndarray
    num_layers: int


def build_inverse_features(rho_a: np.ndarray, phase_deg: np.ndarray) -> np.ndarray:
    log_rho = np.log10(np.asarray(rho_a, dtype=np.float32))
    phase = np.asarray(phase_deg, dtype=np.float32) / 90.0
    return np.concatenate([log_rho, phase], axis=-1)


def load_inverse_bundle(npz_path: str | Path, val_fraction: float = 0.2, max_train_samples: int | None = None) -> DatasetBundle:
    data = np.load(npz_path, allow_pickle=True)
    train_x = build_inverse_features(data["train_rho_a"], data["train_phase_deg"])
    train_y = data["train_models"].astype(np.float32)
    test_x = build_inverse_features(data["test_rho_a"], data["test_phase_deg"])
    test_y = data["test_models"].astype(np.float32)
    if max_train_samples is not None:
        n_keep = max(2, min(int(max_train_samples), int(train_x.shape[0])))
        train_x = train_x[:n_keep]
        train_y = train_y[:n_keep]

    n_train = train_x.shape[0]
    n_val = max(1, int(round(n_train * val_fraction)))
    n_fit = n_train - n_val
    return DatasetBundle(
        train_inputs=train_x[:n_fit],
        train_targets=train_y[:n_fit],
        val_inputs=train_x[n_fit:],
        val_targets=train_y[n_fit:],
        test_inputs=test_x,
        test_targets=test_y,
        frequencies_hz=data["frequencies_hz"].astype(np.float32),
        z_grid_m=data["z_grid_m"].astype(np.float32),
        num_layers=int(np.asarray(data["num_layers"]).item()),
    )


class MTInverseDataset(Dataset):
    def __init__(self, inputs: np.ndarray, targets: np.ndarray) -> None:
        self.inputs = torch.tensor(inputs, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"inputs": self.inputs[index], "targets": self.targets[index]}
