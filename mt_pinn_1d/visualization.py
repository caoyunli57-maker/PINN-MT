"""Visualization utilities for 10-layer baseline/PINN comparison."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-pinn-dis")

import matplotlib
import numpy as np
from matplotlib import pyplot as plt

matplotlib.use("Agg")

from .result_archive import latest_previous_result_for_result


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_path(root: Path, path: Path) -> Path:
    return path if path.is_absolute() else root / path


def _metric_vector(result: dict[str, Any]) -> np.ndarray:
    return np.asarray(
        [
            result["best_val_loss"],
            result["test_metrics"]["loss"],
            result["test_metrics"]["loss_param"],
            result["test_metrics"]["loss_physics"],
        ],
        dtype=float,
    )


def _same_summary(lhs: dict[str, Any], rhs: dict[str, Any]) -> bool:
    return bool(np.allclose(_metric_vector(lhs), _metric_vector(rhs), rtol=1.0e-9, atol=1.0e-12))


def plot_baseline_vs_pinn(baseline_result: dict[str, Any], pinn_result: dict[str, Any], output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("10-layer MT inversion: baseline vs dataset PINN", fontsize=15, y=0.98)

    ax = axes[0]
    baseline_history = baseline_result["history_tail"]
    pinn_history = pinn_result["history_tail"]
    ax.semilogy(
        [record["epoch"] for record in baseline_history],
        [record["train"]["loss"] for record in baseline_history],
        color="#1f77b4",
        linewidth=2.0,
        label="Baseline train",
    )
    ax.semilogy(
        [record["epoch"] for record in baseline_history],
        [record["val"]["loss"] for record in baseline_history],
        color="#1f77b4",
        linewidth=2.0,
        linestyle="--",
        label="Baseline val",
    )
    ax.semilogy(
        [record["epoch"] for record in pinn_history],
        [record["train"]["loss"] for record in pinn_history],
        color="#d62728",
        linewidth=2.0,
        label="PINN train",
    )
    ax.semilogy(
        [record["epoch"] for record in pinn_history],
        [record["val"]["loss"] for record in pinn_history],
        color="#d62728",
        linewidth=2.0,
        linestyle="--",
        label="PINN val",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Optimization traces")
    ax.legend()

    ax = axes[1]
    labels = ["best_val", "test", "test_param", "test_physics"]
    baseline_metrics = _metric_vector(baseline_result)
    pinn_metrics = _metric_vector(pinn_result)
    x = np.arange(len(labels), dtype=float)
    width = 0.34
    ax.bar(x - width / 2.0, baseline_metrics, width=width, color="#1f77b4", label="Baseline")
    ax.bar(x + width / 2.0, pinn_metrics, width=width, color="#d62728", label="PINN")
    ax.set_xticks(x, labels)
    ax.set_yscale("log")
    ax.set_ylabel("Loss")
    ax.set_title("Validation and test metrics")
    ax.legend()
    for idx, value in enumerate(baseline_metrics):
        ax.text(idx - width / 2.0, value * 1.12, f"{value:.2e}", ha="center", va="bottom", fontsize=8)
    for idx, value in enumerate(pinn_metrics):
        ax.text(idx + width / 2.0, value * 1.12, f"{value:.2e}", ha="center", va="bottom", fontsize=8)

    fig.text(
        0.5,
        0.02,
        (
            f"Shared split sizes: train={baseline_result['train_size']}  "
            f"val={baseline_result['val_size']}  test={baseline_result['test_size']}  "
            f"layers={baseline_result['num_layers']}"
        ),
        ha="center",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.96))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def plot_pinn_progress_vs_baseline(
    baseline_result: dict[str, Any],
    previous_pinn_result: dict[str, Any],
    current_pinn_result: dict[str, Any],
    output_path: Path,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("10-layer MT inversion: current PINN vs previous PINN vs baseline", fontsize=15, y=0.98)

    labels = ["best_val", "test", "test_param", "test_physics"]
    baseline_metrics = _metric_vector(baseline_result)
    previous_metrics = _metric_vector(previous_pinn_result)
    current_metrics = _metric_vector(current_pinn_result)
    x = np.arange(len(labels), dtype=float)
    width = 0.25

    ax = axes[0]
    ax.bar(x - width, baseline_metrics, width=width, color="#1f77b4", label="Baseline")
    ax.bar(x, previous_metrics, width=width, color="#7f7f7f", label="Previous PINN")
    ax.bar(x + width, current_metrics, width=width, color="#d62728", label="Current PINN")
    ax.set_xticks(x, labels)
    ax.set_yscale("log")
    ax.set_ylabel("Loss")
    ax.set_title("Absolute metrics")
    ax.legend()

    ax = axes[1]
    prev_ratio = previous_metrics / np.maximum(baseline_metrics, 1.0e-12)
    current_ratio = current_metrics / np.maximum(baseline_metrics, 1.0e-12)
    ax.axhline(1.0, color="#444444", linewidth=1.2, linestyle="--")
    ax.bar(x - width / 2.0, prev_ratio, width=width, color="#7f7f7f", label="Previous PINN / Baseline")
    ax.bar(x + width / 2.0, current_ratio, width=width, color="#d62728", label="Current PINN / Baseline")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Ratio")
    ax.set_title("Relative to baseline (<1 is better)")
    ax.legend()
    for idx, value in enumerate(prev_ratio):
        ax.text(idx - width / 2.0, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    for idx, value in enumerate(current_ratio):
        ax.text(idx + width / 2.0, value + 0.03, f"{value:.2f}", ha="center", va="bottom", fontsize=8)

    fig.text(
        0.5,
        0.02,
        (
            f"Shared split sizes: train={baseline_result['train_size']}  "
            f"val={baseline_result['val_size']}  test={baseline_result['test_size']}  "
            f"layers={baseline_result['num_layers']}"
        ),
        ha="center",
        fontsize=11,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.96))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def generate_main_visualization(
    root: Path,
    baseline_result_path: Path,
    pinn_result_path: Path,
    output_dir: Path,
    previous_pinn_result_path: Path | None = None,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_result = _load_json(_resolve_path(root, baseline_result_path))
    pinn_result = _load_json(_resolve_path(root, pinn_result_path))
    output_path = output_dir / "baseline_vs_pinn.png"
    plot_baseline_vs_pinn(baseline_result, pinn_result, output_path)
    outputs = {"baseline_vs_pinn": output_path}

    previous_candidate = previous_pinn_result_path
    if previous_candidate is None:
        previous_candidate = latest_previous_result_for_result(root, pinn_result_path)
    if previous_candidate is not None:
        resolved_previous = _resolve_path(root, previous_candidate)
        if resolved_previous.exists():
            previous_pinn_result = _load_json(resolved_previous)
            if not _same_summary(pinn_result, previous_pinn_result):
                history_output = output_dir / "pinn_current_previous_baseline.png"
                plot_pinn_progress_vs_baseline(baseline_result, previous_pinn_result, pinn_result, history_output)
                outputs["pinn_current_previous_baseline"] = history_output
    return outputs
