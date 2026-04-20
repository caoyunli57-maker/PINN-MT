"""Run saved baseline/PINN checkpoints on a shared split and plot sample-level comparisons."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-pinn-dis")

import matplotlib
import numpy as np
import torch
from matplotlib import pyplot as plt

matplotlib.use("Agg")

ROOT = Path(__file__).resolve()
while not (ROOT / "src").exists():
    if ROOT.parent == ROOT:
        raise RuntimeError("Could not locate project root containing 'src'.")
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from mt_pinn_1d.dataset_pinn_model import DatasetPINNInverseModel
from mt_pinn_1d.inverse_dataset import load_inverse_bundle
from mt_pinn_1d.inverse_model import MTInverseMLP
from mt_pinn_1d.mt1d_forward import batched_layered_mt_response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-checkpoint", default="outputs/dataset_inverse_run/checkpoint.pt", type=str)
    parser.add_argument("--pinn-checkpoint", default="outputs/dataset_pinn_round2_small/checkpoint.pt", type=str)
    parser.add_argument("--output-dir", default="outputs/validation_examples", type=str)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--indices", nargs="*", type=int, default=None)
    parser.add_argument("--num-auto-examples", default=4, type=int)
    return parser.parse_args()


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _make_output_bounds(config: dict[str, Any], num_layers: int) -> list[tuple[float, float]]:
    rho_bounds = tuple(float(v) for v in config["model_bounds"]["rho_ohm_m"])
    h_bounds = tuple(float(v) for v in config["model_bounds"]["thickness_m"])
    return [rho_bounds] * num_layers + [h_bounds] * (num_layers - 1)


def _load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu")


def _normalize_data_signature(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_path": str(config["dataset_path"]),
        "val_fraction": float(config["data"]["val_fraction"]),
        "max_train_samples": config["data"].get("max_train_samples"),
    }


def _require_shared_data_split(baseline_config: dict[str, Any], pinn_config: dict[str, Any], split: str) -> None:
    baseline_signature = _normalize_data_signature(baseline_config)
    pinn_signature = _normalize_data_signature(pinn_config)
    if baseline_signature != pinn_signature:
        raise ValueError(
            "Checkpoint data settings do not match for a shared split comparison "
            f"(split={split}): baseline={baseline_signature}, pinn={pinn_signature}"
        )


def _build_model(checkpoint: dict[str, Any], input_dim: int, num_layers: int) -> torch.nn.Module:
    config = checkpoint["config"]
    network = config["network"]
    output_bounds = _make_output_bounds(config, num_layers)
    if "hidden_dim" in network:
        model = MTInverseMLP(
            input_dim=input_dim,
            hidden_dim=int(network["hidden_dim"]),
            num_hidden_layers=int(network["num_hidden_layers"]),
            output_bounds=output_bounds,
        )
    else:
        model = DatasetPINNInverseModel(
            input_dim=input_dim,
            parameter_hidden_dim=int(network["parameter_hidden_dim"]),
            parameter_num_hidden_layers=int(network["parameter_num_hidden_layers"]),
            field_hidden_dim=int(network["field_hidden_dim"]),
            field_num_hidden_layers=int(network["field_num_hidden_layers"]),
            field_alpha=float(network["hard_constraint_alpha"]),
            frequency_embedding_scale=float(network["frequency_embedding_scale"]),
            parameter_bounds=output_bounds,
        )
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def _select_split(bundle, split: str) -> tuple[np.ndarray, np.ndarray]:
    if split == "train":
        return bundle.train_inputs, bundle.train_targets
    if split == "val":
        return bundle.val_inputs, bundle.val_targets
    return bundle.test_inputs, bundle.test_targets


def _parameter_losses_per_sample(predictions: torch.Tensor, targets: torch.Tensor, epsilon: float = 1.0e-8) -> dict[str, torch.Tensor]:
    n_layers = (predictions.shape[1] + 1) // 2
    pred_log_rho = torch.log10(predictions[:, :n_layers].clamp_min(epsilon))
    targ_log_rho = torch.log10(targets[:, :n_layers].clamp_min(epsilon))
    pred_log_h = torch.log10(predictions[:, n_layers:].clamp_min(epsilon))
    targ_log_h = torch.log10(targets[:, n_layers:].clamp_min(epsilon))
    loss_rho = torch.mean((pred_log_rho - targ_log_rho) ** 2, dim=1)
    loss_h = torch.mean((pred_log_h - targ_log_h) ** 2, dim=1)
    return {"rho": loss_rho, "thickness": loss_h, "total": loss_rho + loss_h}


def _physics_losses_per_sample(
    predictions: torch.Tensor,
    observed_inputs: torch.Tensor,
    frequencies_hz: torch.Tensor,
    epsilon: float = 1.0e-8,
) -> dict[str, torch.Tensor]:
    n_freq = frequencies_hz.shape[0]
    observed_log_rho = observed_inputs[:, :n_freq]
    observed_phase_deg = observed_inputs[:, n_freq:] * 90.0
    pred_rho_a, pred_phase_deg = batched_layered_mt_response(predictions, frequencies_hz, epsilon=epsilon)
    loss_rho = torch.mean((torch.log10(pred_rho_a.clamp_min(epsilon)) - observed_log_rho) ** 2, dim=1)
    loss_phase = torch.mean(((pred_phase_deg - observed_phase_deg) / 90.0) ** 2, dim=1)
    return {
        "rho": loss_rho,
        "phase": loss_phase,
        "total": loss_rho + loss_phase,
        "pred_rho_a": pred_rho_a,
        "pred_phase_deg": pred_phase_deg,
    }


def _tensor_to_numpy_dict(values: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {key: value.detach().cpu().numpy() for key, value in values.items()}


def _evaluate_model(
    model: torch.nn.Module,
    inputs_np: np.ndarray,
    targets_np: np.ndarray,
    frequencies_hz_np: np.ndarray,
    weights: dict[str, float],
) -> dict[str, np.ndarray]:
    inputs = torch.tensor(inputs_np, dtype=torch.float32)
    targets = torch.tensor(targets_np, dtype=torch.float32)
    frequencies_hz = torch.tensor(frequencies_hz_np, dtype=torch.float32)
    with torch.no_grad():
        predictions = model(inputs)
    param_losses = _parameter_losses_per_sample(predictions, targets)
    physics_losses = _physics_losses_per_sample(predictions, inputs, frequencies_hz)
    results = {
        "predictions": predictions.detach().cpu().numpy(),
        "loss_param_rho": param_losses["rho"].detach().cpu().numpy(),
        "loss_param_thickness": param_losses["thickness"].detach().cpu().numpy(),
        "loss_param": param_losses["total"].detach().cpu().numpy(),
        "loss_physics_rho": physics_losses["rho"].detach().cpu().numpy(),
        "loss_physics_phase": physics_losses["phase"].detach().cpu().numpy(),
        "loss_physics": physics_losses["total"].detach().cpu().numpy(),
        "pred_rho_a": physics_losses["pred_rho_a"].detach().cpu().numpy(),
        "pred_phase_deg": physics_losses["pred_phase_deg"].detach().cpu().numpy(),
    }
    results["loss_total"] = float(weights["param"]) * results["loss_param"] + float(weights["physics"]) * results["loss_physics"]
    return results


def _comparison_weights(
    baseline_weights: dict[str, float],
    pinn_weights: dict[str, float],
) -> dict[str, float]:
    if baseline_weights == pinn_weights:
        return {"param": float(baseline_weights["param"]), "physics": float(baseline_weights["physics"])}
    return {"param": 1.0, "physics": 1.0}


def _select_auto_examples(
    baseline_scores: np.ndarray,
    pinn_scores: np.ndarray,
    num_examples: int,
) -> list[tuple[str, int]]:
    improvement = baseline_scores - pinn_scores
    median_index = int(np.argsort(pinn_scores)[len(pinn_scores) // 2])
    mean_distance = np.abs(pinn_scores - float(np.mean(pinn_scores)))
    proposals = [
        ("representative_sample", int(np.argmin(mean_distance))),
        ("median_pinn", median_index),
        ("pinn_biggest_win", int(np.argmax(improvement))),
        ("baseline_biggest_win", int(np.argmin(improvement))),
        ("best_pinn", int(np.argmin(pinn_scores))),
        ("worst_pinn", int(np.argmax(pinn_scores))),
        ("first_sample", 0),
    ]
    selected: list[tuple[str, int]] = []
    seen: set[int] = set()
    for reason, index in proposals:
        if index in seen:
            continue
        selected.append((reason, index))
        seen.add(index)
        if len(selected) >= num_examples:
            return selected
    for index in range(len(baseline_scores)):
        if index in seen:
            continue
        selected.append(("extra_sample", index))
        seen.add(index)
        if len(selected) >= num_examples:
            break
    return selected


def _plot_overview_scatter(
    baseline_scores: np.ndarray,
    pinn_scores: np.ndarray,
    output_path: Path,
    split: str,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    low = min(float(baseline_scores.min()), float(pinn_scores.min()))
    high = max(float(baseline_scores.max()), float(pinn_scores.max()))
    lower = max(low * 0.9, 1.0e-8)
    upper = high * 1.1
    ax.scatter(baseline_scores, pinn_scores, s=48, color="#444444", alpha=0.85)
    ax.plot([lower, upper], [lower, upper], color="#d62728", linestyle="--", linewidth=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lower, upper)
    ax.set_ylim(lower, upper)
    ax.set_xlabel("Baseline per-sample loss")
    ax.set_ylabel("PINN per-sample loss")
    ax.set_title(f"{split.capitalize()} split: per-sample total loss")
    ax.text(
        0.03,
        0.03,
        f"below diagonal: PINN better\nsamples: {len(baseline_scores)}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.9, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _format_reason(reason: str) -> str:
    return reason.replace("_", " ")


def _depth_edges_from_params(params: np.ndarray, plot_depth_m: float) -> tuple[np.ndarray, np.ndarray]:
    n_layers = (params.shape[0] + 1) // 2
    rho = params[:n_layers]
    thickness = params[n_layers:]
    depth_edges = np.concatenate([[0.0], np.cumsum(thickness, dtype=np.float64)])
    last_depth = max(float(plot_depth_m), float(depth_edges[-1]))
    depth_edges = np.concatenate([depth_edges, [last_depth]])
    rho_plot = np.concatenate([rho, [rho[-1]]])
    return depth_edges, rho_plot


def _interface_depths(params: np.ndarray) -> np.ndarray:
    n_layers = (params.shape[0] + 1) // 2
    thickness = params[n_layers:]
    return np.cumsum(thickness, dtype=np.float64)


def _shallow_plot_depth_m(
    true_params: np.ndarray,
    baseline_params: np.ndarray,
    pinn_params: np.ndarray,
    z_max_m: float,
    n_focus_interfaces: int = 4,
) -> float:
    candidate_depths = []
    for params in (true_params, baseline_params, pinn_params):
        interfaces = _interface_depths(params)
        if interfaces.size == 0:
            continue
        focus = interfaces[: min(n_focus_interfaces, interfaces.size)]
        candidate_depths.append(float(focus[-1]))
    if not candidate_depths:
        return min(float(z_max_m), 1000.0)
    focus_depth = max(candidate_depths)
    focus_depth = max(300.0, 1.25 * focus_depth)
    return min(float(z_max_m), focus_depth)


def _x_limits_for_depth(
    true_params: np.ndarray,
    baseline_params: np.ndarray,
    pinn_params: np.ndarray,
    plot_depth_m: float,
) -> tuple[float, float]:
    rho_values = []
    for params in (true_params, baseline_params, pinn_params):
        depth_edges, rho_plot = _depth_edges_from_params(params, plot_depth_m)
        mask = depth_edges[:-1] < float(plot_depth_m)
        rho_values.extend(rho_plot[:-1][mask].tolist())
    rho_values = np.asarray(rho_values, dtype=np.float64)
    low = max(1.0, float(rho_values.min()) * 0.8)
    high = float(rho_values.max()) * 1.25
    if high <= low:
        high = low * 10.0
    return low, high


def _plot_resistivity_depth(
    ax: plt.Axes,
    true_params: np.ndarray,
    baseline_params: np.ndarray,
    pinn_params: np.ndarray,
    plot_depth_m: float,
    title: str,
    x_limits: tuple[float, float] | None = None,
    show_true_interfaces: bool = False,
) -> None:
    true_edges, true_rho = _depth_edges_from_params(true_params, plot_depth_m)
    baseline_edges, baseline_rho = _depth_edges_from_params(baseline_params, plot_depth_m)
    pinn_edges, pinn_rho = _depth_edges_from_params(pinn_params, plot_depth_m)

    ax.step(true_rho, true_edges, where="post", color="#111111", linewidth=2.0, label="True")
    ax.step(baseline_rho, baseline_edges, where="post", color="#1f77b4", linewidth=1.8, linestyle="--", label="Baseline")
    ax.step(pinn_rho, pinn_edges, where="post", color="#d62728", linewidth=1.8, linestyle="--", label="PINN")
    ax.set_xscale("log")
    ax.set_ylim(float(plot_depth_m), 0.0)
    ax.set_xlabel("Resistivity (Ohm.m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title(title)
    if x_limits is not None:
        ax.set_xlim(*x_limits)
    if show_true_interfaces:
        for depth in _interface_depths(true_params):
            if depth >= float(plot_depth_m):
                break
            ax.axhline(float(depth), color="#666666", linewidth=0.8, linestyle=":", alpha=0.7)
    ax.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.8)


def _plot_resistivity_figure(
    output_path: Path,
    sample_index: int,
    reason: str,
    true_params: np.ndarray,
    baseline_params: np.ndarray,
    pinn_params: np.ndarray,
    plot_depth_m: float,
    x_limits: tuple[float, float],
    title_suffix: str,
    show_true_interfaces: bool,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.4, 8.2))
    _plot_resistivity_depth(
        ax=ax,
        true_params=true_params,
        baseline_params=baseline_params,
        pinn_params=pinn_params,
        plot_depth_m=plot_depth_m,
        title=f"Validation sample {sample_index}: {title_suffix}",
        x_limits=x_limits,
        show_true_interfaces=show_true_interfaces,
    )
    ax.legend(loc="lower right")
    ax.text(
        0.03,
        0.03,
        f"{_format_reason(reason)}\ndepth window: 0-{int(plot_depth_m)} m",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_thickness_comparison(
    output_path: Path,
    sample_index: int,
    reason: str,
    true_params: np.ndarray,
    baseline_params: np.ndarray,
    pinn_params: np.ndarray,
) -> None:
    n_layers = (true_params.shape[0] + 1) // 2
    layer_ids = np.arange(1, n_layers)
    true_thickness = true_params[n_layers:]
    baseline_thickness = baseline_params[n_layers:]
    pinn_thickness = pinn_params[n_layers:]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(layer_ids, true_thickness, "o-", color="#111111", linewidth=2.0, markersize=5, label="True")
    ax.plot(layer_ids, baseline_thickness, "o--", color="#1f77b4", linewidth=1.8, markersize=5, label="Baseline")
    ax.plot(layer_ids, pinn_thickness, "o--", color="#d62728", linewidth=1.8, markersize=5, label="PINN")
    ax.set_yscale("log")
    ax.set_xticks(layer_ids)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Thickness (m)")
    ax.set_title(f"Validation sample {sample_index}: layer-thickness recovery")
    ax.legend()
    ax.text(
        0.02,
        0.04,
        _format_reason(reason),
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_sample_comparison(
    output_path: Path,
    sample_index: int,
    reason: str,
    frequencies_hz: np.ndarray,
    observed_inputs: np.ndarray,
    true_params: np.ndarray,
    baseline_eval: dict[str, np.ndarray],
    pinn_eval: dict[str, np.ndarray],
    z_max_m: float,
) -> None:
    n_freq = frequencies_hz.shape[0]
    observed_rho_a = np.power(10.0, observed_inputs[:n_freq])
    observed_phase_deg = observed_inputs[n_freq:] * 90.0
    baseline_params = baseline_eval["predictions"][sample_index]
    pinn_params = pinn_eval["predictions"][sample_index]
    shallow_depth_m = _shallow_plot_depth_m(true_params, baseline_params, pinn_params, float(z_max_m))
    full_x_limits = _x_limits_for_depth(true_params, baseline_params, pinn_params, float(z_max_m))
    shallow_x_limits = _x_limits_for_depth(true_params, baseline_params, pinn_params, float(shallow_depth_m))

    baseline_total = float(baseline_eval["loss_total"][sample_index])
    pinn_total = float(pinn_eval["loss_total"][sample_index])
    winner = "PINN" if pinn_total < baseline_total else "Baseline"
    output_base = output_path.with_suffix("")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(12.8, 5.4))
    gs = fig.add_gridspec(1, 2, left=0.07, right=0.95, bottom=0.12, top=0.84, wspace=0.22)
    fig.suptitle(f"Validation sample {sample_index}: {_format_reason(reason)}", fontsize=15, y=0.95)

    ax = fig.add_subplot(gs[0, 0])
    ax.loglog(frequencies_hz, observed_rho_a, "o-", color="#111111", linewidth=1.8, markersize=4, label="Observed")
    ax.loglog(frequencies_hz, baseline_eval["pred_rho_a"][sample_index], "o--", color="#1f77b4", linewidth=1.8, markersize=4, label="Baseline")
    ax.loglog(frequencies_hz, pinn_eval["pred_rho_a"][sample_index], "o--", color="#d62728", linewidth=1.8, markersize=4, label="PINN")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Apparent Resistivity (Ohm.m)")
    ax.set_title("Response: apparent resistivity")
    ax.legend()

    ax = fig.add_subplot(gs[0, 1])
    ax.semilogx(frequencies_hz, observed_phase_deg, "o-", color="#111111", linewidth=1.8, markersize=4, label="Observed")
    ax.semilogx(frequencies_hz, baseline_eval["pred_phase_deg"][sample_index], "o--", color="#1f77b4", linewidth=1.8, markersize=4, label="Baseline")
    ax.semilogx(frequencies_hz, pinn_eval["pred_phase_deg"][sample_index], "o--", color="#d62728", linewidth=1.8, markersize=4, label="PINN")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase (deg)")
    ax.set_title("Response: phase")
    ax.legend()
    summary_text = "\n".join(
        [
            f"winner: {winner}",
            f"baseline total: {baseline_total:.3e}",
            f"pinn total: {pinn_total:.3e}",
            f"baseline param: {float(baseline_eval['loss_param'][sample_index]):.3e}",
            f"pinn param: {float(pinn_eval['loss_param'][sample_index]):.3e}",
            f"baseline physics: {float(baseline_eval['loss_physics'][sample_index]):.3e}",
            f"pinn physics: {float(pinn_eval['loss_physics'][sample_index]):.3e}",
        ]
    )
    fig.text(
        0.985,
        0.06,
        summary_text,
        ha="right",
        va="bottom",
        fontsize=10,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.92, "edgecolor": "#cccccc"},
    )

    fig.savefig(output_path, dpi=220)
    plt.close(fig)

    _plot_resistivity_figure(
        output_path=output_base.with_name(output_base.name + "_resistivity_shallow.png"),
        sample_index=sample_index,
        reason=reason,
        true_params=true_params,
        baseline_params=baseline_params,
        pinn_params=pinn_params,
        plot_depth_m=float(shallow_depth_m),
        x_limits=shallow_x_limits,
        title_suffix=f"shallow resistivity-depth recovery (0-{int(shallow_depth_m)} m)",
        show_true_interfaces=True,
    )
    _plot_resistivity_figure(
        output_path=output_base.with_name(output_base.name + "_resistivity_full.png"),
        sample_index=sample_index,
        reason=reason,
        true_params=true_params,
        baseline_params=baseline_params,
        pinn_params=pinn_params,
        plot_depth_m=float(z_max_m),
        x_limits=full_x_limits,
        title_suffix=f"full-depth resistivity-depth recovery (0-{int(z_max_m)} m)",
        show_true_interfaces=False,
    )
    _plot_thickness_comparison(
        output_path=output_base.with_name(output_base.name + "_thickness.png"),
        sample_index=sample_index,
        reason=reason,
        true_params=true_params,
        baseline_params=baseline_params,
        pinn_params=pinn_params,
    )


def _write_metrics_csv(
    output_path: Path,
    baseline_eval: dict[str, np.ndarray],
    pinn_eval: dict[str, np.ndarray],
) -> None:
    fieldnames = [
        "index",
        "baseline_total",
        "baseline_param",
        "baseline_param_rho",
        "baseline_param_thickness",
        "baseline_physics",
        "baseline_physics_rho",
        "baseline_physics_phase",
        "pinn_total",
        "pinn_param",
        "pinn_param_rho",
        "pinn_param_thickness",
        "pinn_physics",
        "pinn_physics_rho",
        "pinn_physics_phase",
        "pinn_minus_baseline",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(len(baseline_eval["loss_total"])):
            writer.writerow(
                {
                    "index": index,
                    "baseline_total": float(baseline_eval["loss_total"][index]),
                    "baseline_param": float(baseline_eval["loss_param"][index]),
                    "baseline_param_rho": float(baseline_eval["loss_param_rho"][index]),
                    "baseline_param_thickness": float(baseline_eval["loss_param_thickness"][index]),
                    "baseline_physics": float(baseline_eval["loss_physics"][index]),
                    "baseline_physics_rho": float(baseline_eval["loss_physics_rho"][index]),
                    "baseline_physics_phase": float(baseline_eval["loss_physics_phase"][index]),
                    "pinn_total": float(pinn_eval["loss_total"][index]),
                    "pinn_param": float(pinn_eval["loss_param"][index]),
                    "pinn_param_rho": float(pinn_eval["loss_param_rho"][index]),
                    "pinn_param_thickness": float(pinn_eval["loss_param_thickness"][index]),
                    "pinn_physics": float(pinn_eval["loss_physics"][index]),
                    "pinn_physics_rho": float(pinn_eval["loss_physics_rho"][index]),
                    "pinn_physics_phase": float(pinn_eval["loss_physics_phase"][index]),
                    "pinn_minus_baseline": float(pinn_eval["loss_total"][index] - baseline_eval["loss_total"][index]),
                }
            )


def main() -> None:
    args = parse_args()
    baseline_checkpoint_path = _resolve_path(args.baseline_checkpoint)
    pinn_checkpoint_path = _resolve_path(args.pinn_checkpoint)
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_checkpoint = _load_checkpoint(baseline_checkpoint_path)
    pinn_checkpoint = _load_checkpoint(pinn_checkpoint_path)
    baseline_config = baseline_checkpoint["config"]
    pinn_config = pinn_checkpoint["config"]
    _require_shared_data_split(baseline_config, pinn_config, args.split)

    bundle = load_inverse_bundle(
        ROOT / baseline_config["dataset_path"],
        val_fraction=float(baseline_config["data"]["val_fraction"]),
        max_train_samples=baseline_config["data"].get("max_train_samples"),
    )
    split_inputs, split_targets = _select_split(bundle, args.split)

    baseline_model = _build_model(baseline_checkpoint, input_dim=split_inputs.shape[1], num_layers=bundle.num_layers)
    pinn_model = _build_model(pinn_checkpoint, input_dim=split_inputs.shape[1], num_layers=bundle.num_layers)

    baseline_eval = _evaluate_model(
        baseline_model,
        split_inputs,
        split_targets,
        bundle.frequencies_hz,
        weights=baseline_config["weights"],
    )
    pinn_eval = _evaluate_model(
        pinn_model,
        split_inputs,
        split_targets,
        bundle.frequencies_hz,
        weights=pinn_config["weights"],
    )

    comparison_weights = _comparison_weights(baseline_config["weights"], pinn_config["weights"])
    overview_scatter_path = output_dir / f"{args.split}_loss_scatter.png"
    _plot_overview_scatter(baseline_eval["loss_total"], pinn_eval["loss_total"], overview_scatter_path, args.split)

    metrics_csv_path = output_dir / f"{args.split}_metrics.csv"
    _write_metrics_csv(metrics_csv_path, baseline_eval, pinn_eval)

    if args.indices:
        selected_examples = [("manual", int(index)) for index in args.indices]
    else:
        selected_examples = _select_auto_examples(
            baseline_eval["loss_total"],
            pinn_eval["loss_total"],
            num_examples=max(1, int(args.num_auto_examples)),
        )

    outputs: list[dict[str, Any]] = []
    for reason, sample_index in selected_examples:
        if sample_index < 0 or sample_index >= len(split_inputs):
            raise IndexError(f"Sample index out of range for split '{args.split}': {sample_index}")
        figure_path = output_dir / f"{args.split}_sample_{sample_index:03d}_{reason}.png"
        _plot_sample_comparison(
            output_path=figure_path,
            sample_index=sample_index,
            reason=reason,
            frequencies_hz=bundle.frequencies_hz.astype(np.float64),
            observed_inputs=split_inputs[sample_index].astype(np.float64),
            true_params=split_targets[sample_index].astype(np.float64),
            baseline_eval=baseline_eval,
            pinn_eval=pinn_eval,
            z_max_m=float(bundle.z_grid_m[-1]),
        )
        outputs.append(
            {
                "reason": reason,
                "index": int(sample_index),
                "path": str(figure_path.relative_to(ROOT)),
                "baseline_total": float(baseline_eval["loss_total"][sample_index]),
                "pinn_total": float(pinn_eval["loss_total"][sample_index]),
            }
        )

    summary = {
        "split": args.split,
        "num_samples": int(len(split_inputs)),
        "baseline_checkpoint": str(baseline_checkpoint_path.relative_to(ROOT)),
        "pinn_checkpoint": str(pinn_checkpoint_path.relative_to(ROOT)),
        "comparison_weights": comparison_weights,
        "baseline_mean_total": float(np.mean(baseline_eval["loss_total"])),
        "pinn_mean_total": float(np.mean(pinn_eval["loss_total"])),
        "baseline_mean_param": float(np.mean(baseline_eval["loss_param"])),
        "pinn_mean_param": float(np.mean(pinn_eval["loss_param"])),
        "baseline_mean_physics": float(np.mean(baseline_eval["loss_physics"])),
        "pinn_mean_physics": float(np.mean(pinn_eval["loss_physics"])),
        "artifacts": {
            "metrics_csv": str(metrics_csv_path.relative_to(ROOT)),
            "loss_scatter": str(overview_scatter_path.relative_to(ROOT)),
            "sample_figures": outputs,
        },
    }
    summary_path = output_dir / f"{args.split}_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"summary: {summary_path}")
    print(f"metrics_csv: {metrics_csv_path}")
    print(f"loss_scatter: {overview_scatter_path}")
    for item in outputs:
        print(f"sample_figure[{item['index']}]: {ROOT / item['path']}")


if __name__ == "__main__":
    main()
