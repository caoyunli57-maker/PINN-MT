"""Generate paper-ready three-way comparison figures for pure/weak/PINN MT inversion."""

from __future__ import annotations

import argparse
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
    parser.add_argument("--pure-checkpoint", required=True, type=str)
    parser.add_argument("--weak-checkpoint", required=True, type=str)
    parser.add_argument("--pinn-checkpoint", required=True, type=str)
    parser.add_argument("--output-dir", required=True, type=str)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--sample-index", default=0, type=int)
    parser.add_argument("--auto-best-sample", action="store_true")
    parser.add_argument("--scenario-name", default="scenario", type=str)
    return parser.parse_args()


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_checkpoint(path: Path) -> dict[str, Any]:
    return torch.load(path, map_location="cpu")


def _load_result_from_checkpoint(path: Path) -> dict[str, Any]:
    checkpoint = _load_checkpoint(path)
    result = checkpoint.get("result")
    if result is not None:
        return result
    result_path = path.parent / "result.json"
    return json.loads(result_path.read_text(encoding="utf-8"))


def _make_output_bounds(config: dict[str, Any], num_layers: int) -> list[tuple[float, float]]:
    rho_bounds = tuple(float(v) for v in config["model_bounds"]["rho_ohm_m"])
    h_bounds = tuple(float(v) for v in config["model_bounds"]["thickness_m"])
    return [rho_bounds] * num_layers + [h_bounds] * (num_layers - 1)


def _normalize_signature(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_path": str(config["dataset_path"]),
        "val_fraction": float(config["data"]["val_fraction"]),
        "max_train_samples": config["data"].get("max_train_samples"),
    }


def _require_shared_setup(configs: list[dict[str, Any]]) -> None:
    signatures = [_normalize_signature(config) for config in configs]
    if any(signature != signatures[0] for signature in signatures[1:]):
        raise ValueError(f"Three checkpoints do not share the same dataset split setup: {signatures}")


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
        "loss_param": param_losses["total"].detach().cpu().numpy(),
        "loss_physics": physics_losses["total"].detach().cpu().numpy(),
        "pred_rho_a": physics_losses["pred_rho_a"].detach().cpu().numpy(),
        "pred_phase_deg": physics_losses["pred_phase_deg"].detach().cpu().numpy(),
    }
    results["loss_total"] = float(weights["param"]) * results["loss_param"] + float(weights["physics"]) * results["loss_physics"]
    return results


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
    return np.cumsum(params[n_layers:], dtype=np.float64)


def _shallow_plot_depth_m(all_params: list[np.ndarray], z_max_m: float, n_focus_interfaces: int = 4) -> float:
    candidate_depths: list[float] = []
    for params in all_params:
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


def _x_limits_for_depth(params_list: list[np.ndarray], plot_depth_m: float) -> tuple[float, float]:
    rho_values: list[float] = []
    for params in params_list:
        depth_edges, rho_plot = _depth_edges_from_params(params, plot_depth_m)
        mask = depth_edges[:-1] < float(plot_depth_m)
        rho_values.extend(rho_plot[:-1][mask].tolist())
    rho_values_np = np.asarray(rho_values, dtype=np.float64)
    low = max(1.0, float(rho_values_np.min()) * 0.8)
    high = float(rho_values_np.max()) * 1.25
    if high <= low:
        high = low * 10.0
    return low, high


def _plot_metric_bars(output_path: Path, scenario_name: str, results: dict[str, dict[str, Any]]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8))
    labels = ["Pure Data", "Weak Physics", "True PINN"]
    colors = ["#4c78a8", "#f58518", "#e45756"]
    keys = ["loss", "loss_param", "loss_physics"]
    titles = ["Test total loss", "Test parameter loss", "Test response loss"]
    values = [
        [results["pure"]["test_metrics"]["loss"], results["weak"]["test_metrics"]["loss"], results["pinn"]["test_metrics"]["loss"]],
        [results["pure"]["test_metrics"]["loss_param"], results["weak"]["test_metrics"]["loss_param"], results["pinn"]["test_metrics"]["loss_param"]],
        [results["pure"]["test_metrics"]["loss_physics"], results["weak"]["test_metrics"]["loss_physics"], results["pinn"]["test_metrics"]["loss_physics"]],
    ]
    for ax, title, vals in zip(axes, titles, values):
        x = np.arange(len(labels), dtype=float)
        ax.bar(x, vals, color=colors, width=0.62)
        ax.set_xticks(x, labels, rotation=10)
        ymax = max(vals) * 1.22
        ax.set_ylim(0.0, ymax)
        ax.set_title(title)
        ax.set_ylabel("Loss")
        for idx, value in enumerate(vals):
            ax.text(idx, value + ymax * 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"{scenario_name}: three-way comparison", fontsize=15, y=0.98)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_response(output_path: Path, scenario_name: str, sample_index: int, frequencies_hz: np.ndarray, observed_inputs: np.ndarray, evals: dict[str, dict[str, np.ndarray]]) -> None:
    n_freq = frequencies_hz.shape[0]
    observed_rho_a = np.power(10.0, observed_inputs[:n_freq])
    observed_phase_deg = observed_inputs[n_freq:] * 90.0
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2))
    fig.suptitle(f"{scenario_name}: sample {sample_index} response comparison", fontsize=15, y=0.97)

    ax = axes[0]
    ax.loglog(frequencies_hz, observed_rho_a, "o-", color="#111111", linewidth=1.8, markersize=4, label="Observed")
    ax.loglog(frequencies_hz, evals["pure"]["pred_rho_a"][sample_index], "o--", color="#4c78a8", linewidth=1.8, markersize=4, label="Pure data")
    ax.loglog(frequencies_hz, evals["weak"]["pred_rho_a"][sample_index], "o--", color="#f58518", linewidth=1.8, markersize=4, label="Weak physics")
    ax.loglog(frequencies_hz, evals["pinn"]["pred_rho_a"][sample_index], "o--", color="#e45756", linewidth=1.8, markersize=4, label="True PINN")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Apparent Resistivity (Ohm.m)")
    ax.set_title("Apparent resistivity")
    ax.legend()

    ax = axes[1]
    ax.semilogx(frequencies_hz, observed_phase_deg, "o-", color="#111111", linewidth=1.8, markersize=4, label="Observed")
    ax.semilogx(frequencies_hz, evals["pure"]["pred_phase_deg"][sample_index], "o--", color="#4c78a8", linewidth=1.8, markersize=4, label="Pure data")
    ax.semilogx(frequencies_hz, evals["weak"]["pred_phase_deg"][sample_index], "o--", color="#f58518", linewidth=1.8, markersize=4, label="Weak physics")
    ax.semilogx(frequencies_hz, evals["pinn"]["pred_phase_deg"][sample_index], "o--", color="#e45756", linewidth=1.8, markersize=4, label="True PINN")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Phase (deg)")
    ax.set_title("Phase")
    ax.legend()

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_resistivity(output_path: Path, scenario_name: str, sample_index: int, title: str, true_params: np.ndarray, params_dict: dict[str, np.ndarray], plot_depth_m: float, x_limits: tuple[float, float], show_true_interfaces: bool) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(7.8, 8.0))
    true_edges, true_rho = _depth_edges_from_params(true_params, plot_depth_m)
    pure_edges, pure_rho = _depth_edges_from_params(params_dict["pure"], plot_depth_m)
    weak_edges, weak_rho = _depth_edges_from_params(params_dict["weak"], plot_depth_m)
    pinn_edges, pinn_rho = _depth_edges_from_params(params_dict["pinn"], plot_depth_m)

    ax.step(true_rho, true_edges, where="post", color="#111111", linewidth=2.0, label="True")
    ax.step(pure_rho, pure_edges, where="post", color="#4c78a8", linewidth=1.8, linestyle="--", label="Pure data")
    ax.step(weak_rho, weak_edges, where="post", color="#f58518", linewidth=1.8, linestyle="--", label="Weak physics")
    ax.step(pinn_rho, pinn_edges, where="post", color="#e45756", linewidth=1.8, linestyle="--", label="True PINN")
    ax.set_xscale("log")
    ax.set_xlim(*x_limits)
    ax.set_ylim(float(plot_depth_m), 0.0)
    ax.set_xlabel("Resistivity (Ohm.m)")
    ax.set_ylabel("Depth (m)")
    ax.set_title(f"{scenario_name}: sample {sample_index} {title}")
    if show_true_interfaces:
        for depth in _interface_depths(true_params):
            if depth >= float(plot_depth_m):
                break
            ax.axhline(float(depth), color="#666666", linewidth=0.8, linestyle=":", alpha=0.7)
    ax.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def _plot_thickness(output_path: Path, scenario_name: str, sample_index: int, true_params: np.ndarray, params_dict: dict[str, np.ndarray]) -> None:
    n_layers = (true_params.shape[0] + 1) // 2
    layer_ids = np.arange(1, n_layers)
    true_h = true_params[n_layers:]
    pure_h = params_dict["pure"][n_layers:]
    weak_h = params_dict["weak"][n_layers:]
    pinn_h = params_dict["pinn"][n_layers:]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(layer_ids, true_h, "o-", color="#111111", linewidth=2.0, markersize=5, label="True")
    ax.plot(layer_ids, pure_h, "o--", color="#4c78a8", linewidth=1.8, markersize=5, label="Pure data")
    ax.plot(layer_ids, weak_h, "o--", color="#f58518", linewidth=1.8, markersize=5, label="Weak physics")
    ax.plot(layer_ids, pinn_h, "o--", color="#e45756", linewidth=1.8, markersize=5, label="True PINN")
    ax.set_yscale("log")
    ax.set_xticks(layer_ids)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Thickness (m)")
    ax.set_title(f"{scenario_name}: sample {sample_index} layer-thickness recovery")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = _resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pure_checkpoint = _load_checkpoint(_resolve(args.pure_checkpoint))
    weak_checkpoint = _load_checkpoint(_resolve(args.weak_checkpoint))
    pinn_checkpoint = _load_checkpoint(_resolve(args.pinn_checkpoint))
    configs = [pure_checkpoint["config"], weak_checkpoint["config"], pinn_checkpoint["config"]]
    _require_shared_setup(configs)

    bundle = load_inverse_bundle(
        ROOT / pure_checkpoint["config"]["dataset_path"],
        val_fraction=float(pure_checkpoint["config"]["data"]["val_fraction"]),
        max_train_samples=pure_checkpoint["config"]["data"].get("max_train_samples"),
    )
    split_inputs, split_targets = _select_split(bundle, args.split)
    if args.sample_index < 0 or args.sample_index >= len(split_inputs):
        raise IndexError(f"Sample index out of range for split '{args.split}': {args.sample_index}")

    input_dim = split_inputs.shape[1]
    num_layers = bundle.num_layers
    models = {
        "pure": _build_model(pure_checkpoint, input_dim, num_layers),
        "weak": _build_model(weak_checkpoint, input_dim, num_layers),
        "pinn": _build_model(pinn_checkpoint, input_dim, num_layers),
    }
    evals = {
        "pure": _evaluate_model(models["pure"], split_inputs, split_targets, bundle.frequencies_hz, pure_checkpoint["config"]["weights"]),
        "weak": _evaluate_model(models["weak"], split_inputs, split_targets, bundle.frequencies_hz, weak_checkpoint["config"]["weights"]),
        "pinn": _evaluate_model(models["pinn"], split_inputs, split_targets, bundle.frequencies_hz, pinn_checkpoint["config"]["weights"]),
    }
    sample_index = int(args.sample_index)
    if args.auto_best_sample:
        baseline_two = np.minimum(evals["pure"]["loss_total"], evals["weak"]["loss_total"])
        improvement = baseline_two - evals["pinn"]["loss_total"]
        sample_index = int(np.argmax(improvement))

    result_summaries = {
        "pure": _load_result_from_checkpoint(_resolve(args.pure_checkpoint)),
        "weak": _load_result_from_checkpoint(_resolve(args.weak_checkpoint)),
        "pinn": _load_result_from_checkpoint(_resolve(args.pinn_checkpoint)),
    }
    _plot_metric_bars(output_dir / "threeway_metrics.png", args.scenario_name, result_summaries)

    frequencies_hz = bundle.frequencies_hz.astype(np.float64)
    observed_inputs = split_inputs[sample_index].astype(np.float64)
    true_params = split_targets[sample_index].astype(np.float64)
    _plot_response(
        output_dir / f"{args.split}_sample_{sample_index:03d}_response.png",
        args.scenario_name,
        sample_index,
        frequencies_hz,
        observed_inputs,
        evals,
    )

    params_dict = {
        name: evals[name]["predictions"][sample_index].astype(np.float64)
        for name in ("pure", "weak", "pinn")
    }
    params_list = [true_params, params_dict["pure"], params_dict["weak"], params_dict["pinn"]]
    shallow_depth_m = _shallow_plot_depth_m(params_list, float(bundle.z_grid_m[-1]))
    shallow_xlim = _x_limits_for_depth(params_list, shallow_depth_m)
    full_xlim = _x_limits_for_depth(params_list, float(bundle.z_grid_m[-1]))

    _plot_resistivity(
        output_dir / f"{args.split}_sample_{sample_index:03d}_resistivity_shallow.png",
        args.scenario_name,
        sample_index,
        f"shallow resistivity-depth recovery (0-{int(shallow_depth_m)} m)",
        true_params,
        params_dict,
        float(shallow_depth_m),
        shallow_xlim,
        True,
    )
    _plot_resistivity(
        output_dir / f"{args.split}_sample_{sample_index:03d}_resistivity_full.png",
        args.scenario_name,
        sample_index,
        f"full-depth resistivity-depth recovery (0-{int(bundle.z_grid_m[-1])} m)",
        true_params,
        params_dict,
        float(bundle.z_grid_m[-1]),
        full_xlim,
        False,
    )
    _plot_thickness(
        output_dir / f"{args.split}_sample_{sample_index:03d}_thickness.png",
        args.scenario_name,
        sample_index,
        true_params,
        params_dict,
    )

    summary = {
        "scenario_name": args.scenario_name,
        "split": args.split,
        "sample_index": sample_index,
        "artifacts": [
            "threeway_metrics.png",
            f"{args.split}_sample_{sample_index:03d}_response.png",
            f"{args.split}_sample_{sample_index:03d}_resistivity_shallow.png",
            f"{args.split}_sample_{sample_index:03d}_resistivity_full.png",
            f"{args.split}_sample_{sample_index:03d}_thickness.png",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for artifact in summary["artifacts"]:
        print(output_dir / artifact)


if __name__ == "__main__":
    main()
