"""Train/validation/test workflow for true dataset-level MT PINN inversion."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_yaml
from .dataset_pinn_model import DatasetPINNInverseModel
from .inverse_dataset import MTInverseDataset, load_inverse_bundle
from .inverse_losses import physics_data_loss, supervised_parameter_loss
from .pinn_losses import (
    lower_boundary_loss,
    pde_residual_loss,
    surface_consistency_loss,
    surface_data_loss,
    upper_boundary_loss,
)
from .pinn_utils import log_frequency_norm, sample_collocation
from .result_archive import archive_existing_run
from .torch_utils import set_seed


def _make_output_bounds(config: dict, num_layers: int) -> list[tuple[float, float]]:
    rho_bounds = tuple(float(v) for v in config["model_bounds"]["rho_ohm_m"])
    h_bounds = tuple(float(v) for v in config["model_bounds"]["thickness_m"])
    return [rho_bounds] * num_layers + [h_bounds] * (num_layers - 1)


def _selection_weights(config: dict) -> dict[str, float]:
    weights = dict(config["weights"])
    weights.update(config.get("selection_weights", {}))
    return weights


def _training_stages(config: dict) -> list[dict]:
    staged = config.get("staged_training")
    if not staged or not staged.get("enabled", False):
        return [
            {
                "name": "joint",
                "epochs": int(config["training"]["epochs"]),
                "train_parameter_net": True,
                "train_field_net": True,
                "weights": dict(config["weights"]),
            }
        ]

    stages = []
    for entry in staged["stages"]:
        weights = dict(config["weights"])
        weights.update(entry.get("weights", {}))
        stages.append(
            {
                "name": str(entry["name"]),
                "epochs": int(entry["epochs"]),
                "train_parameter_net": bool(entry.get("train_parameter_net", True)),
                "train_field_net": bool(entry.get("train_field_net", True)),
                "weights": weights,
            }
        )
    return stages


def _build_scheduler(optimizer: torch.optim.Optimizer, training_config: dict) -> torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    scheduler_config = training_config.get("scheduler")
    if scheduler_config is None:
        return None
    name = str(scheduler_config.get("name", "")).lower()
    if name == "reduce_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 20)),
            min_lr=float(scheduler_config.get("min_lr", 1.0e-6)),
        )
    raise ValueError(f"Unsupported scheduler: {scheduler_config.get('name')}")


def _set_requires_grad(module: torch.nn.Module, enabled: bool) -> None:
    for param in module.parameters():
        param.requires_grad_(enabled)


def _build_optimizer(model: torch.nn.Module, training_config: dict) -> torch.optim.Optimizer:
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters selected for the current stage.")
    return torch.optim.Adam(
        params,
        lr=float(training_config["lr"]),
        weight_decay=float(training_config.get("weight_decay", 0.0)),
    )


def _combine_metrics(metrics: dict[str, float], weights: dict[str, float]) -> float:
    return (
        float(weights.get("param", 0.0)) * float(metrics["loss_param"])
        + float(weights.get("physics", 0.0)) * float(metrics["loss_physics"])
        + float(weights.get("field_data", 0.0)) * float(metrics["loss_field_data"])
        + float(weights.get("field_consistency", 0.0)) * float(metrics["loss_field_consistency"])
        + float(weights.get("pde", 0.0)) * float(metrics["loss_pde"])
        + float(weights.get("upper_bc", 0.0)) * float(metrics["loss_upper"])
        + float(weights.get("lower_bc", 0.0)) * float(metrics["loss_lower"])
    )


def _evaluate(
    model,
    loader,
    frequencies_hz,
    z_max_m,
    transition_half_width_m,
    device,
    weights,
    n_collocation_per_frequency,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_param = 0.0
    total_phys = 0.0
    total_field = 0.0
    total_field_consistency = 0.0
    total_pde = 0.0
    total_upper = 0.0
    total_lower = 0.0
    total_joint = 0.0
    count = 0
    logf_norm = log_frequency_norm(frequencies_hz)

    for batch in loader:
        inputs = batch["inputs"].to(device)
        targets = batch["targets"].to(device)
        with torch.enable_grad():
            preds = model(inputs)
            loss_param = supervised_parameter_loss(preds, targets)
            loss_phys, _ = physics_data_loss(preds, inputs, frequencies_hz)
            loss_field, _ = surface_data_loss(model.field_net, preds, inputs, frequencies_hz, z_max_m)
            loss_field_consistency, _ = surface_consistency_loss(model.field_net, preds, frequencies_hz, z_max_m)
            z_m, z_norm, freq_grid, logf_grid = sample_collocation(
                batch_size=inputs.shape[0],
                frequencies_hz=frequencies_hz,
                z_max_m=z_max_m,
                n_per_frequency=n_collocation_per_frequency,
                device=device,
            )
            loss_pde = pde_residual_loss(
                model.field_net,
                preds,
                z_m,
                z_norm,
                logf_grid,
                freq_grid,
                z_max_m,
                transition_half_width_m,
            )
            loss_upper = upper_boundary_loss(model.field_net, preds, logf_norm)
            loss_lower = lower_boundary_loss(model.field_net, preds, logf_norm, frequencies_hz, z_max_m)
            loss = (
                float(weights.get("param", 0.0)) * loss_param
                + float(weights.get("physics", 0.0)) * loss_phys
                + float(weights.get("field_data", 0.0)) * loss_field
                + float(weights.get("field_consistency", 0.0)) * loss_field_consistency
                + float(weights.get("pde", 0.0)) * loss_pde
                + float(weights.get("upper_bc", 0.0)) * loss_upper
                + float(weights.get("lower_bc", 0.0)) * loss_lower
            )

        batch_size = inputs.shape[0]
        total_loss += float(loss.detach().cpu()) * batch_size
        total_param += float(loss_param.detach().cpu()) * batch_size
        total_phys += float(loss_phys.detach().cpu()) * batch_size
        total_field += float(loss_field.detach().cpu()) * batch_size
        total_field_consistency += float(loss_field_consistency.detach().cpu()) * batch_size
        total_pde += float(loss_pde.detach().cpu()) * batch_size
        total_upper += float(loss_upper.detach().cpu()) * batch_size
        total_lower += float(loss_lower.detach().cpu()) * batch_size
        total_joint += float((loss_phys + loss_field).detach().cpu()) * batch_size
        count += batch_size

    scale = max(count, 1)
    return {
        "loss": total_loss / scale,
        "loss_param": total_param / scale,
        "loss_physics": total_phys / scale,
        "loss_field_data": total_field / scale,
        "loss_field_consistency": total_field_consistency / scale,
        "loss_pde": total_pde / scale,
        "loss_upper": total_upper / scale,
        "loss_lower": total_lower / scale,
        "loss_curve_total": total_joint / scale,
    }


def run_dataset_pinn_training(config_path: str | Path) -> dict:
    root = Path(__file__).resolve().parents[2]
    config = load_yaml(root / config_path)
    set_seed(int(config["seed"]))

    bundle = load_inverse_bundle(
        root / config["dataset_path"],
        val_fraction=float(config["data"]["val_fraction"]),
        max_train_samples=config["data"].get("max_train_samples"),
    )
    device = torch.device(config["device"])
    frequencies_hz = torch.tensor(bundle.frequencies_hz, dtype=torch.float32, device=device)
    z_max_m = float(bundle.z_grid_m[-1])
    transition_half_width_m = float(config["parameterization"]["transition_half_width_m"])

    train_loader = DataLoader(
        MTInverseDataset(bundle.train_inputs, bundle.train_targets),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=True,
    )
    val_loader = DataLoader(
        MTInverseDataset(bundle.val_inputs, bundle.val_targets),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
    )
    test_loader = DataLoader(
        MTInverseDataset(bundle.test_inputs, bundle.test_targets),
        batch_size=int(config["training"]["batch_size"]),
        shuffle=False,
    )

    model = DatasetPINNInverseModel(
        input_dim=bundle.train_inputs.shape[1],
        parameter_hidden_dim=int(config["network"]["parameter_hidden_dim"]),
        parameter_num_hidden_layers=int(config["network"]["parameter_num_hidden_layers"]),
        field_hidden_dim=int(config["network"]["field_hidden_dim"]),
        field_num_hidden_layers=int(config["network"]["field_num_hidden_layers"]),
        field_alpha=float(config["network"]["hard_constraint_alpha"]),
        frequency_embedding_scale=float(config["network"]["frequency_embedding_scale"]),
        parameter_bounds=_make_output_bounds(config, bundle.num_layers),
    ).to(device)

    previous_result_path = archive_existing_run(root, config["output_dir"])
    output_dir = root / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = None
    best_state = None
    best_epoch = 0
    n_collocation_per_frequency = int(config["training"]["n_collocation_per_frequency"])
    selection_weights = _selection_weights(config)
    stages = _training_stages(config)
    total_epochs = sum(int(stage["epochs"]) for stage in stages)
    global_epoch = 0
    final_stage_weights = dict(config["weights"])
    optimizer = None
    scheduler = None
    epochs_without_improvement = 0
    early_stopping_patience = config["training"].get("early_stopping_patience")
    stop_training = False

    for stage in stages:
        _set_requires_grad(model.parameter_net, stage["train_parameter_net"])
        _set_requires_grad(model.field_net, stage["train_field_net"])
        optimizer = _build_optimizer(model, config["training"])
        scheduler = _build_scheduler(optimizer, config["training"])
        weights = stage["weights"]
        final_stage_weights = weights

        for stage_epoch in range(1, int(stage["epochs"]) + 1):
            global_epoch += 1
            model.train()
            running_loss = 0.0
            running_param = 0.0
            running_phys = 0.0
            running_field = 0.0
            running_field_consistency = 0.0
            running_pde = 0.0
            running_upper = 0.0
            running_lower = 0.0
            count = 0
            logf_norm = log_frequency_norm(frequencies_hz)

            for batch in train_loader:
                inputs = batch["inputs"].to(device)
                targets = batch["targets"].to(device)
                preds = model(inputs)
                loss_param = supervised_parameter_loss(preds, targets)
                loss_phys, _ = physics_data_loss(preds, inputs, frequencies_hz)
                loss_field, _ = surface_data_loss(model.field_net, preds, inputs, frequencies_hz, z_max_m)
                loss_field_consistency, _ = surface_consistency_loss(model.field_net, preds, frequencies_hz, z_max_m)
                z_m, z_norm, freq_grid, logf_grid = sample_collocation(
                    batch_size=inputs.shape[0],
                    frequencies_hz=frequencies_hz,
                    z_max_m=z_max_m,
                    n_per_frequency=n_collocation_per_frequency,
                    device=device,
                )
                loss_pde = pde_residual_loss(
                    model.field_net,
                    preds,
                    z_m,
                    z_norm,
                    logf_grid,
                    freq_grid,
                    z_max_m,
                    transition_half_width_m,
                )
                loss_upper = upper_boundary_loss(model.field_net, preds, logf_norm)
                loss_lower = lower_boundary_loss(model.field_net, preds, logf_norm, frequencies_hz, z_max_m)
                loss = (
                    float(weights.get("param", 0.0)) * loss_param
                    + float(weights.get("physics", 0.0)) * loss_phys
                    + float(weights.get("field_data", 0.0)) * loss_field
                    + float(weights.get("field_consistency", 0.0)) * loss_field_consistency
                    + float(weights.get("pde", 0.0)) * loss_pde
                    + float(weights.get("upper_bc", 0.0)) * loss_upper
                    + float(weights.get("lower_bc", 0.0)) * loss_lower
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [param for param in model.parameters() if param.requires_grad],
                    max_norm=float(config["training"]["gradient_clip_norm"]),
                )
                optimizer.step()

                batch_size = inputs.shape[0]
                running_loss += float(loss.detach().cpu()) * batch_size
                running_param += float(loss_param.detach().cpu()) * batch_size
                running_phys += float(loss_phys.detach().cpu()) * batch_size
                running_field += float(loss_field.detach().cpu()) * batch_size
                running_field_consistency += float(loss_field_consistency.detach().cpu()) * batch_size
                running_pde += float(loss_pde.detach().cpu()) * batch_size
                running_upper += float(loss_upper.detach().cpu()) * batch_size
                running_lower += float(loss_lower.detach().cpu()) * batch_size
                count += batch_size

            train_metrics = {
                "loss": running_loss / max(count, 1),
                "loss_param": running_param / max(count, 1),
                "loss_physics": running_phys / max(count, 1),
                "loss_field_data": running_field / max(count, 1),
                "loss_field_consistency": running_field_consistency / max(count, 1),
                "loss_pde": running_pde / max(count, 1),
                "loss_upper": running_upper / max(count, 1),
                "loss_lower": running_lower / max(count, 1),
            }
            val_metrics = _evaluate(
                model,
                val_loader,
                frequencies_hz,
                z_max_m,
                transition_half_width_m,
                device,
                weights,
                n_collocation_per_frequency,
            )
            selection_loss = _combine_metrics(val_metrics, selection_weights)
            history.append(
                {
                    "epoch": global_epoch,
                    "stage": stage["name"],
                    "stage_epoch": stage_epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "selection_loss": selection_loss,
                }
            )

            if best_val is None or selection_loss < best_val:
                best_val = selection_loss
                best_epoch = global_epoch
                best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if scheduler is not None:
                scheduler.step(selection_loss)
            print_every = int(config["training"]["print_every"])
            if global_epoch == 1 or global_epoch % print_every == 0 or global_epoch == total_epochs:
                print(
                    "stage={stage} epoch={epoch}/{total} train={train:.4e} val={val:.4e} param={param:.4e} phys={phys:.4e} field={field:.4e} fcons={fcons:.4e} pde={pde:.4e}".format(
                        stage=stage["name"],
                        epoch=global_epoch,
                        total=total_epochs,
                        train=train_metrics["loss"],
                        val=val_metrics["loss"],
                        param=train_metrics["loss_param"],
                        phys=train_metrics["loss_physics"],
                        field=train_metrics["loss_field_data"],
                        fcons=train_metrics["loss_field_consistency"],
                        pde=train_metrics["loss_pde"],
                    )
                )
            if early_stopping_patience is not None and epochs_without_improvement >= int(early_stopping_patience):
                print(f"early_stop: epoch={global_epoch} best_epoch={best_epoch} best_val={best_val:.4e}")
                stop_training = True
                break
        if stop_training:
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = _evaluate(
        model,
        test_loader,
        frequencies_hz,
        z_max_m,
        transition_half_width_m,
        device,
        final_stage_weights,
        n_collocation_per_frequency,
    )
    result = {
        "best_val_loss": best_val,
        "best_epoch": int(best_epoch),
        "final_epoch": int(global_epoch),
        "final_lr": float(optimizer.param_groups[0]["lr"]) if optimizer is not None else float(config["training"]["lr"]),
        "test_metrics": test_metrics,
        "history_tail": history[-20:],
        "selection_weights": selection_weights,
        "stages": [
            {
                "name": stage["name"],
                "epochs": stage["epochs"],
                "train_parameter_net": stage["train_parameter_net"],
                "train_field_net": stage["train_field_net"],
                "weights": stage["weights"],
            }
            for stage in stages
        ],
        "train_size": int(bundle.train_inputs.shape[0]),
        "val_size": int(bundle.val_inputs.shape[0]),
        "test_size": int(bundle.test_inputs.shape[0]),
        "num_layers": int(bundle.num_layers),
        "n_frequencies": int(bundle.frequencies_hz.shape[0]),
        "z_max_m": z_max_m,
        "previous_result_path": str(previous_result_path.relative_to(root)) if previous_result_path is not None else None,
    }

    with (output_dir / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)

    torch.save(
        {
            "model": model.state_dict(),
            "config": config,
            "result": result,
        },
        output_dir / "checkpoint.pt",
    )
    return result
