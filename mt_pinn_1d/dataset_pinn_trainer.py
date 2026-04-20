"""Dataset-level PINN training workflow for 10-layer MT inversion."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_yaml
from .dataset_pinn_model import DatasetPINNInverseModel
from .inverse_dataset import MTInverseDataset, load_inverse_bundle
from .inverse_losses import physics_data_loss, supervised_parameter_loss
from .result_archive import archive_existing_run
from .torch_utils import set_seed


def _make_output_bounds(config: dict, num_layers: int) -> list[tuple[float, float]]:
    rho_bounds = tuple(float(v) for v in config["model_bounds"]["rho_ohm_m"])
    h_bounds = tuple(float(v) for v in config["model_bounds"]["thickness_m"])
    return [rho_bounds] * num_layers + [h_bounds] * (num_layers - 1)


def _evaluate(model, loader, frequencies_hz, device, weights) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_param = 0.0
    total_phys = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            preds = model(inputs)
            loss_param = supervised_parameter_loss(preds, targets)
            loss_phys, _ = physics_data_loss(preds, inputs, frequencies_hz)
            loss = float(weights["param"]) * loss_param + float(weights["physics"]) * loss_phys
            batch_size = inputs.shape[0]
            total_loss += float(loss.detach().cpu()) * batch_size
            total_param += float(loss_param.detach().cpu()) * batch_size
            total_phys += float(loss_phys.detach().cpu()) * batch_size
            count += batch_size
    return {
        "loss": total_loss / max(count, 1),
        "loss_param": total_param / max(count, 1),
        "loss_physics": total_phys / max(count, 1),
    }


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

    train_loader = DataLoader(MTInverseDataset(bundle.train_inputs, bundle.train_targets), batch_size=int(config["training"]["batch_size"]), shuffle=True)
    val_loader = DataLoader(MTInverseDataset(bundle.val_inputs, bundle.val_targets), batch_size=int(config["training"]["batch_size"]), shuffle=False)
    test_loader = DataLoader(MTInverseDataset(bundle.test_inputs, bundle.test_targets), batch_size=int(config["training"]["batch_size"]), shuffle=False)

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
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(config["training"]["lr"]),
        weight_decay=float(config["training"].get("weight_decay", 0.0)),
    )
    scheduler = _build_scheduler(optimizer, config["training"])
    previous_result_path = archive_existing_run(root, config["output_dir"])
    output_dir = root / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = config["weights"]
    history = []
    best_val = None
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0
    early_stopping_patience = config["training"].get("early_stopping_patience")

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        running_param = 0.0
        running_phys = 0.0
        count = 0
        for batch in train_loader:
            inputs = batch["inputs"].to(device)
            targets = batch["targets"].to(device)
            preds = model(inputs)
            loss_param = supervised_parameter_loss(preds, targets)
            loss_phys, _ = physics_data_loss(preds, inputs, frequencies_hz)
            loss = float(weights["param"]) * loss_param + float(weights["physics"]) * loss_phys
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config["training"]["gradient_clip_norm"]))
            optimizer.step()

            batch_size = inputs.shape[0]
            running_loss += float(loss.detach().cpu()) * batch_size
            running_param += float(loss_param.detach().cpu()) * batch_size
            running_phys += float(loss_phys.detach().cpu()) * batch_size
            count += batch_size

        train_metrics = {
            "loss": running_loss / max(count, 1),
            "loss_param": running_param / max(count, 1),
            "loss_physics": running_phys / max(count, 1),
        }
        val_metrics = _evaluate(model, val_loader, frequencies_hz, device, weights)
        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
        if best_val is None or val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if scheduler is not None:
            scheduler.step(val_metrics["loss"])
        print_every = int(config["training"]["print_every"])
        if epoch == 1 or epoch % print_every == 0 or epoch == int(config["training"]["epochs"]):
            print(
                "epoch={epoch} train={train:.4e} val={val:.4e} param={param:.4e} phys={phys:.4e} lr={lr:.2e}".format(
                    epoch=epoch,
                    train=train_metrics["loss"],
                    val=val_metrics["loss"],
                    param=train_metrics["loss_param"],
                    phys=train_metrics["loss_physics"],
                    lr=optimizer.param_groups[0]["lr"],
                )
            )
        if early_stopping_patience is not None and epochs_without_improvement >= int(early_stopping_patience):
            print(f"early_stop: epoch={epoch} best_epoch={best_epoch} best_val={best_val:.4e}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = _evaluate(model, test_loader, frequencies_hz, device, weights)
    result = {
        "best_val_loss": best_val,
        "best_epoch": int(best_epoch),
        "final_epoch": int(history[-1]["epoch"]),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "test_metrics": test_metrics,
        "history_tail": history[-20:],
        "train_size": int(bundle.train_inputs.shape[0]),
        "val_size": int(bundle.val_inputs.shape[0]),
        "test_size": int(bundle.test_inputs.shape[0]),
        "num_layers": int(bundle.num_layers),
        "previous_result_path": str(previous_result_path.relative_to(root)) if previous_result_path is not None else None,
    }
    with (output_dir / "result.json").open("w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
    torch.save({"model": model.state_dict(), "config": config, "result": result}, output_dir / "checkpoint.pt")
    return result
