"""Train/validation/test workflow for the baseline inverse model."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import load_yaml
from .inverse_dataset import MTInverseDataset, load_inverse_bundle
from .inverse_losses import physics_data_loss, supervised_parameter_loss
from .inverse_model import MTInverseMLP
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


def run_inverse_training(config_path: str | Path) -> dict:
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

    model = MTInverseMLP(
        input_dim=bundle.train_inputs.shape[1],
        hidden_dim=int(config["network"]["hidden_dim"]),
        num_hidden_layers=int(config["network"]["num_hidden_layers"]),
        output_bounds=_make_output_bounds(config, bundle.num_layers),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["training"]["lr"]))
    previous_result_path = archive_existing_run(root, config["output_dir"])
    output_dir = root / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    weights = config["weights"]
    history = []
    best_val = None
    best_state = None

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
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        print_every = int(config["training"]["print_every"])
        if epoch == 1 or epoch % print_every == 0 or epoch == int(config["training"]["epochs"]):
            print(
                "epoch={epoch} train={train:.4e} val={val:.4e} param={param:.4e} phys={phys:.4e}".format(
                    epoch=epoch,
                    train=train_metrics["loss"],
                    val=val_metrics["loss"],
                    param=train_metrics["loss_param"],
                    phys=train_metrics["loss_physics"],
                )
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = _evaluate(model, test_loader, frequencies_hz, device, weights)
    result = {
        "best_val_loss": best_val,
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
