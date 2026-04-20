# PINN-dis: 10-layer 1D MT inversion

This project follows the same overall structure as the current `codex` prototype, but targets a 10-layer 1D magnetotelluric inversion problem.

It contains two train/validation/test pipelines:

- `Baseline`:
  supervised inverse MLP with parameter loss + physics-consistency loss
- `Dataset PINN`:
  dataset-level inverse model with a parameter network and a conditioned field network, trained with the same train/val/test workflow

## Layout

- `configs/`: dataset and training configs
- `data/`: generated synthetic dataset
- `scripts/`: CLI entry points
- `src/mt_pinn_1d/`: implementation modules
- `outputs/`: training outputs

## Quick start

Generate data:

```bash
python scripts/generate_ten_layer_dataset.py --config configs/ten_layer_dataset.yaml
```

Run baseline smoke:

```bash
python scripts/train_dataset_inverse.py --config configs/train_dataset_inverse_smoke.yaml
```

Run PINN smoke:

```bash
python scripts/train_dataset_pinn.py --config configs/train_dataset_pinn_smoke.yaml
```

Run main baseline:

```bash
python scripts/train_dataset_inverse.py --config configs/train_dataset_inverse.yaml
```

Run main PINN:

```bash
python scripts/train_dataset_pinn.py --config configs/train_dataset_pinn.yaml
```

Archive the current main results so the next experiment can compare against them:

```bash
python scripts/archive_current_results.py
```

## Notes

- The forward responses are analytic layered-earth 1D MT responses.
- Both models use explicit `train/val/test` splitting.
- The current implementation is written to support generic layered models, with the default dataset set to 10 layers.
- Re-running a main training script automatically snapshots the previous result under `outputs/history/<run_name>/latest_previous/`.
- Main comparison figures are written to `outputs/visualizations/`.
