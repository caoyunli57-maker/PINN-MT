# PINN-dis quick overview

This is a clean 10-layer-only project for 1D MT inversion.

Workflows:

- Dataset generation with analytic layered-earth MT responses
- Baseline supervised inverse model with train/val/test
- Dataset-level PINN inverse model with train/val/test
- Result comparison and visualization

Primary entry points:

- `scripts/generate_ten_layer_dataset.py`
- `scripts/train_dataset_inverse.py`
- `scripts/train_dataset_pinn.py`
- `scripts/archive_current_results.py`
- `scripts/compare_models.py`
- `scripts/visualize_results.py`

Result locations:

- Main baseline run: `outputs/dataset_inverse_run/`
- Main PINN run: `outputs/dataset_pinn_run/`
- Previous archived runs: `outputs/history/`
- Comparison figures: `outputs/visualizations/`
