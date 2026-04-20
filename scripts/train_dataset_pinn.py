"""Train the dataset-level PINN 10-layer inverse model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve()
while not (ROOT / "src").exists():
    if ROOT.parent == ROOT:
        raise RuntimeError("Could not locate project root containing 'src'.")
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from mt_pinn_1d.dataset_pinn_trainer import run_dataset_pinn_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_dataset_pinn_training(Path(args.config))
    print("best_val_loss:", result["best_val_loss"])
    print("test_metrics:", result["test_metrics"])


if __name__ == "__main__":
    main()
