"""Generate a synthetic 10-layer MT dataset."""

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

from mt_pinn_1d.config import load_yaml
from mt_pinn_1d.dataset import build_dataset, save_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(ROOT / args.config)
    output_path = ROOT / config["output_path"]
    dataset = build_dataset(config)
    save_dataset(dataset, output_path)
    print(f"saved dataset to {output_path}")
    print(f"train samples: {dataset['train_models'].shape[0]}")
    print(f"test samples: {dataset['test_models'].shape[0]}")
    print(f"benchmark samples: {dataset['benchmark_models'].shape[0]}")


if __name__ == "__main__":
    main()
