"""Generate standard comparison plot for the 10-layer project."""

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

from mt_pinn_1d.visualization import generate_main_visualization


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-result", default="outputs/dataset_inverse_run/result.json", type=str)
    parser.add_argument("--pinn-result", default="outputs/dataset_pinn_run/result.json", type=str)
    parser.add_argument("--previous-pinn-result", default=None, type=str)
    parser.add_argument("--output-dir", default="outputs/visualizations", type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = generate_main_visualization(
        root=ROOT,
        baseline_result_path=Path(args.baseline_result),
        pinn_result_path=Path(args.pinn_result),
        output_dir=ROOT / args.output_dir,
        previous_pinn_result_path=Path(args.previous_pinn_result) if args.previous_pinn_result is not None else None,
    )
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
