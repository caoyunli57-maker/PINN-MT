"""Archive current run outputs so future comparisons can use them as the previous result."""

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

from mt_pinn_1d.result_archive import archive_existing_run


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        action="append",
        default=None,
        help="Run output directory to snapshot. Defaults to the main baseline and PINN runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dirs = args.output_dir or ["outputs/dataset_inverse_run", "outputs/dataset_pinn_run"]
    for output_dir in output_dirs:
        archived = archive_existing_run(ROOT, output_dir)
        if archived is None:
            print(f"{output_dir}: no current result.json found")
        else:
            print(f"{output_dir}: archived to {archived}")


if __name__ == "__main__":
    main()
