"""Compare 10-layer baseline and PINN result metrics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve()
while not (ROOT / "src").exists():
    if ROOT.parent == ROOT:
        raise RuntimeError("Could not locate project root containing 'src'.")
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))

from mt_pinn_1d.result_archive import latest_previous_result_for_result


def _resolve(path: str | Path) -> Path:
    target = Path(path)
    return target if target.is_absolute() else ROOT / target


def _load(path: str | Path) -> dict:
    return json.loads(_resolve(path).read_text(encoding="utf-8"))


def _metric(result: dict, key: str) -> float:
    if key == "best_val_loss":
        return float(result["best_val_loss"])
    return float(result["test_metrics"][key])


def _same_summary(lhs: dict, rhs: dict) -> bool:
    keys = ["best_val_loss", "loss", "loss_param", "loss_physics"]
    return all(abs(_metric(lhs, key) - _metric(rhs, key)) <= 1.0e-12 for key in keys)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-result", default="outputs/dataset_inverse_run/result.json", type=str)
    parser.add_argument("--pinn-result", default="outputs/dataset_pinn_run/result.json", type=str)
    parser.add_argument("--previous-pinn-result", default=None, type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline = _load(args.baseline_result)
    pinn = _load(args.pinn_result)
    print("split_sizes:", f"train={baseline['train_size']} val={baseline['val_size']} test={baseline['test_size']}")
    for key in ["best_val_loss", "loss", "loss_param", "loss_physics"]:
        b = _metric(baseline, key)
        p = _metric(pinn, key)
        print(f"{key}: baseline={b:.6e} pinn={p:.6e} ratio={p / max(b, 1.0e-12):.3f}")

    previous_result_path = None
    if args.previous_pinn_result is not None:
        previous_result_path = _resolve(args.previous_pinn_result)
    else:
        previous_result_path = latest_previous_result_for_result(ROOT, Path(args.pinn_result))

    if previous_result_path is not None and previous_result_path.exists():
        previous_pinn = _load(previous_result_path)
        if not _same_summary(previous_pinn, pinn):
            print("previous_pinn_result:", previous_result_path)
            for key in ["best_val_loss", "loss", "loss_param", "loss_physics"]:
                prev = _metric(previous_pinn, key)
                curr = _metric(pinn, key)
                base = _metric(baseline, key)
                print(
                    f"{key}_history: previous_pinn={prev:.6e} current_pinn={curr:.6e} "
                    f"baseline={base:.6e} current_vs_previous={curr / max(prev, 1.0e-12):.3f}"
                )


if __name__ == "__main__":
    main()
