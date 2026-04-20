"""Helpers for preserving previous run artifacts for later comparisons."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path


def _resolve_output_dir(root: Path, output_dir: str | Path) -> Path:
    path = Path(output_dir)
    return path if path.is_absolute() else root / path


def _history_root(root: Path, output_dir: str | Path) -> Path:
    return root / "outputs" / "history" / Path(output_dir).name


def archive_existing_run(root: Path, output_dir: str | Path) -> Path | None:
    """Copy the current run outputs into the history area before they are overwritten."""

    run_dir = _resolve_output_dir(root, output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if not result_path.exists():
        return None

    archive_root = _history_root(root, output_dir)
    snapshot_dir = archive_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    snapshot_dir.mkdir(parents=True, exist_ok=False)

    for child in run_dir.iterdir():
        if child.is_file():
            shutil.copy2(child, snapshot_dir / child.name)

    metadata = {
        "archived_at": datetime.now().isoformat(timespec="seconds"),
        "source_output_dir": str(Path(output_dir)),
    }
    (snapshot_dir / "archive_meta.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    latest_previous_dir = archive_root / "latest_previous"
    if latest_previous_dir.exists():
        shutil.rmtree(latest_previous_dir)
    shutil.copytree(snapshot_dir, latest_previous_dir)
    return latest_previous_dir / "result.json"


def latest_previous_result_for_output(root: Path, output_dir: str | Path) -> Path | None:
    candidate = _history_root(root, output_dir) / "latest_previous" / "result.json"
    return candidate if candidate.exists() else None


def latest_previous_result_for_result(root: Path, result_path: str | Path) -> Path | None:
    result_dir = Path(result_path).parent.name
    if not result_dir:
        return None
    return latest_previous_result_for_output(root, result_dir)
