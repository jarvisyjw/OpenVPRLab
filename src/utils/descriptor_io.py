from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np


def descriptor_export_path(output: str | Path, dataset_name: str) -> Path:
    output = Path(output).expanduser()
    if output.suffix == ".npz":
        if dataset_name not in {"inference", "predict"}:
            return output.with_name(f"{output.stem}_{dataset_name}{output.suffix}")
        return output
    return output / f"{dataset_name}_descriptors.npz"


def save_descriptor_archive(
    output: str | Path,
    *,
    dataset_name: str,
    descriptors: np.ndarray,
    indices: np.ndarray,
    image_paths: Iterable[str | Path],
    num_references: int | None = None,
    num_queries: int | None = None,
) -> Path:
    path = descriptor_export_path(output, dataset_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    image_paths = np.asarray([str(item) for item in image_paths], dtype=np.str_)
    if len(image_paths) != len(descriptors):
        raise ValueError(
            f"Expected {len(descriptors)} image paths, got {len(image_paths)}"
        )
    payload = {
        "descriptors": np.asarray(descriptors, dtype=np.float32),
        "indices": np.asarray(indices, dtype=np.int64),
        "image_paths": image_paths,
        "dataset_name": np.asarray(dataset_name),
    }
    if num_references is not None:
        payload["num_references"] = np.asarray(num_references, dtype=np.int64)
    if num_queries is not None:
        payload["num_queries"] = np.asarray(num_queries, dtype=np.int64)
    np.savez_compressed(path, **payload)
    return path
