"""Test sets stored as image folders whose file names carry UTM coordinates.

Expected layout (the VPR-datasets-downloader format)::

    <dataset_path>/images/test/database/@<easting>@<northing>@...@.jpg
    <dataset_path>/images/test/queries/@<easting>@<northing>@...@.jpg

A database image is a correct match when it lies within 25 m of the query.
"""

import os
from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def is_utm_folder(dataset_path) -> bool:
    root = Path(dataset_path) / "images" / "test"
    return (root / "database").is_dir() and (root / "queries").is_dir()


class UTMFolderDataset(Dataset):
    """Database images followed by query images, with a UTM distance ground truth."""

    def __init__(
        self,
        dataset_path: str,
        dataset_name: str,
        input_transform: Optional[Callable] = None,
        positive_distance: float = 25.0,
    ):
        if not is_utm_folder(dataset_path):
            raise FileNotFoundError(
                f"{dataset_path} must contain images/test/database and images/test/queries"
            )
        self.dataset_path = Path(dataset_path)
        self.dataset_name = dataset_name
        self.input_transform = input_transform

        self.dbImages, db_utm = self._read_split("database")
        self.qImages, q_utm = self._read_split("queries")
        self.ground_truth = [
            np.sort(np.asarray(matches, dtype=np.int64))
            for matches in cKDTree(db_utm).query_ball_point(q_utm, r=positive_distance)
        ]
        self.image_paths = np.concatenate((self.dbImages, self.qImages))
        self.num_references = len(self.dbImages)
        self.num_queries = len(self.qImages)

    def _read_split(self, split: str) -> Tuple[np.ndarray, np.ndarray]:
        relative = Path("images") / "test" / split
        # Other files (e.g. cached .npy descriptors) may sit next to the images.
        names = sorted(
            name
            for name in os.listdir(self.dataset_path / relative)
            if name.lower().endswith(IMAGE_SUFFIXES)
        )
        if not names:
            raise FileNotFoundError(f"No images in {self.dataset_path / relative}")
        utm = np.array([name.split("@")[1:3] for name in names], dtype=np.float64)
        return np.array([str(relative / name) for name in names]), utm

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        img = Image.open(self.dataset_path / self.image_paths[index]).convert("RGB")
        if self.input_transform:
            img = self.input_transform(img)
        return img, index

    def __len__(self) -> int:
        return len(self.image_paths)
