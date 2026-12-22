"""MSLS test set (the former "MSLS challenge"), scored with its released labels.

Follows the official evaluation script (mapillary_sls/evaluate.py, im2im, "all"
subtask): panoramas are left out, a match is a database image of the same city
within 25 m, and queries without any match are not scored.
"""

from pathlib import Path
from typing import Any, Callable, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

CITIES = ("miami", "athens", "buenosaires", "stockholm", "bengaluru", "kampala")


class MSLSChallengeDataset(Dataset):
    """Database images of the six test cities followed by the scored queries."""

    def __init__(
        self,
        dataset_path: str,
        input_transform: Optional[Callable] = None,
        positive_distance: float = 25.0,
    ):
        self.dataset_name = "msls-challenge"
        self.dataset_path = Path(dataset_path)
        self.input_transform = input_transform

        db_images, q_images, self.ground_truth = [], [], []
        self.num_unscored_queries = 0
        for city in CITIES:
            db_paths, db_utm = self._read_split(city, "database")
            q_paths, q_utm = self._read_split(city, "query")
            matches = cKDTree(db_utm).query_ball_point(q_utm, r=positive_distance)
            for path, match in zip(q_paths, matches):
                if not match:
                    self.num_unscored_queries += 1
                    continue
                q_images.append(path)
                self.ground_truth.append(np.sort(np.asarray(match)) + len(db_images))
            db_images.extend(db_paths)

        self.dbImages = np.array(db_images)
        self.qImages = np.array(q_images)
        self.image_paths = np.concatenate((self.dbImages, self.qImages))
        self.num_references = len(self.dbImages)
        self.num_queries = len(self.qImages)

    def _read_split(self, city: str, split: str) -> Tuple[list, np.ndarray]:
        relative = Path("test") / city / split
        folder = self.dataset_path / relative
        raw, labels, subtask = (
            pd.read_csv(folder / f"{name}.csv", index_col=0)
            for name in ("raw", "postprocessed", "subtask_index")
        )
        if not (raw["key"].equals(labels["key"]) and raw["key"].equals(subtask["key"])):
            raise ValueError(f"The metadata files in {folder} list different images")
        keep = subtask["all"].to_numpy(bool) & ~raw["pano"].to_numpy(bool)
        paths = [str(relative / "images" / f"{key}.jpg") for key in raw["key"][keep]]
        return paths, labels.loc[keep, ["easting", "northing"]].to_numpy(np.float64)

    def __getitem__(self, index: int) -> Tuple[Any, int]:
        img = Image.open(self.dataset_path / self.image_paths[index]).convert("RGB")
        if self.input_transform:
            img = self.input_transform(img)
        return img, index

    def __len__(self) -> int:
        return len(self.image_paths)
