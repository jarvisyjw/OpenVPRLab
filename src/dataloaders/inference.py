from __future__ import annotations

from pathlib import Path
from typing import Callable

from PIL import Image
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class ImagePathDataset(Dataset):
    """Images from a directory, a text manifest, or one image path."""

    def __init__(
        self,
        input_path: str | Path,
        input_transform: Callable | None = None,
        recursive: bool = True,
    ) -> None:
        self.input_path = Path(input_path).expanduser().resolve()
        self.input_transform = input_transform
        self.recursive = recursive
        self.image_paths = self._discover_images()
        if not self.image_paths:
            raise FileNotFoundError(f"No supported images found in {self.input_path}")
        self.dataset_name = "inference"

    def _discover_images(self) -> list[Path]:
        if self.input_path.is_dir():
            iterator = self.input_path.rglob("*") if self.recursive else self.input_path.glob("*")
            return sorted(
                path.resolve()
                for path in iterator
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        if not self.input_path.is_file():
            raise FileNotFoundError(f"Inference input does not exist: {self.input_path}")
        if self.input_path.suffix.lower() in IMAGE_EXTENSIONS:
            return [self.input_path]

        paths = []
        for line in self.input_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            path = Path(line).expanduser()
            if not path.is_absolute():
                path = self.input_path.parent / path
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Manifest image does not exist: {path}")
            paths.append(path)
        return paths

    def __getitem__(self, index: int):
        image = Image.open(self.image_paths[index]).convert("RGB")
        if self.input_transform is not None:
            image = self.input_transform(image)
        return image, index

    def __len__(self) -> int:
        return len(self.image_paths)
