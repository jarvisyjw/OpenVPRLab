import pytest
from PIL import Image

from src.dataloaders.valid.utm_folder import UTMFolderDataset


def _image(root, split, east, north):
    folder = root / "images" / "test" / split
    folder.mkdir(parents=True, exist_ok=True)
    name = f"@{east:.2f}@{north:.2f}@17@T@@@@@@@@@@@"
    Image.new("RGB", (8, 6)).save(folder / f"{name}.jpg")
    (folder / f"{name}.npy").write_bytes(b"cached descriptor, not an image")


def test_order_and_25m_ground_truth(tmp_path):
    for east in (100.0, 124.0, 126.0, 500.0):
        _image(tmp_path, "database", east, 1000.0)
    _image(tmp_path, "queries", 100.0, 1000.0)
    _image(tmp_path, "queries", 900.0, 1000.0)

    dataset = UTMFolderDataset(tmp_path, "toy")

    assert (dataset.num_references, dataset.num_queries, len(dataset)) == (4, 2, 6)
    assert [list(matches) for matches in dataset.ground_truth] == [[0, 1], []]
    assert "database" in dataset.image_paths[3] and "queries" in dataset.image_paths[4]
    assert dataset[5][1] == 5


def test_rejects_other_layouts(tmp_path):
    with pytest.raises(FileNotFoundError):
        UTMFolderDataset(tmp_path, "toy")
