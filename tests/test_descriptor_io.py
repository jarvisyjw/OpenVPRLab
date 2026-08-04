import numpy as np

from src.utils.descriptor_io import save_descriptor_archive


def test_descriptor_archive_round_trip(tmp_path):
    path = save_descriptor_archive(
        tmp_path,
        dataset_name="example",
        descriptors=np.arange(12, dtype=np.float64).reshape(3, 4),
        indices=np.asarray([0, 1, 2]),
        image_paths=["a.jpg", "b.jpg", "c.jpg"],
        num_references=2,
        num_queries=1,
    )
    archive = np.load(path)
    assert archive["descriptors"].dtype == np.float32
    assert archive["descriptors"].shape == (3, 4)
    assert archive["indices"].tolist() == [0, 1, 2]
    assert archive["image_paths"].tolist() == ["a.jpg", "b.jpg", "c.jpg"]
    assert archive["num_references"].item() == 2
    assert archive["num_queries"].item() == 1
