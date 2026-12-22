import pandas as pd

from src.dataloaders.valid.msls_challenge import CITIES, MSLSChallengeDataset


def _split(root, city, split, rows):
    folder = root / "test" / city / split
    folder.mkdir(parents=True)
    frame = pd.DataFrame(rows, columns=["key", "easting", "pano", "all"])
    frame["northing"] = 0.0
    frame[["key", "pano"]].to_csv(folder / "raw.csv")
    frame[["key", "easting", "northing"]].to_csv(folder / "postprocessed.csv")
    frame[["key", "all"]].to_csv(folder / "subtask_index.csv")


def test_official_filters_and_city_offsets(tmp_path):
    for city in CITIES:
        _split(tmp_path, city, "database",
               [("pano", 0.0, True, True), ("near", 20.0, False, True), ("far", 90.0, False, True)])
        _split(tmp_path, city, "query",
               [("match", 0.0, False, True), ("lost", 500.0, False, True),
                ("pano", 20.0, True, True), ("other_subtask", 20.0, False, False)])

    dataset = MSLSChallengeDataset(tmp_path)

    assert (dataset.num_references, dataset.num_queries) == (12, 6)
    assert dataset.num_unscored_queries == 6
    # Only "near" matches, and only within the query's own city.
    assert [list(matches) for matches in dataset.ground_truth] == [[2 * i] for i in range(6)]
