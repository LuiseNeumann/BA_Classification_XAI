"""Read the image-level labels and filenames from the Kaggle dataset."""

import csv
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = PROJECT.parent / "Ship_Classification_EfficientNet" / "data" / "raw"
ID_TO_CLASS = {1: "cargo", 2: "military", 3: "carrier", 4: "cruise", 5: "tanker"}


def label_groups(dataset):
    groups = {label: [] for label in ID_TO_CLASS.values()}
    seen = set()
    with (dataset / "train" / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = row["image"]
            if not name or Path(name).name != name or name in seen:
                raise ValueError(f"Invalid or duplicate image name: {name!r}")
            seen.add(name)
            groups[ID_TO_CLASS[int(row["category"])]].append(name)
    return groups


def unlabeled_images(dataset, labeled_names):
    seen = set(labeled_names)
    names = []
    with (dataset / "test_ApKoW4T.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            name = row["image"]
            if not name or Path(name).name != name or name in seen:
                raise ValueError(f"Invalid or duplicate image name: {name!r}")
            seen.add(name)
            names.append(name)
    return names
