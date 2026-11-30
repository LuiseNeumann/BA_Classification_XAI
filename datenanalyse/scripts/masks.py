"""Access the binary SAM 3 masks without copying the segmentation outputs."""

import csv

from PIL import Image, ImageChops

from scripts.paths import SEGMENTATION


def prediction_rows():
    with (SEGMENTATION / "analysis" / "results.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def mask_paths(row):
    count = int(row["instances"])
    paths = sorted((SEGMENTATION / "masks" / row["class"] / row["image"]).glob("*.png"))
    if len(paths) != count or (count > 0) != (row["status"] == "detected"):
        raise ValueError(f"Mask count or status inconsistent for {row['image']}")
    return paths


def union_mask(paths, size):
    result = Image.new("L", size)
    for path in paths:
        with Image.open(path) as stored:
            if stored.size != size:
                raise ValueError(f"Mask dimensions do not match the image: {path}")
            result = ImageChops.lighter(result, stored.convert("L"))
    return result
