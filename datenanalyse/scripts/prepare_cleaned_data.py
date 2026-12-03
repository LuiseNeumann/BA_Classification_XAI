"""Export the reviewed split and regenerate its descriptive analyses."""

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts.analyze_duplicates import analyze_splits
from scripts.analyze_masks import rows_with_area, write_mask_analysis
from scripts.paths import CLASSIFICATION, OUTPUT, PROJECT, SPLITS
from scripts.plot_class_distribution import write_distribution
from scripts.prepare_splits import fingerprint_splits, load_splits, prepare_splits

from cnn.config import CLASSES


DATA = PROJECT.parent / "data"
REPORT = OUTPUT / "bereinigt"
EXCLUSIONS = {
    ("test", "622583.jpg"): ("01", "Dateiidentisch mit 620078.jpg im Training"),
    ("train", "2092561.jpg"): ("66", "Visuell nahezu identisch mit 2666104.jpg in der Validierung"),
    ("train", "2259786.jpg"): ("67", "Visuell nahezu identisch mit 2149588.jpg in der Validierung"),
    ("train", "2838669.jpg"): ("69", "Visuell nahezu identisch mit 2838610.jpg in der Validierung"),
}


def clean_splits(original):
    cleaned = {}
    excluded = []
    for name, split in original.items():
        candidates = {image for split_name, image in EXCLUSIONS if split_name == name}
        filenames = split["path"].map(lambda path: Path(path).name)
        remove = filenames.isin(candidates)
        if set(filenames[remove]) != candidates or remove.sum() != len(candidates):
            raise ValueError(f"Expected exclusions do not match the {name} split")
        for row in split.loc[remove].itertuples(index=False):
            pair, reason = EXCLUSIONS[name, Path(row.path).name]
            excluded.append((pair, name, row.path, row.label, reason))
        cleaned[name] = split.loc[~remove]
    return cleaned, excluded


def export_images(splits, output):
    for name, split in splits.items():
        for label in CLASSES:
            (output / name / label).mkdir(parents=True)
        for row in split.itertuples(index=False):
            source = CLASSIFICATION / row.path
            destination = output / name / row.label / source.name
            if destination.exists():
                raise ValueError(f"Overlapping export paths: {destination}")
            shutil.copyfile(source, destination)


def write_reports(splits, excluded, original_hashes, output):
    split_dir = output / "splits"
    split_dir.mkdir(parents=True)
    for name, table in splits.items():
        table.to_csv(split_dir / f"{name}.csv", index=False)
    split_hashes = fingerprint_splits(split_dir)
    provenance = {
        "source": "manual_duplicate_review",
        "source_split_sha256": original_hashes,
        "sizes": {name: len(split) for name, split in splits.items()},
        "sha256": split_hashes,
    }
    (split_dir / "herkunft.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    with (output / "ausschluesse.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("paar", "split", "bild", "klasse", "grund"))
        writer.writerows(sorted(excluded))

    labels = Counter(label for split in splits.values() for label in split["label"])
    write_distribution(dict.fromkeys(CLASSES, 0) | labels, output / "klassenverteilung")
    excluded_names = {Path(path).name for _, _, path, _, _ in excluded}
    images = pd.DataFrame(rows_with_area(excluded_names))
    expected = Counter(
        (Path(row.path).name, row.label) for split in splits.values() for row in split.itertuples(index=False)
    )
    labeled = images.loc[images["klasse"] != "unlabeled"]
    if Counter(zip(labeled["bild"], labeled["klasse"], strict=True)) != expected:
        raise ValueError("Mask analysis and cleaned splits contain different labeled images")
    write_mask_analysis(images, output / "maskenanalyse")
    analyze_splits(splits, split_hashes, 6, output / "duplikate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-only", action="store_true", help="Export images without regenerating the reports")
    args = parser.parse_args()
    targets = (DATA,) if args.images_only else (DATA, REPORT)
    for target in targets:
        if target.exists():
            raise FileExistsError(f"Output directory already exists: {target}")
    provenance = prepare_splits()
    splits, excluded = clean_splits(load_splits(SPLITS))
    with TemporaryDirectory(prefix=".cleaned-", dir=PROJECT.parent) as temp:
        images = Path(temp) / "data"
        reports = Path(temp) / "reports"
        export_images(splits, images)
        if not args.images_only:
            write_reports(splits, excluded, provenance["sha256"], reports)
        images.rename(DATA)
        if not args.images_only:
            try:
                reports.rename(REPORT)
            except OSError:
                DATA.rename(images)
                raise
    print(f"Exported images: {DATA}")
    if not args.images_only:
        print(f"Cleaned analyses: {REPORT}")


if __name__ == "__main__":
    main()
