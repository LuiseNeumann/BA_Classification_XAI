"""Copy the existing classification splits or recreate them with its original recipe."""

import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import sklearn
from filelock import FileLock
from sklearn.model_selection import train_test_split

from scripts.paths import CLASSIFICATION, RAW, SPLITS

from data.prepare_data import collect


NAMES = ("train", "val", "test")
SEED = 42


def load_splits(folder):
    return {name: pd.read_csv(folder / f"{name}.csv") for name in NAMES}


def fingerprint_splits(folder):
    return {name: sha256((folder / f"{name}.csv").read_bytes()).hexdigest() for name in NAMES}


def validate_splits(splits, original):
    combined = pd.concat(splits.values(), ignore_index=True)
    if combined["path"].duplicated().any():
        raise ValueError("The split manifests contain an image more than once")
    if set(zip(combined["path"], combined["label"])) != set(zip(original["path"], original["label"])):
        raise ValueError("The split manifests do not match the original labeled dataset")


def prepare_splits(folder: Path = SPLITS):
    folder.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder.parent / f".{folder.name}.lock")):
        return prepare_locked(folder)


def prepare_locked(folder):
    original = collect(RAW)
    metadata = folder / "herkunft.json"
    if metadata.is_file():
        provenance = json.loads(metadata.read_text(encoding="utf-8"))
        if provenance["sha256"] != fingerprint_splits(folder):
            raise ValueError(f"Split manifests have changed since creation: {folder}")
        validate_splits(load_splits(folder), original)
        return provenance

    existing = CLASSIFICATION / "data" / "splits"
    present = [(existing / f"{name}.csv").is_file() for name in NAMES]
    if any(present) and not all(present):
        raise ValueError(f"The original project has only a partial set of split manifests: {existing}")
    if all(present):
        splits = load_splits(existing)
        origin = "copied_from_classification"
    else:
        train, rest = train_test_split(
            original, test_size=0.30, random_state=SEED, stratify=original["label"],
        )
        val, test = train_test_split(rest, test_size=0.5, random_state=SEED, stratify=rest["label"])
        splits = dict(zip(NAMES, (train, val, test)))
        splits = {name: split.sort_values("path") for name, split in splits.items()}
        origin = "recreated_from_original_labels"

    validate_splits(splits, original)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Unrecognized split manifests in {folder}")
    with TemporaryDirectory(prefix=".splits-", dir=folder.parent) as temporary:
        staged = Path(temporary) / folder.name
        staged.mkdir()
        for name, split in splits.items():
            split.to_csv(staged / f"{name}.csv", index=False)
        provenance = {
            "source": origin,
            "seed_if_recreated": SEED if not all(present) else None,
            "scikit_learn": sklearn.__version__,
            "sizes": {name: len(split) for name, split in splits.items()},
            "sha256": fingerprint_splits(staged),
        }
        (staged / metadata.name).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        staged.rename(folder)
    return provenance


if __name__ == "__main__":
    print(json.dumps(prepare_splits(), indent=2))
