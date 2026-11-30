"""Render every stored SAM 3 instance mask in a distinct color."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.dataset import PROJECT
from scripts.painting import compose_overlay


def render_overlay(record, dataset, source_run, output):
    with Image.open(dataset / record["source"]) as source:
        original = source.convert("RGB")

    masks = []
    for instance in record["instances"]:
        with Image.open(source_run / instance["mask"]) as stored_mask:
            mask = stored_mask.convert("L")
        if mask.size != original.size:
            raise ValueError(f"Mask dimensions differ from the image: {instance['mask']}")
        masks.append(mask)

    target = output / record["class"] / record["image"]
    target.parent.mkdir(parents=True, exist_ok=True)
    compose_overlay(original, masks).save(target, quality=94, subsampling=0)


def render_run(source_run, output):
    state = source_run / ".run"
    selection = json.loads((state / "selection.json").read_text(encoding="utf-8"))
    config = json.loads((state / "run_config.json").read_text(encoding="utf-8"))
    dataset = Path(config["dataset"])
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists. Choose a new --output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)

    rendered = multi_ship = 0
    with TemporaryDirectory(prefix=".render-", dir=output.parent) as temporary:
        staging = Path(temporary) / "completed"
        staging.mkdir()
        for label, name in selection:
            record_file = state / "records" / label / f"{name}.json"
            record = json.loads(record_file.read_text(encoding="utf-8"))
            if record["status"] != "image_error":
                render_overlay(record, dataset, source_run, staging)
                rendered += 1
                multi_ship += len(record["instances"]) > 1
        staging.rename(output)

    print(f"{rendered} overlays, including {multi_ship} with multiple masks: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=PROJECT)
    parser.add_argument("--output", type=Path, required=True, help="New directory for reconstructed overlays")
    args = parser.parse_args()
    render_run(args.source_run, args.output)


if __name__ == "__main__":
    main()
