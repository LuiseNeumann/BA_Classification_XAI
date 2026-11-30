"""Segment ships in the Kaggle dataset with a single SAM 3 text prompt."""

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.dataset import DEFAULT_DATASET, PROJECT, label_groups, unlabeled_images


OFFICIAL_MODEL = "facebook/sam3"


def select_images(dataset, per_class, seed, include_unlabeled):
    groups = label_groups(dataset)
    rng = random.Random(seed)
    selection = []
    for label, names in groups.items():
        names.sort()
        if per_class is not None:
            if len(names) < per_class:
                raise ValueError(f"{label}: found {len(names)} images, need {per_class}")
            names = sorted(rng.sample(names, per_class))
        selection.extend((label, name) for name in names)
    if include_unlabeled:
        unlabeled = unlabeled_images(dataset, (name for _, name in selection))
        selection.extend(("unlabeled", name) for name in sorted(unlabeled))
    return selection


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Kaggle raw data directory")
    parser.add_argument("--per-class", type=int, help="Sample this many labeled images per class")
    parser.add_argument("--labeled-only", action="store_true", help="Exclude the unlabeled competition images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=PROJECT, help="Run directory (default: segmentation project)")
    parser.add_argument("--model", help="Local Transformers checkpoint directory or Hugging Face model ID")
    parser.add_argument("--prompt", default="ship")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=8)
    args = parser.parse_args()
    if args.cpu_threads < 1 or (args.per_class is not None and args.per_class < 1):
        parser.error("--per-class and --cpu-threads must be positive")
    if not (0 < args.confidence < 1 and 0 < args.mask_threshold < 1):
        parser.error("Thresholds must be strictly between zero and one")
    if not args.prompt.strip():
        parser.error("--prompt must not be empty")
    return args


def segment(image, model, processor, config):
    import torch

    inputs = processor(images=image, text=config["prompt"], return_tensors="pt")
    sizes = inputs.pop("original_sizes").tolist()
    inputs = inputs.to(device=model.device, dtype=model.dtype)
    with torch.inference_mode():
        output = model(**inputs)
        return processor.post_process_instance_segmentation(
            output,
            threshold=config["confidence"],
            mask_threshold=config["mask_threshold"],
            target_sizes=sizes,
        )[0]


def process_image(label, name, dataset, output, model, processor, config):
    from PIL import Image

    from scripts.painting import compose_overlay

    start = perf_counter()
    source = Path("train") / "images" / name
    record = {"class": label, "image": name, "source": source.as_posix()}
    try:
        with Image.open(dataset / source) as original:
            image = original.convert("RGB")
    except OSError as error:
        return {**record, "status": "image_error", "error": str(error)}

    predictions = segment(image, model, processor, config)
    scores = predictions["scores"].float().cpu().tolist()
    boxes = predictions["boxes"].float().cpu().tolist()
    masks = predictions["masks"].cpu().numpy()
    mask_folder = Path("masks") / label / name
    overlay_path = Path("overlay") / label / name
    (output / overlay_path).parent.mkdir(parents=True, exist_ok=True)
    instances = []
    review_masks = []
    for index in sorted(range(len(scores)), key=scores.__getitem__, reverse=True):
        mask = Image.fromarray(masks[index].astype("uint8") * 255)
        if mask.getbbox() is None:
            continue
        rank = len(instances) + 1
        mask_path = mask_folder / f"{rank:02d}.png"
        (output / mask_folder).mkdir(parents=True, exist_ok=True)
        mask.save(output / mask_path)
        instances.append({"mask": mask_path.as_posix(), "score": scores[index], "box_xyxy": boxes[index]})
        review_masks.append(mask)

    compose_overlay(image, review_masks).save(output / overlay_path, quality=94, subsampling=0)
    return {
        **record,
        "status": "detected" if instances else "no_detection",
        "width": image.width,
        "height": image.height,
        "instances": instances,
        "overlay": overlay_path.as_posix(),
        "seconds": round(perf_counter() - start, 4),
    }


def summarize(output, records):
    counts = Counter(record["status"] for record in records)
    times = [record["seconds"] for record in records if "seconds" in record]
    by_class = {}
    for record in records:
        by_class.setdefault(record["class"], Counter())[record["status"]] += 1
    summary = {
        "total_images": len(records),
        "statuses": dict(counts),
        "by_class": by_class,
        "multi_instance_images": sum(len(record.get("instances", [])) > 1 for record in records),
        "median_seconds_per_image": round(median(times), 3) if times else None,
        "image_processing_seconds": round(sum(times), 2),
    }
    analysis = output / "analysis"
    analysis.mkdir(exist_ok=True)
    with (analysis / "results.csv.tmp").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("class", "image", "status", "instances", "primary_score", "primary_mask", "overlay", "seconds"))
        for record in records:
            instances = record.get("instances", [])
            primary = instances[0] if instances else {}
            writer.writerow((
                record["class"], record["image"], record["status"], len(instances),
                primary.get("score"), primary.get("mask"), record.get("overlay"), record.get("seconds"),
            ))
    (analysis / "results.csv.tmp").replace(analysis / "results.csv")
    write_json(analysis / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def run(args):
    import torch
    import transformers
    from filelock import FileLock
    from transformers import Sam3Model, Sam3Processor

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested, but PyTorch cannot access a CUDA device")
    torch.set_num_threads(args.cpu_threads)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    local_model = PROJECT / ".models" / "sam3"
    model_source = args.model or (str(local_model) if (local_model / "model.safetensors").is_file() else OFFICIAL_MODEL)
    if Path(model_source).is_dir():
        model_source = str(Path(model_source).resolve())

    dataset = args.dataset.resolve()
    include_unlabeled = args.per_class is None and not args.labeled_only
    selection = select_images(dataset, args.per_class, args.seed, include_unlabeled)
    output = args.output.resolve()
    config = {
        "model": model_source,
        "device": device,
        "device_name": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "dtype": str(dtype),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cpu_threads": args.cpu_threads,
        "prompt": args.prompt,
        "confidence": args.confidence,
        "mask_threshold": args.mask_threshold,
        "per_class": args.per_class,
        "seed": args.seed,
        "dataset": str(dataset),
        "include_unlabeled": include_unlabeled,
    }
    state = output / ".run"
    state.mkdir(parents=True, exist_ok=True)
    config_path = state / "run_config.json"
    selection_path = state / "selection.json"
    with FileLock(str(state / ".run.lock"), timeout=0):
        if not config_path.exists() and (
            any(path.name not in {".run.lock", "run_config.tmp"} for path in state.iterdir())
            or any((output / name).exists() for name in ("masks", "overlay"))
        ):
            raise ValueError(f"Directory {output} contains files from an unknown run.")
        if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"Run settings differ in {output}. Choose another --output directory.")
        if selection_path.exists() and json.loads(selection_path.read_text(encoding="utf-8")) != [list(item) for item in selection]:
            raise ValueError(f"Image selection differs in {output}. Choose another --output directory.")
        write_json(config_path, config)
        write_json(selection_path, selection)
        record_paths = [state / "records" / label / f"{name}.json" for label, name in selection]
        records = [json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None for path in record_paths]
        remaining = sum(record is None or record["status"] == "image_error" for record in records)
        print(f"{len(selection)} selected, {remaining} to process on {config['device_name']} ({dtype}): {output}", flush=True)
        if remaining:
            processor = Sam3Processor.from_pretrained(model_source)
            model, loading_info = Sam3Model.from_pretrained(
                model_source, dtype=dtype, use_safetensors=True, output_loading_info=True,
            )
            if loading_info["missing_keys"] or loading_info["mismatched_keys"]:
                raise RuntimeError(f"SAM 3 detector weights did not fully load: {loading_info}")
            model = model.to(device).eval()
            completed = len(selection) - remaining
            progress_interval = max(10, len(selection) // 100)
            for index, ((label, name), path) in enumerate(zip(selection, record_paths, strict=True)):
                if records[index] is not None and records[index]["status"] != "image_error":
                    continue
                records[index] = process_image(label, name, dataset, output, model, processor, config)
                write_json(path, records[index])
                completed += 1
                if completed == 1 or completed % progress_interval == 0 or completed == len(selection):
                    print(f"{completed}/{len(selection)} ({label}/{name})", flush=True)
        summarize(output, records)


if __name__ == "__main__":
    run(parse_args())
