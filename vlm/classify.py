"""Classify a balanced pilot sample or an entire test split with Qwen2.5-VL."""

import argparse
import csv
import json
import random
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


PROJECT = Path(__file__).resolve().parent
CLASSIFICATION = PROJECT.parent / "Ship_Classification_EfficientNet"
TEST_SPLIT = PROJECT.parent / "datenanalyse" / "auswertung" / "splits" / "test.csv"
MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
CLASSES = ("cruise", "cargo", "tanker", "military", "carrier")
SEED = 42
PER_CLASS = 10
IMAGE_SIZE = {"shortest_edge": 4 * 28**2, "longest_edge": 512 * 28**2}
PROMPT = (
    "Welche Schiffsart befindet sich auf dem Bild: cruise, cargo, tanker, military oder carrier? "
    "Gib nur die Klasse zurück."
)
TEST_PROMPT = (
    "What type of ship is shown in this image: carrier, cargo, cruise, tanker, or military? "
    "Reply with exactly one word from the list."
)


def read_split(manifest):
    with manifest.open(newline="", encoding="utf-8") as source:
        images = [(row["path"], row["label"]) for row in csv.DictReader(source)]
    if not images or len({path for path, _ in images}) != len(images):
        raise ValueError(f"Empty split or duplicate paths in {manifest}")
    if any(label not in CLASSES for _, label in images):
        raise ValueError(f"Unknown class in {manifest}")
    return images


def select_images(manifest):
    groups = {label: [] for label in CLASSES}
    for path, label in read_split(manifest):
        groups[label].append(path)
    rng = random.Random(SEED)
    sample = []
    for label, paths in groups.items():
        unique_paths = sorted(set(paths))
        if len(unique_paths) < PER_CLASS:
            raise ValueError(f"{label}: found {len(unique_paths)} test images, need {PER_CLASS}")
        sample.extend((path, label) for path in rng.sample(unique_paths, PER_CLASS))
    rng.shuffle(sample)
    return sample


def render_prompt(processor, text):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def candidate_scores(logits, candidate_ids):
    """Mean log probability of each candidate's tokens in a right-padded batch."""
    log_probs = logits.float().log_softmax(dim=-1)
    scores = []
    for row, tokens in enumerate(candidate_ids):
        # The retained logits start at the final prompt position in every row.
        positions = torch.arange(len(tokens), device=logits.device)
        scores.append(log_probs[row, positions, tokens].mean())
    return torch.stack(scores)


def classify_image(image, model, processor, prompt, candidate_ids):
    """Score the five possible answers for one image without free-text generation."""
    inputs = processor(
        text=[prompt + label for label in CLASSES],
        images=[image] * len(CLASSES),
        images_kwargs={"size": IMAGE_SIZE},
        padding=True,
        return_tensors="pt",
    )
    answer_lengths = [len(tokens) for tokens in candidate_ids]
    sequence_lengths = inputs.attention_mask.sum(dim=1).tolist()
    prompt_length = sequence_lengths[0] - answer_lengths[0]
    for row, (length, tokens) in enumerate(zip(sequence_lengths, candidate_ids, strict=True)):
        if length != prompt_length + len(tokens) or inputs.input_ids[row, prompt_length:length].tolist() != tokens:
            raise ValueError(f"Unexpected tokenization of the answer {CLASSES[row]!r}")

    inputs = inputs.to(model.device)
    # The logit immediately before each answer token predicts that token.
    logits = model(**inputs, use_cache=False, logits_to_keep=max(answer_lengths) + 1).logits
    return CLASSES[int(candidate_scores(logits, candidate_ids).argmax())]


def write_results(output, sample, predictions):
    index = {label: position for position, label in enumerate(CLASSES)}
    matrix = [[0] * len(CLASSES) for _ in CLASSES]
    for (_, actual), predicted in zip(sample, predictions, strict=True):
        matrix[index[actual]][index[predicted]] += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pilot-", dir=output.parent) as temp:
        staged = Path(temp)
        (staged / "vorhersagen.txt").write_text("\n".join(predictions) + "\n", encoding="utf-8")
        with (staged / "stichprobe.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(("bild", "klasse"))
            writer.writerows(sample)
        with (staged / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(("tatsächlich / vorhergesagt", *CLASSES))
            writer.writerows((label, *counts) for label, counts in zip(CLASSES, matrix, strict=True))

        figure = Figure(figsize=(7, 5), layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.add_subplot()
        heatmap = axes.imshow(matrix, cmap="Blues", vmin=0, vmax=PER_CLASS)
        axes.set(
            xticks=range(len(CLASSES)), xticklabels=CLASSES,
            yticks=range(len(CLASSES)), yticklabels=CLASSES,
            xlabel="Vorhergesagte Klasse", ylabel="Tatsächliche Klasse",
            title=f"Qwen2.5-VL-7B-Instruct · Zero-Shot-Pilot (n={len(sample)})",
        )
        for row, counts in enumerate(matrix):
            for column, count in enumerate(counts):
                color = "white" if count > PER_CLASS / 2 else "black"
                axes.text(column, row, count, ha="center", va="center", color=color)
        figure.colorbar(heatmap, ax=axes, label="Anzahl Bilder")
        figure.savefig(staged / "confusion_matrix.png", dpi=180)
        staged.rename(output)


def write_test_predictions(output, images, predictions, split, split_hash):
    if sha256(split.read_bytes()).hexdigest() != split_hash:
        raise ValueError(f"Test split changed during inference: {split}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".test-", dir=output.parent) as temp:
        staged = Path(temp)
        with (staged / "test_predictions.csv").open("w", newline="", encoding="utf-8") as target:
            writer = csv.writer(target)
            writer.writerow(("path", "label_true", "label_pred"))
            writer.writerows((path, label, prediction)
                             for (path, label), prediction in zip(images, predictions, strict=True))
        (staged / "vorhersagen.txt").write_text("\n".join(predictions) + "\n", encoding="utf-8")
        settings = {
            "model": MODEL, "revision": REVISION, "prompt": TEST_PROMPT,
            "decision": "highest_mean_candidate_token_log_probability",
            "test_split": str(split.resolve()), "test_sha256": split_hash,
            "n_test_samples": len(images), "image_pixels": IMAGE_SIZE,
        }
        (staged / "run_config.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-test", action="store_true", help="Classify every test image with the English prompt")
    parser.add_argument("--test-split", type=Path, default=TEST_SPLIT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run_name = "test_bereinigt" if args.full_test else "pilot_seed42"
    output = (args.output or PROJECT / "results" / run_name).resolve()
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output directory.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The run requires a CUDA GPU with bfloat16 support.")

    split_hash = sha256(args.test_split.read_bytes()).hexdigest()
    sample = read_split(args.test_split) if args.full_test else select_images(args.test_split)
    prompt_text = TEST_PROMPT if args.full_test else PROMPT
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "right"
    prompt = render_prompt(processor, prompt_text)
    candidate_ids = processor.tokenizer(list(CLASSES), add_special_tokens=False).input_ids
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16,
    ).to("cuda").eval()

    predictions = []
    for path, _ in sample:
        with Image.open(CLASSIFICATION / path) as source:
            prediction = classify_image(source.convert("RGB"), model, processor, prompt, candidate_ids)
        predictions.append(prediction)
        print(prediction, flush=True)
    if args.full_test:
        write_test_predictions(output, sample, predictions, args.test_split, split_hash)
    else:
        write_results(output, sample, predictions)


if __name__ == "__main__":
    main()
