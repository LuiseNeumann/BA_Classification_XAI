"""Compare two EfficientNet-B2 trainings on the same images and splits."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

from scripts.masks import mask_paths, prediction_rows, union_mask
from scripts.paths import CLASSIFICATION, OUTPUT, SPLITS
from scripts.prepare_splits import NAMES, load_splits, prepare_splits

from auswertung.evaluate import plot_history, report_metrics
from cnn.config import CLASSES, Config
from cnn.dataset import MEAN, ShipsDataset
from cnn.model import create_model
from cnn.train import compute_class_weights, predict, run_epoch, set_seed


BACKGROUND = tuple(round(channel * 255) for channel in MEAN)
DEFAULT_OUTPUT = OUTPUT / "modellvergleich"
VARIANTS = ("original", "maskiert")


class MaskedShipsDataset(ShipsDataset):
    def __init__(self, manifest, masks, **kwargs):
        super().__init__(manifest, **kwargs)
        self.masks = masks

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = CLASSIFICATION / row["path"]
        with Image.open(path) as source:
            image = source.convert("RGB")
        masks = self.masks[path.name]
        if masks:
            background = Image.new("RGB", image.size, BACKGROUND)
            image = Image.composite(image, background, union_mask(masks, image.size))
        return self.transform(image), CLASSES.index(row["label"])


def loaders(config, split_folder, masks):
    result = {}
    for name in NAMES:
        options = {"augment": name == "train", "image_size": config.image_size}
        manifest = split_folder / f"{name}.csv"
        dataset = (ShipsDataset(manifest, **options) if masks is None
                   else MaskedShipsDataset(manifest, masks, **options))
        result[name] = DataLoader(
            dataset, batch_size=config.batch_size, shuffle=name == "train",
            num_workers=config.num_workers, pin_memory=True, persistent_workers=config.num_workers > 0,
            generator=torch.Generator().manual_seed(config.seed),
        )
    return result


def train_variant(target, config, split_folder, device, masks):
    set_seed(config.seed)
    data = loaders(config, split_folder, masks)
    model = create_model(len(CLASSES), config.dropout, config.pretrained, config.freeze_backbone).to(device)
    weights = compute_class_weights(data["train"].dataset.df["label"]).to(device)
    training_loss = nn.CrossEntropyLoss(weight=weights)
    validation_loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda")
    history = []
    best_loss = math.inf
    best_epoch = stale = 0
    checkpoint = target / "best_efficientnet_b2.pt"

    print(f"Training {target.name} with {len(data['train'].dataset)} images", flush=True)
    for epoch in range(1, config.epochs + 1):
        tl, ta = run_epoch(model, data["train"], training_loss, device, optimizer, amp=True, scaler=scaler)
        vl, va = run_epoch(model, data["val"], validation_loss, device)
        if not (math.isfinite(tl) and math.isfinite(vl)):
            raise RuntimeError(f"Non-finite training or validation loss in epoch {epoch}")
        history.append({"epoch": epoch, "train_loss": tl, "train_accuracy": ta, "val_loss": vl, "val_accuracy": va})
        print(f"{target.name} {epoch}/{config.epochs}: train accuracy={ta:.4f} val accuracy={va:.4f} val loss={vl:.4f}", flush=True)
        if vl < best_loss - 1e-5:
            best_loss, best_epoch, stale = vl, epoch, 0
            torch.save({
                "state_dict": model.state_dict(), "classes": CLASSES, "config": asdict(config), "best_epoch": epoch,
            }, checkpoint)
        else:
            stale += 1
            if stale >= config.patience:
                break

    plot_history(history, target)
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(saved["state_dict"])
    actual, predictions = predict(model, data["test"], device)
    report_metrics(actual, predictions, target)
    pd.DataFrame({
        "path": data["test"].dataset.df["path"],
        "label_true": [CLASSES[index] for index in actual],
        "label_pred": [CLASSES[index] for index in predictions],
    }).to_csv(target / "test_predictions.csv", index=False)
    (target / "training_summary.json").write_text(json.dumps({
        "best_epoch": best_epoch, "epochs_completed": len(history), "best_val_loss": best_loss,
        "val_accuracy_at_best_loss": history[best_epoch - 1]["val_accuracy"],
        "checkpoint_selection": "validation_loss", "config": asdict(config),
    }, indent=2) + "\n", encoding="utf-8")


def compare_results(output):
    first, second = [pd.read_csv(output / name / "test_predictions.csv") for name in VARIANTS]
    if not first[["path", "label_true"]].equals(second[["path", "label_true"]]):
        raise ValueError("Test sets differ between variants")
    original_correct = first["label_pred"].eq(first["label_true"])
    masked_correct = second["label_pred"].eq(second["label_true"])

    overall = [json.loads((output / name / "metriken_gesamt.json").read_text()) for name in VARIANTS]
    comparison = pd.DataFrame([
        {"metrik": metric, "original": overall[0][metric], "maskiert": overall[1][metric],
         "differenz_pp": 100 * (overall[1][metric] - overall[0][metric])}
        for metric in ("accuracy", "f1_macro")
    ])
    comparison.to_csv(output / "vergleich.csv", index=False)

    per_class = [pd.read_csv(output / name / "metriken_pro_klasse.csv").set_index("klasse") for name in VARIANTS]
    table = pd.DataFrame({
        "support": per_class[0]["support"],
        "recall_original": per_class[0]["recall"],
        "recall_maskiert": per_class[1]["recall"],
        "f1_original": per_class[0]["f1"],
        "f1_maskiert": per_class[1]["f1"],
    })
    table["recall_differenz_pp"] = 100 * (table["recall_maskiert"] - table["recall_original"])
    table.to_csv(output / "vergleich_pro_klasse.csv")

    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.bar(x - 0.19, 100 * table["recall_original"], width=0.36, color="#37668a", label="Original")
    ax.bar(x + 0.19, 100 * table["recall_maskiert"], width=0.36, color="#16766f", label="Maskiert")
    ax.set(xticks=x, xticklabels=table.index.str.title(), ylabel="Recall (%)", ylim=(0, 110),
           title="EfficientNet-B2: Recall pro Klasse auf demselben Testsplit")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncols=2, frameon=False)
    fig.savefig(output / "recall_pro_klasse.png", dpi=180)
    plt.close(fig)

    paired = {
        "n_test": len(first), "both_correct": int((original_correct & masked_correct).sum()),
        "original_only_correct": int((original_correct & ~masked_correct).sum()),
        "masked_only_correct": int((~original_correct & masked_correct).sum()),
        "both_wrong": int((~original_correct & ~masked_correct).sum()),
    }
    (output / "gepaarte_ergebnisse.json").write_text(json.dumps(paired, indent=2) + "\n", encoding="utf-8")
    print(comparison.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive and workers non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training comparison")
    torch.set_num_threads(4)
    device = torch.device("cuda")
    config = Config(
        epochs=args.epochs, batch_size=args.batch_size, learning_rate=0.0003,
        num_workers=args.workers, amp=True, use_class_weights=True,
    )
    provenance = prepare_splits()
    predictions = {row["image"]: row for row in prediction_rows()}
    splits = load_splits(SPLITS)
    masks = {}
    no_mask = {}
    for name, split in splits.items():
        split_masks = {}
        for row in split.itertuples(index=False):
            image = Path(row.path).name
            prediction = predictions[image]
            if prediction["class"] != row.label or prediction["status"] not in {"detected", "no_detection"}:
                raise ValueError(f"No usable segmentation record for {image}")
            split_masks[image] = mask_paths(prediction)
        no_mask[name] = sum(not paths for paths in split_masks.values())
        masks.update(split_masks)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    settings = {
        "training": asdict(config), "split_sha256": provenance["sha256"],
        "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "background_rgb": list(BACKGROUND), "original_fallback_no_mask_by_split": no_mask,
    }
    with FileLock(str(output / ".train.lock"), timeout=0):
        manifest = output / "vergleich_config.json"
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != settings:
                raise ValueError(f"Existing experiment uses different settings in {output}")
        else:
            if any((output / name).exists() for name in VARIANTS):
                raise FileExistsError(f"Unrecognized model outputs in {output}")
            manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

        for name in VARIANTS:
            final = output / name
            if final.exists():
                if not (final / "training_summary.json").is_file():
                    raise ValueError(f"Incomplete experiment in {final}")
                print(f"Using completed run: {final}", flush=True)
                continue
            with TemporaryDirectory(prefix=".training-", dir=output) as temporary:
                target = Path(temporary) / name
                target.mkdir()
                train_variant(target, config, SPLITS, device, masks if name == "maskiert" else None)
                target.rename(final)
        compare_results(output)


if __name__ == "__main__":
    main()
