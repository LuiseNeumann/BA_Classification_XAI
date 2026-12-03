"""Visualize Qwen attention on one test image per class and check it with patch occlusion."""

import argparse
import csv
import json
import random
from hashlib import sha256
from html import escape
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image
from torch.nn.functional import conv2d

from classify import (
    CLASSIFICATION, CLASSES, IMAGE_SIZE, MODEL, PROJECT, REVISION, SEED, TEST_PROMPT, TEST_SPLIT,
    AutoProcessor, Qwen2_5_VLForConditionalGeneration, candidate_scores, classify_image, read_split, render_prompt,
)


TEST_RUN = PROJECT / "results" / "test_bereinigt"
DECAF_START_LAYER = 14  # Zero-based, as in the Qwen2.5-VL-7B settings of Han et al.
DECAF_SMOOTH_SIZE = 7
OCCLUDED_SHARE = 0.20
RANDOM_REPEATS = 5
METHODS = ("Direkte Attention", "Attention Rollout", "DecAF (Einzelbild)")


def select_sample(split, run, seed):
    """Draw one image per true class from the exact split used by the saved predictions."""
    settings = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    expected = {
        "model": MODEL, "revision": REVISION, "prompt": TEST_PROMPT, "image_pixels": IMAGE_SIZE,
        "test_sha256": sha256(split.read_bytes()).hexdigest(),
    }
    if any(settings[key] != value for key, value in expected.items()):
        raise ValueError(f"{run} does not match the test split and model configuration")
    manifest = dict(read_split(split))
    with (run / "test_predictions.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if len(rows) != len(manifest) or {row["path"]: row["label_true"] for row in rows} != manifest:
        raise ValueError(f"{run} predictions do not match {split}")
    if any(row["label_pred"] not in CLASSES for row in rows):
        raise ValueError(f"Unknown predicted class in {run}")

    rng = random.Random(seed)
    sample = []
    for label in CLASSES:
        candidates = sorted((row for row in rows if row["label_true"] == label), key=lambda row: row["path"])
        if not candidates:
            raise ValueError(f"No test image for {label}")
        sample.append(rng.choice(candidates))
    return sample, expected["test_sha256"]


def image_inputs(processor, image, prompt, device):
    return processor(text=prompt, images=image, images_kwargs={"size": IMAGE_SIZE}, return_tensors="pt").to(device)


def visual_grid(inputs, processor):
    """Locate the decoder's image tokens and recover their two-dimensional grid."""
    frames, height, width = inputs.image_grid_thw[0].tolist()
    merge = processor.image_processor.merge_size
    tokens = inputs.input_ids[0].eq(processor.image_token_id).nonzero(as_tuple=True)[0]
    # image_grid_thw describes the vision patches before the spatial merge.
    shape = (height // merge, width // merge)
    if (
        frames != 1 or height % merge or width % merge
        or tokens.numel() != shape[0] * shape[1]
        or inputs.pixel_values.shape[0] != height * width
    ):
        raise ValueError("The image token sequence does not match the Qwen spatial grid")
    return tokens, shape


def rollout(attentions, length, visual_tokens, *, vision_weighted=False):
    """Compose the head-averaged attention matrices, including residual connections."""
    identity = torch.eye(length, device=visual_tokens.device)
    result = identity
    for layer in attentions:
        # Tensor axes: batch, head, query token, key token.
        heads = layer[0, :, :length, :length].float()
        if vision_weighted:
            # V-Max: take each query's maximum over image keys, then average the queries.
            weights = heads[:, :, visual_tokens].amax(dim=-1).mean(dim=-1)
            weights = weights / weights.max().clamp_min(torch.finfo(weights.dtype).tiny)
            heads = heads * weights[:, None, None]
        # Adding the identity models the shortcut that keeps a token's own representation.
        transition = (heads.mean(dim=0) + identity) / 2
        result = transition @ result
    return result


def smooth(heatmap):
    radius = DECAF_SMOOTH_SIZE // 2
    positions = torch.arange(-radius, radius + 1, device=heatmap.device, dtype=heatmap.dtype)
    weights = (-positions.square() / 2).exp()  # sigma = 1 visual token
    kernel = torch.outer(weights, weights)
    return conv2d(heatmap[None, None], (kernel / kernel.sum())[None, None], padding=radius)[0, 0]


def attention_maps(model, processor, image, inputs, tokens, prompt_length, background_text):
    """Compute direct attention, standard rollout and the single-image DecAF contrast."""
    visual_tokens, shape = visual_grid(inputs, processor)
    result = model(**inputs, use_cache=False, output_attentions=True, logits_to_keep=len(tokens) + 1)
    layers = result.attentions
    if layers is None or len(layers) <= DECAF_START_LAYER:
        raise RuntimeError("The model did not return the expected Decoder attentions")

    # The query immediately before each answer token predicts it. The first is shared by all classes.
    queries = slice(prompt_length - 1, prompt_length - 1 + len(tokens))
    direct = layers[-1][0, :, queries, :][:, :, visual_tokens].float().mean(dim=(0, 1))
    full_rollout = rollout(layers, inputs.input_ids.shape[1], visual_tokens)
    standard = full_rollout[queries][:, visual_tokens].mean(dim=0)

    # DecAF compares the last prompt token in two prompts. Crop answer tokens before computing
    # the foreground head weights, so both forward passes use only their respective prompt.
    foreground = rollout(layers[DECAF_START_LAYER:], prompt_length, visual_tokens, vision_weighted=True)
    background = image_inputs(processor, image, render_prompt(processor, background_text), model.device)
    background_tokens, background_shape = visual_grid(background, processor)
    if background_shape != shape:
        raise ValueError("Object and background attention grids differ")
    background_result = model(**background, use_cache=False, output_attentions=True, logits_to_keep=1)
    background_rollout = rollout(
        background_result.attentions[DECAF_START_LAYER:], background.input_ids.shape[1],
        background_tokens, vision_weighted=True,
    )
    contrast = (
        smooth(foreground[-1, visual_tokens].reshape(shape))
        - smooth(background_rollout[-1, background_tokens].reshape(shape))
    ).clamp_min(0)
    baseline = float(candidate_scores(result.logits, [tokens])[0])
    return (direct.reshape(shape), standard.reshape(shape), contrast), baseline


def occlusion(model, inputs, tokens, maps, baseline, merge, rng):
    """Measure the change in the original class score after masking ranked or random cells."""
    n_cells = maps[0].numel()
    n_hidden = max(1, round(n_cells * OCCLUDED_SHARE))
    # The processor packs each merged image token as merge**2 consecutive input patches.
    patches = inputs.pixel_values.reshape(n_cells, merge**2, -1)

    def score_drop(indices):
        masked = patches.clone()
        masked[indices] = 0  # Zero in normalized pixel space represents the processor mean.
        occluded = dict(inputs, pixel_values=masked.reshape_as(inputs.pixel_values))
        logits = model(**occluded, use_cache=False, logits_to_keep=len(tokens) + 1).logits
        return baseline - float(candidate_scores(logits, [tokens])[0])

    # All methods share these same random masks, with an equal number of affected cells.
    control = mean(score_drop(rng.sample(range(n_cells), n_hidden)) for _ in range(RANDOM_REPEATS))
    rows = []
    for method, heatmap in zip(METHODS, maps, strict=True):
        if not torch.isfinite(heatmap).all():
            raise ValueError(f"Nonfinite attention values in {method}")
        flat = heatmap.flatten()
        top = None
        if flat.max() > flat.min():
            # A flat map has no meaningful ranking; ties otherwise keep raster order.
            top = score_drop(torch.argsort(flat, descending=True, stable=True)[:n_hidden])
        rows.append({
            "methode": method, "rasterzellen": n_cells, "abgedeckt": n_hidden,
            "log_score_original": baseline, "score_abfall_top": top, "score_abfall_zufall_mittel": control,
        })
    return rows


def save_panel(output, image, sample, maps):
    figure = Figure(figsize=(13, 3.8), layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle(f"Original-Label: {sample['label_true']}   |   Qwen: {sample['label_pred']}   |   {Path(sample['path']).name}")
    axes = figure.subplots(1, 4)
    for axis, title in zip(axes, ("Originalbild", *METHODS), strict=True):
        axis.imshow(image)
        axis.set_title(title)
        axis.set_axis_off()
    for axis, heatmap in zip(axes[1:], maps, strict=True):
        # Rescale only for display. Nearest-neighbor keeps the model's grid visible.
        values = heatmap.cpu().numpy()
        spread = values.max() - values.min()
        if spread == 0:
            axis.set_title(f"{axis.get_title()}\n(konstante Karte)")
            continue
        scaled = (values - values.min()) / spread
        axis.imshow(scaled, cmap="inferno", vmin=0, vmax=1, alpha=0.66 * scaled,
                    extent=(-0.5, image.width - 0.5, image.height - 0.5, -0.5), interpolation="nearest")
    figure.savefig(output, dpi=145)


def analyze_image(sample, model, processor, prompt, candidates, output, rng):
    with Image.open(CLASSIFICATION / sample["path"]) as source:
        image = source.convert("RGB")
    predicted = sample["label_pred"]
    tokens = candidates[CLASSES.index(predicted)]
    inputs = image_inputs(processor, image, prompt + predicted, model.device)
    prompt_length = inputs.input_ids.shape[1] - len(tokens)
    if inputs.input_ids[0, prompt_length:].tolist() != tokens:
        raise ValueError(f"Unexpected tokenization of the answer {predicted!r}")

    # Preserve the recorded prediction even if the backend used for attention changes its score.
    eager_prediction = classify_image(image, model, processor, prompt, candidates)
    background_text = f"What is visible in the background of this image? Ignore the main ship (labeled {predicted}) and its details."
    maps, baseline = attention_maps(model, processor, image, inputs, tokens, prompt_length, background_text)
    rows = occlusion(model, inputs, tokens, maps, baseline, processor.image_processor.merge_size, rng)
    save_panel(output / f"{sample['label_true']}.png", image, sample, maps)
    details = {
        **sample, "eager_prediction": eager_prediction, "grid_height_width": list(maps[0].shape),
        "background_prompt": background_text,
    }
    return details, rows


def save_report(output, samples, rows, settings):
    with (output / "occlusion.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "run_config.json").write_text(json.dumps({**settings, "examples": samples}, indent=2) + "\n", encoding="utf-8")

    sections = []
    for sample in samples:
        actual = escape(sample["label_true"])
        predicted = escape(sample["label_pred"])
        name = escape(Path(sample["path"]).name)
        outcome = "richtig" if actual == predicted else "falsch"
        checks = [row for row in rows if row["path"] == sample["path"]]
        values = []
        for row in checks:
            top = row["score_abfall_top"]
            top_text = "— (konstante Karte)" if top is None else f"{top:+.3f}"
            values.append(
                f"<tr><td>{escape(row['methode'])}</td><td>{row['abgedeckt']} / {row['rasterzellen']}</td>"
                f"<td>{top_text}</td><td>{row['score_abfall_zufall_mittel']:+.3f}</td></tr>"
            )
        comparison = ""
        if sample["eager_prediction"] != sample["label_pred"]:
            comparison = f"<p>Mit Attention-Backend <code>eager</code> lautet die Vorhersage {escape(sample['eager_prediction'])}.</p>"
        sections.append(f"""<section>
  <h2>Original-Label: {actual} · Qwen: {predicted} ({outcome})</h2>
  <p>{name}</p>{comparison}
  <a href="{actual}.png"><img src="{actual}.png" alt="Original und drei Attention-Heatmaps für {name}"></a>
  <table><thead><tr><th>Methode</th><th>Abgedeckte Zellen</th><th>Score-Abfall Top-Patches</th>
    <th>Score-Abfall Zufall (Mittel)</th></tr></thead><tbody>{"".join(values)}</tbody></table>
</section>""")
    (output / "index.html").write_text(f"""<!doctype html>
<html lang="de">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen Attention – fünf Testbilder</title>
<style>
body {{ font: 1rem system-ui, sans-serif; color: #172633; max-width: 90rem; margin: auto; padding: 1.4rem; }}
img {{ width: 100%; max-width: 85rem; }}
section {{ border-top: 1px solid #d5dfe2; margin-top: 1.5rem; padding-top: .5rem; }}
table {{ border-collapse: collapse; }} th, td {{ border: 1px solid #d5dfe2; padding: .35rem .7rem; }}
th {{ background: #edf2f4; }} td:not(:first-child) {{ text-align: right; }}
</style></head>
<body>
<h1>Qwen2.5-VL: Attention auf fünf Testbildern</h1>
<p>Ein Bild pro tatsächlicher Schiffsklasse, ausgewählt mit Seed {settings['seed']}.
Der Klassenscore ist die mittlere Log-Wahrscheinlichkeit der Tokens der gespeicherten Vorhersage.
Der englische Testprompt bleibt für direkte Attention und Rollout unverändert.
DecAF verwendet zusätzlich einen Hintergrund-Prompt, ohne zeitliche Fusion.</p>
<p>Die Farbskala jeder Karte ist separat normiert. Ein positiver Score-Abfall bedeutet,
dass Qwen die Klasse nach dem Abdecken schwächer bewertet. Die Zufallskontrolle verwendet
{RANDOM_REPEATS} Maskierungen derselben Größe. Attention-Karten und diese Stichprobe sind kein kausaler Nachweis.</p>
<p><a href="occlusion.csv">Occlusion-Werte (CSV)</a> · <a href="run_config.json">Laufparameter und Bildliste (JSON)</a></p>
{"".join(sections)}
</body></html>
""", encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-split", type=Path, default=TEST_SPLIT)
    parser.add_argument("--test-run", type=Path, default=TEST_RUN)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (args.output or PROJECT / "results" / f"attention_pilot_seed{args.seed}").resolve()
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output directory.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The pilot requires a CUDA GPU with bfloat16 support.")

    sample, split_hash = select_sample(args.test_split, args.test_run, args.seed)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
    processor.tokenizer.padding_side = "right"
    prompt = render_prompt(processor, TEST_PROMPT)
    candidates = processor.tokenizer(list(CLASSES), add_special_tokens=False).input_ids
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="eager",
    ).to("cuda").eval()
    settings = {
        "model": MODEL, "revision": REVISION, "prompt": TEST_PROMPT, "test_sha256": split_hash,
        "seed": args.seed, "image_pixels": IMAGE_SIZE, "attention_backend": "eager",
        "decaf_first_layer_index": DECAF_START_LAYER, "decaf_smoothing_kernel": DECAF_SMOOTH_SIZE,
        "occlusion_share": OCCLUDED_SHARE, "occlusion_random_repeats": RANDOM_REPEATS,
    }
    rng = random.Random(args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".attention-", dir=output.parent) as temp:
        staged = Path(temp)
        details, checks = [], []
        for row in sample:
            result, occluded = analyze_image(row, model, processor, prompt, candidates, staged, rng)
            details.append(result)
            checks.extend({**row, **measurement} for measurement in occluded)
            print(f"{Path(row['path']).name}: {row['label_true']} → {row['label_pred']}", flush=True)
        save_report(staged, details, checks, settings)
        staged.rename(output)
    print(f"Report: {output / 'index.html'}")


if __name__ == "__main__":
    main()
