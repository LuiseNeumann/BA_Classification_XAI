"""Find exact duplicates and perceptually similar candidates across splits."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dctn

from scripts.paths import CLASSIFICATION, OUTPUT, SPLITS
from scripts.prepare_splits import load_splits, prepare_splits


KINDS = ("dateiidentisch", "pixelidentisch", "visueller_kandidat")
FIELDS = ("split_a", "split_b", "bild_a", "bild_b", "klasse_a", "klasse_b", "typ", "phash_distanz")


@dataclass(frozen=True)
class Fingerprint:
    path: str
    label: str
    file_hash: bytes
    pixel_hash: bytes
    perceptual_hash: int


def fingerprint(row):
    """Fingerprint the file bytes, the decoded RGB pixels and the coarse visual structure."""
    path = CLASSIFICATION / row.path
    content_hash = sha256(path.read_bytes()).digest()
    with Image.open(path) as source:
        rgb = source.convert("RGB")
        # Include the dimensions: the same byte sequence could be reshaped into another image.
        pixel_hash = sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).digest()
        scaled = rgb.convert("L").resize((32, 32), Image.Resampling.LANCZOS)

    # Ignore the first coefficient (global brightness) and binarize the remaining 63 values.
    coefficients = dctn(np.asarray(scaled, dtype=np.float64), norm="ortho")[:8, :8].ravel()[1:]
    bits = np.packbits(coefficients > np.median(coefficients))
    return Fingerprint(row.path, row.label, content_hash, pixel_hash, int.from_bytes(bits.tobytes(), "big"))


def find_matches(splits, threshold):
    matches = []
    # Compare each unordered pair of splits, never two images from the same split.
    for (name_a, images_a), (name_b, images_b) in combinations(splits.items(), 2):
        for a, b in product(images_a, images_b):
            # XOR marks differing pHash bits. Exact matches take precedence over this distance.
            distance = (a.perceptual_hash ^ b.perceptual_hash).bit_count()
            if a.file_hash == b.file_hash:
                kind = KINDS[0]
            elif a.pixel_hash == b.pixel_hash:
                kind = KINDS[1]
            elif distance <= threshold:
                kind = KINDS[2]
            else:
                continue
            matches.append(dict(zip(FIELDS, (name_a, name_b, a.path, b.path, a.label, b.label, kind, distance))))
    return sorted(matches, key=lambda row: (KINDS.index(row["typ"]), row["phash_distanz"], row["bild_a"], row["bild_b"]))


def save_examples(matches, output):
    exact = [row for row in matches if row["typ"] != KINDS[2]]
    candidates = [row for row in matches if row["typ"] == KINDS[2]]
    examples = exact[:4] + candidates[:12]
    if not examples:
        return
    columns, cell_width, cell_height = 2, 440, 170
    rows = (len(examples) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_width, rows * cell_height + 32), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 9), "Bildpaare aus verschiedenen Splits (pHash-Kandidaten visuell prüfen)", fill="#172633")
    for index, pair in enumerate(examples):
        x, y = index % columns * cell_width, index // columns * cell_height + 32
        draw.text((x + 8, y), f"{pair['typ']}  |  pHash-Distanz {pair['phash_distanz']}", fill="#172633")
        for col, side in enumerate(("a", "b")):
            path = Path(pair[f"bild_{side}"])
            left = x + col * (cell_width // 2) + 8
            with Image.open(CLASSIFICATION / path) as source:
                image = source.convert("RGB")
                image.thumbnail((210, 124), Image.Resampling.LANCZOS)
            sheet.paste(image, (left, y + 16))
            draw.text((left, y + 142), f"{pair[f'split_{side}']} · {pair[f'klasse_{side}']} · {path.name}", fill="#172633")
    sheet.save(output / "beispielpaare.jpg", quality=92)


def analyze_splits(splits, split_hashes, threshold, output):
    fingerprints = {name: [fingerprint(row) for row in split.itertuples(index=False)]
                    for name, split in splits.items()}
    matches = find_matches(fingerprints, threshold)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "aehnliche_paare.csv").open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(matches)
    pair_types = {
        f"{a}-{b}": dict(Counter(row["typ"] for row in matches if (row["split_a"], row["split_b"]) == (a, b)))
        for a, b in combinations(splits, 2)
    }
    test_pairs = [row for row in matches if row["split_b"] == "test"]
    summary = {
        "split_sha256": split_hashes,
        "phash_bits": 63, "phash_schwelle": threshold,
        "anzahl_paare_nach_typ": dict(Counter(row["typ"] for row in matches)),
        "anzahl_paare_nach_split": pair_types,
        "paare_mit_unterschiedlichem_label": sum(row["klasse_a"] != row["klasse_b"] for row in matches),
        "testbilder_mit_exaktem_paar": len({row["bild_b"] for row in test_pairs if row["typ"] != KINDS[2]}),
        "testbilder_mit_mindestens_einem_paar": len({row["bild_b"] for row in test_pairs}),
    }
    (output / "zusammenfassung.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_examples(matches, output)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=6, help="Maximum Hamming distance among 63 pHash bits")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 63:
        parser.error("--threshold must be between 0 and 63")
    provenance = prepare_splits()
    analyze_splits(load_splits(SPLITS), provenance["sha256"], args.threshold, OUTPUT / "duplikate")


if __name__ == "__main__":
    main()
