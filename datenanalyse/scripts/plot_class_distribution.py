"""Plot the number of original Kaggle images with a label in each ship class."""

import argparse
import csv
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MultipleLocator

from scripts.paths import OUTPUT, RAW

from cnn.config import CLASSES, ID_TO_CLASS


def write_distribution(counts, output):
    total = sum(counts.values())
    if total == 0:
        raise ValueError("No labeled images found")
    classes = sorted(counts, key=counts.__getitem__, reverse=True)
    values = [counts[label] for label in classes]
    output.mkdir(parents=True, exist_ok=True)

    with (output / "klassenverteilung.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("klasse", "anzahl", "anteil_prozent"))
        writer.writerows((label, count, f"{100 * count / total:.2f}") for label, count in zip(classes, values))

    figure = Figure(figsize=(8.4, 4.5), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.subplots()
    axes.set_title("Gelabelte Bilder je Schiffsklasse", loc="left", fontsize=16, fontweight="bold", pad=24)
    subtitle = f"{total:,} Bilder mit Klassenlabel · Wettbewerbsbilder ohne Label nicht enthalten".replace(",", ".")
    axes.text(0, 1.025, subtitle, transform=axes.transAxes, fontsize=10, color="#445766")
    bars = axes.barh([label.title() for label in classes], values, color="#16766f", height=0.62)
    annotations = [
        f"{count:,}".replace(",", ".") + "  ·  " + f"{100 * count / total:.1f}".replace(".", ",") + " %"
        for count in values
    ]
    axes.bar_label(bars, labels=annotations, padding=7, color="#172633")
    axes.invert_yaxis()
    axes.set_xlim(0, max(values) * 1.24)
    axes.set_xlabel("Anzahl Bilder")
    axes.xaxis.set_major_locator(MultipleLocator(500))
    axes.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,.0f}".replace(",", ".")))
    axes.set_axisbelow(True)
    axes.grid(axis="x", color="#d8e2e6", linewidth=0.8)
    axes.tick_params(axis="both", length=0, pad=5)
    for spine in axes.spines.values():
        spine.set_visible(False)
    figure.savefig(output / "klassenverteilung.png", dpi=180)
    print(f"{total} labeled images: {counts}. Chart saved in {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT / "klassenverteilung")
    args = parser.parse_args()

    counts = dict.fromkeys(CLASSES, 0)
    with (args.dataset / "train" / "train.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            counts[ID_TO_CLASS[int(row["category"])]] += 1
    write_distribution(counts, args.output)


if __name__ == "__main__":
    main()
