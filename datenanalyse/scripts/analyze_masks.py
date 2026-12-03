"""Summarize SAM 3 mask counts and foreground area by dataset class."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from scripts.masks import mask_paths, prediction_rows, union_mask
from scripts.paths import OUTPUT, RAW

from cnn.config import CLASSES


def rows_with_area(excluded=()):
    for row in prediction_rows():
        if row["image"] in excluded:
            continue
        if row["status"] not in {"detected", "no_detection"}:
            raise ValueError(f"Cannot analyze failed image {row['image']}")
        paths = mask_paths(row)
        with Image.open(RAW / "train" / "images" / row["image"]) as source:
            width, height = source.size
        foreground = union_mask(paths, (width, height)).histogram()[255]
        yield {
            "klasse": row["class"], "bild": row["image"], "anzahl_masken": len(paths),
            "bildflaeche_maskiert_prozent": 100 * foreground / (width * height),
        }


def summarize(images, groups):
    result = []
    for label in groups:
        subset = images.loc[images["klasse"] == label]
        count = subset["anzahl_masken"]
        area = subset.loc[count > 0, "bildflaeche_maskiert_prozent"]
        result.append({
            "klasse": label, "bilder": len(subset), "keine_maske": int((count == 0).sum()),
            "eine_maske": int((count == 1).sum()), "mehrere_masken": int((count > 1).sum()),
            "median_flaeche_prozent_bei_treffern": area.median(),
            "q25_flaeche_prozent_bei_treffern": area.quantile(0.25),
            "q75_flaeche_prozent_bei_treffern": area.quantile(0.75),
        })
    return pd.DataFrame(result)


def plot(images, summary, output):
    fig, (counts_ax, area_ax) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    labels = [label if label == "unlabeled" else label.title() for label in summary["klasse"]]
    positions = np.arange(len(labels))
    left = np.zeros(len(labels))
    for column, label, color in (
        ("keine_maske", "Keine", "#aa443d"), ("eine_maske", "Eine", "#37668a"),
        ("mehrere_masken", "Mehrere", "#16766f"),
    ):
        widths = 100 * summary[column].to_numpy() / summary["bilder"].to_numpy()
        counts_ax.barh(positions, widths, left=left, color=color, height=0.64, label=label)
        left += widths
    counts_ax.set(yticks=positions, yticklabels=labels, xlim=(0, 100), xlabel="Anteil der Bilder (%)",
                  title="Anzahl der Masken pro Bild")
    counts_ax.invert_yaxis()
    counts_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=3, frameon=False)

    areas = [images.loc[(images["klasse"] == label) & (images["anzahl_masken"] > 0),
                        "bildflaeche_maskiert_prozent"].to_numpy() for label in summary["klasse"]]
    area_ax.boxplot(areas, tick_labels=labels, orientation="horizontal", showfliers=False,
                    patch_artist=True, boxprops={"facecolor": "#b4dfd4"},
                    medianprops={"color": "#172633", "linewidth": 2})
    area_ax.set(xlim=(0, 100), xlabel="Anteil der Bildfläche (%)", title="Maskierte Fläche pro Bild mit Treffer")
    area_ax.invert_yaxis()
    area_ax.grid(axis="x", alpha=0.25)
    fig.savefig(output / "masken_pro_klasse.png", dpi=180)
    plt.close(fig)


def write_mask_analysis(images, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(images, (*CLASSES, "unlabeled"))
    images.to_csv(output / "masken_pro_bild.csv", index=False, float_format="%.4f")
    summary.to_csv(output / "masken_pro_klasse.csv", index=False, float_format="%.4f")
    plot(images, summary, output)
    print(summary.to_string(index=False))


def main():
    write_mask_analysis(pd.DataFrame(rows_with_area()), OUTPUT / "maskenanalyse")


if __name__ == "__main__":
    main()
