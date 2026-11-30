"""Repeat the paired test metrics after excluding flagged test photos."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from scripts.paths import OUTPUT

from cnn.config import CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=OUTPUT / "modellvergleich")
    parser.add_argument("--duplicates", type=Path, default=OUTPUT / "duplikate")
    args = parser.parse_args()
    split_hashes = [
        json.loads(path.read_text(encoding="utf-8"))["split_sha256"]
        for path in (args.comparison / "vergleich_config.json", args.duplicates / "zusammenfassung.json")
    ]
    if split_hashes[0] != split_hashes[1]:
        raise ValueError("Duplicate analysis and training used different splits")

    original, masked = [pd.read_csv(args.comparison / name / "test_predictions.csv")
                        for name in ("original", "maskiert")]
    if not original[["path", "label_true"]].equals(masked[["path", "label_true"]]):
        raise ValueError("Test sets differ between variants")

    pairs = pd.read_csv(args.duplicates / "aehnliche_paare.csv")
    test_pairs = pairs.loc[pairs["split_b"] == "test"]
    subsets = {
        "alle_testbilder": set(),
        "ohne_exakte_duplikate": set(test_pairs.loc[test_pairs["typ"] != "visueller_kandidat", "bild_b"]),
        "ohne_alle_aehnlichkeitskandidaten": set(test_pairs["bild_b"]),
    }
    table = []
    for name, excluded in subsets.items():
        keep = ~original["path"].isin(excluded)
        actual = original.loc[keep, "label_true"]
        if actual.empty:
            continue
        for variant, predictions in (("original", original), ("maskiert", masked)):
            predicted = predictions.loc[keep, "label_pred"]
            table.append({
                "teilmenge": name, "variante": variant, "testbilder": len(actual),
                "accuracy": accuracy_score(actual, predicted),
                "f1_macro": f1_score(actual, predicted, labels=CLASSES, average="macro", zero_division=0),
            })
    table = pd.DataFrame(table)
    table.to_csv(args.comparison / "sensitivitaet_duplikate.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
