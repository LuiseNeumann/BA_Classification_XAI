# Schiffssegmentierung mit SAM 3

Das Segmentierungsprojekt liegt neben `Ship_Classification_EfficientNet/`.
Standardmäßig liest es die Originalbilder und Kaggle-CSV-Dateien aus
`../Ship_Classification_EfficientNet/data/raw/`. Mit `--dataset` lässt
sich ein anderer Rohdatenpfad angeben.

```text
segmentation/
├── masks/<klasse>/<dateiname>/01.png   # binäre Instanzmasken in Originalgröße
├── overlay/<klasse>/<dateiname>        # Originalbild mit allen farbigen Masken
├── scripts/                            # Inferenz und Overlay-Rendering
├── analysis/                           # Ergebnis-CSV und Zusammenfassung
├── .run/                               # Konfiguration und Status je Bild
├── pyproject.toml
└── uv.lock
```

Die fünf Klassenordner enthalten 6.252 Bilder mit Klassenlabel. Unter
`unlabeled/` liegen die 2.680 Wettbewerbsbilder ohne Klassenlabel.
`01.png` ist die höchstbewertete Maske; weitere Masken desselben Bildes
haben fortlaufende Nummern. Bilder ohne Treffer bleiben im Overlay ohne
Einfärbung und haben keine PNG-Maske.

## Befehle

Aus diesem Ordner ausführen:

```bash
uv sync --locked
uv run --locked python -m scripts.run_sam3 --device cuda
```

Der Gesamtlauf mit dem Prompt `ship` verarbeitet standardmäßig alle
8.932 Bilder. Fertige Bilder werden beim Fortsetzen übersprungen.
Für andere Einstellungen einen neuen Zielordner mit `--output` wählen.
`--labeled-only` begrenzt einen neuen Lauf auf die Bilder mit Klassenlabel.
Die Klassenverteilung und weitere Auswertungen liegen neben diesem
Projekt in [`../datenanalyse/`](../datenanalyse/).

Vorhandene Overlays lassen sich ohne erneute Inferenz aus den PNG-Masken
rekonstruieren, beispielsweise für einen alternativen Anzeigeordner:

```bash
uv run --locked python -m scripts.render_overlays --output /pfad/zum/neuen/ordner
```

## Modell und Lizenz

Das Skript nutzt die lokale Kopie unter `.models/sam3/` oder lädt
[`facebook/sam3`](https://huggingface.co/facebook/sam3) mit Hugging-Face-
Freischaltung. Die lokale Kopie stammt aus diesem
[festen Snapshot](https://huggingface.co/DiffusionWave/sam3/tree/480147c4f3cf808f763e6d44f762e71616ea1cec)
unter der [SAM-Lizenz](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
SHA-256 von `model.safetensors`:
`6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`.
