# Schiffssegmentierung mit SAM 3

Dieses Teilprojekt erzeugt mit [SAM 3](https://github.com/facebookresearch/sam3)
binäre Instanzmasken für Schiffe in Kaggle-Bildern. Das Modell erhält für
jedes Bild denselben Textprompt `ship`. Die Klassenlabels aus dem Datensatz
dienen zur Ablage der Ergebnisse; SAM 3 bekommt sie nicht als Eingabe.

## Voraussetzungen und Eingabedaten

[uv](https://docs.astral.sh/uv/) verwaltet die Python-3.12-Umgebung.
Die [Download-Anleitung](../Ship_Classification_EfficientNet/data/DATEN_DOWNLOAD.md)
verlinkt den Kaggle-Datensatz. Für die Segmentierung muss der Rohdatenordner
`../Ship_Classification_EfficientNet/data/raw/` so aufgebaut sein:

```text
raw/
├── train/
│   ├── train.csv           # Spalten: image, category
│   └── images/             # Originalbilder beider CSV-Dateien
└── test_ApKoW4T.csv        # Spalte: image; nur für den Gesamtlauf nötig
```

Falls `train.csv` nach dem Entpacken direkt unter `raw/` liegt, lege sie
für diesen Ablauf unter `raw/train/` ab. Mit `--dataset PFAD` lässt sich
ein anderer Rohdatenordner mit derselben Struktur angeben.

## Segmentierung starten

Diese Befehle aus `segmentation/` ausführen:

```bash
uv sync --locked
uv run --locked python -m scripts.run_sam3
```

Der Gesamtlauf verarbeitet 6.252 Bilder der Klassen Cargo, Military,
Carrier, Cruise und Tanker sowie 2.680 Wettbewerbsbilder unter `unlabeled/`.
Die Standardwerte für `--confidence` (Mindestkonfidenz) und
`--mask-threshold` (Schwelle für die binäre Maske) liegen beide bei `0.5`.
Mit `--device auto` (Standard) verwendet das Skript CUDA, falls verfügbar,
sonst die CPU. Das Gerät lässt sich mit `--device cuda` oder `--device cpu`
explizit wählen.

Für einen kurzen Lauf mit fünf Bildern pro Klasse und Standard-Seed 42:

```bash
uv run --locked python -m scripts.run_sam3 --per-class 5 --output runs/stichprobe
```

`--labeled-only` verarbeitet alle gelabelten Bilder ohne die
Wettbewerbsbilder. Ein unterbrochener Lauf lässt sich mit derselben
Konfiguration und Bildauswahl fortsetzen. Das Skript überspringt bereits
ausgewertete Bilder und versucht Lesefehler erneut. Die gespeicherte
Konfiguration enthält absolute Pfade; nach einem Umzug oder bei geänderten
Einstellungen einen neuen Zielordner mit `--output` wählen.

## Ausgaben

Standardmäßig ist `segmentation/` der Zielordner. Die folgenden Pfade sind
relativ zum jeweiligen Zielordner:

| Pfad | Inhalt |
|---|---|
| `masks/<klasse>/<dateiname>/01.png` | Binäre Instanzmaske in Originalgröße (0 für Hintergrund, 255 für Vordergrund). `01.png` ist die Maske mit dem höchsten Score; weitere folgen ab `02.png`. |
| `overlay/<klasse>/<dateiname>` | Originalbild mit farbig überlagerten Instanzmasken. Ein Bild ohne Treffer bleibt ohne Einfärbung und hat keine Maskendatei. |
| `analysis/results.csv` | Eine Zeile pro Bild mit Status, Maskenzahl, Pfad und Score der besten Maske, Overlay-Pfad und Laufzeit. |
| `analysis/summary.json` | Statuszahlen insgesamt und je Klasse, Anzahl der Bilder mit mehreren Masken und Laufzeitstatistik. |
| `.run/` | Laufkonfiguration, Bildauswahl und Status je Bild; bei Treffern auch Score und Bounding Box pro Maske. |

Im dokumentierten Gesamtlauf erhielten **8.909 von 8.932 Bildern**
mindestens eine Maske. **2.886** Bilder erhielten mehrere Masken und
**23** keine. Die Masken sind Modellvorhersagen; mehrere Masken können auch
Teile desselben Schiffs abdecken. Flächen- und Klassenstatistiken stehen
in der [Datenanalyse](../datenanalyse/README.md).

### Overlays neu rendern

Aus den Originalbildern, PNG-Masken und `.run/`-Einträgen eines vorhandenen
Laufs lassen sich Overlays ohne neue Inferenz erzeugen. Der im Lauf
gespeicherte Rohdatenpfad muss erreichbar sein. `--output` muss auf einen
noch nicht vorhandenen Ordner zeigen:

```bash
uv run --locked python -m scripts.render_overlays --source-run runs/stichprobe --output runs/stichprobe-overlay
```

Ohne `--source-run` verwendet das Skript den Standardlauf unter
`segmentation/`. Modellgewichte und Ausgaben des Standardlaufs sind von
Git ausgeschlossen.

## Modell und Lizenz

Ohne `--model` nutzt das Skript eine lokale Kopie unter `.models/sam3/`,
wenn dort `model.safetensors` liegt. Andernfalls lädt es
[`facebook/sam3`](https://huggingface.co/facebook/sam3); dafür sind ein
freigeschaltetes Hugging-Face-Konto und eine Anmeldung erforderlich.
`--model` akzeptiert einen lokalen Transformers-Checkpoint-Ordner oder
eine Hugging-Face-Modell-ID. Die im dokumentierten Lauf verwendete Kopie
stammt aus diesem
[festen Snapshot](https://huggingface.co/DiffusionWave/sam3/tree/480147c4f3cf808f763e6d44f762e71616ea1cec)
unter der [SAM-Lizenz](https://github.com/facebookresearch/sam3/blob/main/LICENSE).
SHA-256 von `model.safetensors`:
`6d06f0a5f84e435071fe6603e61d0b4cc7b40e0d39d487cfd4d67d8cc11cc14a`.
