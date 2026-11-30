# Datenanalyse: Schiffsdatensatz

Aus diesem Ordner aufrufen. Das Projekt liest die Rohbilder und
Klassenlabels aus `../Ship_Classification_EfficientNet/data/raw/` und die
SAM-3-Masken aus `../segmentation/`. Die Originalbilder und Masken werden
für die Auswertung nicht kopiert oder verändert.

```bash
uv sync --locked
uv run --locked python -m scripts.plot_class_distribution
uv run --locked python -m scripts.prepare_splits
uv run --locked python -m scripts.analyze_masks
uv run --locked python -m scripts.analyze_duplicates
uv run --locked python -m scripts.compare_classifiers
uv run --locked python -m scripts.compare_without_duplicate_candidates
```

## Auswertungen

| Ordner | Inhalt |
|---|---|
| [`klassenverteilung/`](auswertung/klassenverteilung/) | Balkendiagramm und CSV für alle 6.252 Bilder mit Klassenlabel; die 2.680 Wettbewerbsbilder ohne Label sind ausgeschlossen. |
| [`maskenanalyse/`](auswertung/maskenanalyse/) | Pro Bild: Zahl der Instanzmasken und maskierter Flächenanteil. Pro Klasse: keine/eine/mehrere Masken, Median und Quartile des Flächenanteils. |
| [`splits/`](auswertung/splits/) | Gemeinsame Train-/Validierungs-/Test-CSV mit Herkunft und SHA‑256-Prüfsummen. Die Originalmanifeste fehlten im Klon; die Splits wurden mit der Projektlogik (stratifiziert, 70/15/15, Seed 42) rekonstruiert. |
| [`duplikate/`](auswertung/duplikate/) | Splitübergreifende Bildpaare als CSV, Beispielbilder und Zusammenfassung. |
| `modellvergleich/` | Wird bei erneutem Start des Modellvergleichs erzeugt: Training je Variante, Testvorhersagen, Metriken und Sensitivitätsanalyse. |

## Ergebnisse

- **Masken:** 2.886 von 8.932 Bildern haben mehrere Masken; 23 haben
  keine. Bei Cruise sind 804 von 832 Bildern mehrfach maskiert. Bei
  Carrier ist der mediane maskierte Flächenanteil unter den Bildern mit
  Treffer mit 26,5 % am größten.
- **Duplikate:** `620078.jpg` (Train) und `622583.jpg` (Test) sind
  dateiidentisch. Weitere 96 Paare sind pHash-Kandidaten. Insgesamt
  wurden 42 unterschiedliche Testbilder markiert.
- **Modellvergleich:** Auf den 938 Testbildern erreicht **Original**
  94,56 % Accuracy und 94,99 % Macro-F1; **Maskiert** erreicht
  93,28 % Accuracy und 94,25 % Macro-F1. Die stärkste Recall-Abnahme
  betrifft Cargo (−4,09 Prozentpunkte). Carrier (+1,45) und Cruise
  (+0,80) verbessern sich. Auch nach Ausschluss aller 42 markierten
  Testbilder bleibt die Originalvariante vorne (94,31 % gegenüber
  93,08 % Accuracy).

### Masken

Der Flächenanteil ist die Vereinigung aller Masken im Bild geteilt durch
die gesamte Bildfläche. Überlappende Maskenpixel werden nur einmal
gezählt. Die Tabelle pro Bild enthält auch Nullwerte; die
Flächenstatistik pro Klasse betrachtet nur Bilder mit mindestens einer
Maske. SAM-3-Vorhersagen sind keine manuellen Referenzmasken; die Zahl
der Masken ist keine geprüfte Schiffszahl.

### Duplikate über Splits hinweg

Dateiidentische Paare werden per SHA‑256 gefunden, pixelidentische
Bilder über die dekodierten RGB-Pixel und ihre Abmessungen. Zusätzlich
werden 63-Bit-pHashes mit Hamming-Distanz bis einschließlich 6 verglichen.
Ähnlicher Bildaufbau kann auch bei unterschiedlichen Schiffen zu
Treffern führen. Solche Paare sind **Kandidaten**, keine bestätigten Duplikate.
Stark andere Perspektiven auf dasselbe Schiff werden nicht
systematisch erkannt.

### Original gegen maskiert

Beide Varianten verwenden dieselben 4.376 Trainings-, 938 Validierungs-
und 938 Testbilder, ImageNet-Pretraining, Seed 42, identische
Augmentation und Hyperparameter (224 px, Batchgröße 128, Adam mit
Lernrate 0,0003, Klassengewichte nur aus dem Training, CUDA-AMP).
Trainiert wird bis maximal 20 Epochen, mit Early Stopping nach drei
Epochen ohne Verbesserung des Validierungs-Loss. Bewertet wird der
beste Checkpoint nach Validierungs-Loss.

Im **maskierten** Arm bleiben Pixel aus der Vereinigung aller SAM-3-
Masken erhalten. Der Hintergrund wird durch den ImageNet-Mittelwert
in RGB ersetzt. Bilder ohne Maske gehen unverändert ein, damit beide
Varianten dieselbe Stichprobe behalten. Die Sensitivitätsanalyse
berechnet die Metriken der feststehenden Checkpoints erneut, einmal
ohne exakte Duplikate und einmal ohne alle markierten Testbilder.
Die Trainingsdaten werden dafür nicht geändert. Ein einzelner Seed
und ein bereits im Projekt verwendetes Splitverfahren belegen keine
allgemeine Überlegenheit einer Variante.
