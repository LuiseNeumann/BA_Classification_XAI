# Datenanalyse: Schiffsdatensatz

Dieses Teilprojekt untersucht die Klassenverteilung des Kaggle-Datensatzes,
die SAM-3-Masken und mögliche Bildduplikate zwischen Train, Validierung und
Test. Es vergleicht außerdem zwei EfficientNet-B2-Modelle, die auf
Originalbildern bzw. Bildern mit maskiertem Hintergrund trainiert werden.

## Voraussetzungen

- [uv](https://docs.astral.sh/uv/) für die Python-3.12-Umgebung.
- [Kaggle-Rohdaten](../Ship_Classification_EfficientNet/data/DATEN_DOWNLOAD.md)
  unter `../Ship_Classification_EfficientNet/data/raw/`. Die
  Klassenverteilung liest `train/train.csv`; die Maskenanalyse liest die
  Originalbilder unter `train/images/`.
- Für Maskenanalyse und Modellvergleich: `analysis/results.csv` und
  `masks/` aus dem [SAM-3-Standardlauf](../segmentation/README.md) unter
  `../segmentation/`. Diese Ausgaben werden lokal erzeugt und sind nicht
  in Git enthalten.
- Für das Training der beiden Modellvarianten: eine für PyTorch verfügbare
  CUDA-GPU und Zugriff auf die vortrainierten ImageNet-Gewichte.

## Auswertung ausführen

Befehle aus `datenanalyse/` ausführen. Klassenverteilung, Split-Erstellung
und Duplikatsuche benötigen keine SAM-3-Masken:

```bash
uv sync --locked
uv run --locked python -m scripts.plot_class_distribution
uv run --locked python -m scripts.prepare_splits
uv run --locked python -m scripts.analyze_duplicates
```

Sobald der SAM-3-Standardlauf abgeschlossen ist:

```bash
uv run --locked python -m scripts.analyze_masks
uv run --locked python -m scripts.compare_classifiers
```

Die Sensitivitätsanalyse benötigt die Duplikatliste und gespeicherte
Testvorhersagen beider Varianten. Sie trainiert keine Modelle neu:

```bash
uv run --locked python -m scripts.compare_without_duplicate_candidates
```

Für einen separaten Modelllauf lässt sich mit `compare_classifiers --output`
ein anderer Zielordner angeben. Über `--comparison` kann die
Sensitivitätsanalyse denselben Ordner verwenden.

## Ausgabedateien

| Ordner unter `auswertung/` | Inhalt |
|---|---|
| [`klassenverteilung/`](auswertung/klassenverteilung/) | [`klassenverteilung.csv`](auswertung/klassenverteilung/klassenverteilung.csv) und Balkendiagramm für 6.252 Bilder mit Klassenlabel. |
| [`maskenanalyse/`](auswertung/maskenanalyse/) | `masken_pro_bild.csv` mit Maskenzahl und Flächenanteil; `masken_pro_klasse.csv` und Diagramm mit Verteilungen je Klasse und für `unlabeled`. |
| [`splits/`](auswertung/splits/) | Gemeinsame `train.csv`, `val.csv` und `test.csv`; [`herkunft.json`](auswertung/splits/herkunft.json) dokumentiert Herkunft und SHA-256-Prüfsummen. |
| [`duplikate/`](auswertung/duplikate/) | `aehnliche_paare.csv` mit splitübergreifenden Bildpaaren, `beispielpaare.jpg` und [`zusammenfassung.json`](auswertung/duplikate/zusammenfassung.json). |
| `modellvergleich/` | Lokale Checkpoints, Metriken und `test_predictions.csv` je Variante (`original/`, `maskiert/`); gemeinsame `vergleich.csv`, `vergleich_pro_klasse.csv` und nach der Sensitivitätsanalyse `sensitivitaet_duplikate.csv`. |

## Bereinigter Datensatz

Nach manueller Sichtung wurden drei Trainingsbilder und ein Testbild
ausgeschlossen. Die Entscheidungen stehen in
[`ausschluesse.csv`](auswertung/bereinigt/ausschluesse.csv). Die Split-Zuordnung
der übrigen Bilder bleibt gleich: **4.373 Training / 938 Validierung /
937 Test**. Unter `../data/{train,val,test}/<klasse>/` liegen lokale
Kopien der Originalbilder zur Durchsicht.

Die [bereinigten Auswertungen](auswertung/bereinigt/) enthalten eigene
[Split-CSV-Dateien](auswertung/bereinigt/splits/), Klassenverteilung,
Maskenanalyse und Duplikatsuche. Bei gleicher pHash-Schwelle bleiben
**93 visuelle Kandidatenpaare** und **kein datei- oder pixelidentisches
Paar** über Splitgrenzen hinweg. Die Maskenanalyse verwendet die
vorhandenen SAM-3-Masken und berücksichtigt weiterhin die 2.680
Wettbewerbsbilder ohne Klassenlabel.

Aus `datenanalyse/` erzeugt `uv run --locked python -m scripts.prepare_cleaned_data`
Bildkopien und Auswertungen, wenn die Zielordner noch nicht existieren.
Wenn die Auswertungen bereits vorliegen, lässt sich der lokale Bildordner
allein mit `--images-only` erzeugen.

## Ergebnisse

- **Klassenverteilung:** Cargo ist mit 2.120 Bildern (33,91 %) die größte
  Klasse, Cruise mit 832 Bildern (13,31 %) die kleinste.
- **Masken:** 2.886 von 8.932 Bildern haben mehrere Masken; 23 haben
  keine. Bei Cruise sind 804 von 832 Bildern mehrfach maskiert. Bei
  Carrier ist der mediane maskierte Flächenanteil unter den Bildern mit
  Treffer mit 26,5 % am größten.
- **Duplikate:** `620078.jpg` (Train) und `622583.jpg` (Test) sind
  dateiidentisch. Weitere 96 Paare sind pHash-Kandidaten. Insgesamt
  wurden 42 unterschiedliche Testbilder markiert.
- **Dokumentierter Modellvergleich:** Auf den 938 Testbildern erreicht **Original**
  94,56 % Accuracy und 94,99 % Macro-F1; **Maskiert** erreicht
  93,28 % Accuracy und 94,25 % Macro-F1. Die stärkste Recall-Abnahme
  betrifft Cargo (−4,09 Prozentpunkte). Carrier (+1,45) und Cruise
  (+0,80) verbessern sich. Auch nach Ausschluss aller 42 markierten
  Testbilder bleibt die Originalvariante vorne (94,31 % gegenüber
  93,08 % Accuracy).

## Methodik

### Datensatz und Splits

Klassenverteilung, Duplikatsuche und Modellvergleich betrachten die
6.252 gelabelten Bilder. Die 2.680 Wettbewerbsbilder ohne Klassenlabel
gehen beim SAM-3-Gesamtlauf als Gruppe `unlabeled` in die Maskenanalyse
ein. Der Testsplit zur Klassifikation stammt aus den gelabelten Bildern.

`prepare_splits` überprüft bereits vorhandene Analyse-Splits anhand ihrer
Prüfsummen und der Rohdaten. Bei der Ersterstellung übernimmt es die
Splits des Klassifikationsprojekts, falls diese vollständig vorliegen.
Die eingecheckten Analyse-Splits wurden mangels Originalmanifesten
stratifiziert im Verhältnis 70/15/15 mit Seed 42 rekonstruiert: 4.376
Trainings-, 938 Validierungs- und 938 Testbilder.

### Masken

Der Flächenanteil ist die Zahl der Pixel, die von mindestens einer Maske
abgedeckt sind, geteilt durch die Gesamtzahl der Pixel im Bild.
Überlappende Maskenpixel werden nur einmal gezählt. Die Tabelle pro Bild
enthält auch Nullwerte; die Flächenstatistik pro Klasse betrachtet nur
Bilder mit mindestens einer Maske. SAM-3-Vorhersagen sind keine manuellen
Referenzmasken; die Zahl der Masken ist keine geprüfte Schiffszahl.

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

In der **maskierten Variante** bleiben Pixel aus der Vereinigung aller SAM-3-
Masken erhalten. Der Hintergrund wird durch den ImageNet-Mittelwert
in RGB ersetzt. Bilder ohne Maske gehen unverändert ein, damit beide
Varianten dieselbe Stichprobe behalten. Die Sensitivitätsanalyse
berechnet die Metriken der feststehenden Checkpoints erneut, einmal
ohne exakte Duplikate und einmal ohne alle markierten Testbilder.
Die Trainingsdaten werden dafür nicht geändert. Ein einzelner Seed
und ein bereits im Projekt verwendetes Splitverfahren belegen keine
allgemeine Überlegenheit einer Variante.
