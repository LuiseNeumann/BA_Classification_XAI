# Zero-Shot-Schiffsklassifikation mit Qwen2.5-VL

Der Pilot verwendet den offiziellen Checkpoint
[`Qwen/Qwen2.5-VL-7B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
auf einer lokalen CUDA-GPU mit bfloat16. Die Modellrevision ist in
`classify.py` festgelegt. Beim ersten Start werden etwa 16,6 GB
Modellgewichte in den lokalen Hugging-Face-Cache geladen.

Aus `vlm/` ausführen:

```bash
uv sync --locked
uv run --locked python classify.py
```

Das Skript zieht mit Seed 42 je zehn Originalbilder aus dem
[gelabelten Testsplit](../datenanalyse/auswertung/splits/test.csv) und liest
sie unter `../Ship_Classification_EfficientNet/data/raw/`. Jedes Bild
wird mit der dynamischen Qwen-Bildauflösung auf höchstens 512 visuelle
Tokens begrenzt und erhält denselben Prompt:

> Welche Schiffsart befindet sich auf dem Bild: cruise, cargo, tanker,
> military oder carrier? Gib nur die Klasse zurück.

Ohne zusätzliches Training, Beispiele im Prompt oder freie Textgenerierung
bewertet Qwen die fünf möglichen Klassennamen per Teacher Forcing. Der
mittlere Log-Wahrscheinlichkeitswert ihrer Antworttokens entscheidet über
die Klasse. Pro Bild wird genau ein Klassenname ausgegeben.

Die Dateien liegen standardmäßig in `results/pilot_seed42/`:

| Datei | Inhalt |
|---|---|
| `vorhersagen.txt` | Ein Klassenname je Bild, in der Reihenfolge von `stichprobe.csv`. |
| `stichprobe.csv` | Bildpfade und tatsächliche Klassen. |
| `confusion_matrix.png` / `.csv` | Absolute Trefferzahlen: Zeilen sind die tatsächlichen Klassen, Spalten die Vorhersagen. |

Für einen erneuten Lauf einen neuen Ordner mit `--output` wählen. Sobald
die Gewichte im Cache liegen, funktioniert die Inferenz auch mit
`HF_HUB_OFFLINE=1`. Die Stichprobe mit 50 Bildern dient als Funktionstest;
ihre Klassenverteilung ist absichtlich ausgeglichen.

## Vollständiger Test und Vergleich mit EfficientNet‑B2

Aus `vlm/` wertet `--full-test` alle Bilder des angegebenen Manifests
einzeln aus. Für den Vergleich mit dem bereinigten CNN-Lauf:

```bash
uv run --locked python classify.py --full-test \
  --test-split ../Ship_Classification_EfficientNet/optuna_search/results/bereinigt_trial_008/splits/test.csv
```

> What type of ship is shown in this image: carrier, cargo, cruise, tanker,
> or military? Reply with exactly one word from the list.

Wie beim Pilot wählt das VLM genau eine der fünf Klassen per Teacher
Forcing. Der Lauf schreibt `test_predictions.csv`, `vorhersagen.txt` und
den Prompt mit Split-Prüfsumme in `results/test_bereinigt/`.

Aus `datenanalyse/` erzeugt `uv run --locked python -m scripts.compare_cnn_vlm`
den [lokalen Bericht](../datenanalyse/auswertung/vergleich_cnn_vlm/index.html)
mit Konfusionsmatrizen, Gesamt- und Klassenmetriken sowie zwei
Fehlergalerien. Vor der Auswertung prüft das Skript für beide Modelle
Bildpfade und Original-Labels gegen denselben Testsplit.

## Attention-Pilot: ein Testbild pro Klasse

Nach dem vollständigen Testlauf erzeugt dieser Befehl aus `vlm/` den
[lokalen Bericht](results/attention_pilot_seed42/index.html):

```bash
HF_HUB_OFFLINE=1 uv run --locked python attention.py
```

Der Pilot zieht mit Seed 42 je ein Bild pro tatsächlicher Klasse aus dem
bereinigten Testsplit. Er erklärt die im vollständigen Test gespeicherte
Qwen-Vorhersage mit demselben englischen Prompt. Das `eager`-Backend gibt
die Attention-Gewichte aus; der Pilot prüft, ob seine Vorhersage mit der
gespeicherten übereinstimmt. Für einen neuen Lauf `--output` angeben.

- **Direkte Attention:** Mittel der Köpfe der letzten Decoder-Schicht
  an den Query-Positionen, die das vorhergesagte Klassenwort bewerten.
- **Attention Rollout:** dieselben Query-Positionen, mit Attention über
  alle Decoder-Schichten und Residualverbindungen nach
  [Abnar & Zuidema (2020)](https://aclanthology.org/2020.acl-main.385/).
  Die erste Query-Position ist für alle Klassen gemeinsam; bei Wörtern
  mit nur einem Token unterscheiden sich direkte Attention und Rollout
  daher nicht nach der gewählten Zielklasse.
- **DecAF (Einzelbild):** V-Max-gewichteter Rollout ab Schichtindex 14
  nach [Han et al. (2026), § 3.2–3.3](https://arxiv.org/html/2510.19592v2#S3).
  Am letzten Prompt-Token wird die geglättete Attention des
  Hintergrund-Prompts von der Karte des Klassifikations-Prompts
  abgezogen. Negative Differenzen werden auf null gesetzt. Die
  Einzelbild-Adaption nutzt weder Video-Fusion noch SAM2.

In [`attention.py`](attention.py) liefert `visual_grid()` die Positionen
der Bildtokens innerhalb der gemeinsamen Bild-Text-Sequenz und ihr
zweidimensionales Raster. `attention_maps()` liest aus der letzten
Schicht die Zeilen der Antwort-Queries und die Spalten der Bildtokens.
Für die direkte Karte mittelt es über Köpfe und Antwort-Queries. Für
Rollout mittelt `rollout()` zuerst die Köpfe jeder Schicht (`A`), addiert
die Identitätsmatrix `I` und multipliziert die Matrizen `(A + I) / 2`
in Schichtreihenfolge. Das berücksichtigt indirekte Pfade über frühere
Tokens. Die V-Max-Variante gewichtet die Köpfe vorher: Pro Query zählt
das Maximum über die Bildtokens, dann wird über die Queries gemittelt
und durch den größten Kopfwert geteilt.

Für **Patch-Occlusion** werden rund 20 % der Bildtoken-Zellen durch den
Mittelwert der Qwen-Vorverarbeitung ersetzt. `occlusion.csv` vergleicht den
Abfall der mittleren Log-Wahrscheinlichkeit der gespeicherten
Vorhersageklasse bei den stärksten Zellen mit dem Mittel aus fünf
gleich großen Zufallsmaskierungen je Bild. Positive Werte bedeuten
einen schwächeren Klassenscore. Die Karten sind pro Bild und Methode
auf ihre eigene Farbskala normiert; die fünf Beispiele erlauben keinen
allgemeinen Vergleich der Methoden.
