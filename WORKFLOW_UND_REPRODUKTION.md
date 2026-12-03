# Schiffsklassifikation: Workflow und Reproduktion

**Bester Optuna-Lauf: Studie 01 (`study_01`), Trial 008, Checkpoint aus Epoche 11.** Er erreichte **96,80 % Validierungsgenauigkeit**, **95,74 % Testgenauigkeit** (898/938) und **96,25 % Test-Macro-F1**. Für das Ziel von mindestens 97 % wären 910 richtige Vorhersagen nötig gewesen; es fehlten 12. Der Gewinner der paper-näheren Studie 02 erreichte 95,31 % Testgenauigkeit.

## 1. Ausgangspunkt, Daten und Modell

- **Vorlage:** [Salem et al. (2023)](https://doi.org/10.3390/app13031912), modifiziertes EfficientNet-B2 mit ImageNet-Transfer-Learning. Das Paper berichtet **97,75 %** für die Einzelmodellvariante mit `256 → 256 → 5` Ausgabebreiten (Tab. 4) und **98,38 %** für ein Ensemble (Tab. 6). Hier wurde ein Einzelmodell trainiert. Das Paper nennt die Split-Quote 70/15/15, aber keine Bild-IDs oder einen Seed, mit denen sich seine konkrete Aufteilung reproduzieren ließe.
- **Daten:** [Game of Deep Learning: Ship datasets (Kaggle)](https://www.kaggle.com/datasets/arpitjain007/game-of-deep-learning-ship-datasets). Wir verwendeten alle 6.252 gelabelten Bilder ohne Trimmen und teilten sie stratifiziert mit Seed `42` in **4.376 Training / 938 Validierung / 938 Test**. Die ungelabelten Kaggle-Wettbewerbsbilder wurden nicht für die Testmetriken verwendet. Die Klassenreihenfolge im Modell ist `cargo`, `military`, `carrier`, `cruise`, `tanker`.
- **Modell:** `torchvision.efficientnet_b2` mit `EfficientNet_B2_Weights.IMAGENET1K_V1` und neuem Klassifikationskopf `1408 → 256 → 256 → 5` mit ReLU und drei Dropout-Stellen. Der Backbone blieb trainierbar. Jeder Versuch startete neu von den ImageNet-Gewichten.
- **Vorverarbeitung:** RGB, quadratischer Resize, ImageNet-Normierung (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`). Zufälliges horizontales Spiegeln (`p=0.5`) und Shuffle nur im Training. Validierung und Test wurden in Float32 ohne Zufallsaugmentation ausgewertet.

## 2. Ausgangslauf und Änderungen vor Optuna

Der Ausgangslauf nutzte Adam, eine konstante Lernrate von `0.003`, Dropout `0.5`, Batch `32`, Bildgröße `224 × 224`, höchstens 20 Epochen und Early-Stopping-Patience `3`. Batch `128` in Float32 führte auf der 16-GB-GPU zu einem Speicherfehler. Deshalb wurde zuerst AMP bei unveränderter Batchgröße geprüft und erst danach Batch `128` getestet.

| Lauf | Änderung gegenüber dem vorherigen abgeschlossenen Lauf | Checkpoint-Epoche | Validierungsgenauigkeit | Differenz |
|---|---|---:|---:|---:|
| `00_baseline` | Batch `32`, Float32, keine Klassengewichte | 5 | 88,81 % | – |
| `01a_amp_control_batch32` | AMP einschalten | 13 | 90,62 % | +1,81 PP |
| `01b_amp_batch128` | Batch `32 → 128` | 3 | 90,83 % | +0,21 PP |
| `02_class_weights` | Trainingsklassen nach inverser Häufigkeit gewichten: `N / (5 × n_klasse)` | 8 | 91,26 % | +0,43 PP |
| `03_lower_lr` | Lernrate `0.003 → 0.0003` | 3 | 93,28 % | +2,03 PP |

Pro Lauf wurde der Checkpoint mit dem niedrigsten **Validierungsverlust** gespeichert. Erst danach wurden die Läufe anhand der Validierungsgenauigkeit dieser Checkpoints verglichen. `03_lower_lr` war der Gewinner der Ablation. Die drei dazwischenliegenden Läufe wurden nicht auf dem Testset ausgewertet.

## 3. Optuna-Studien und bisherige Testergebnisse

Beide abgeschlossenen Studien hatten **20 Trials, maximal 30 Epochen, Patience 6, Seed 42 und 4 DataLoader-Worker**. Trainiert wurde mit AMP (Float16-Autocast und GradScaler) auf CUDA. Der TPE-Sampler verwendete `n_startup_trials=5`; der Median-Pruner `n_startup_trials=5`, `n_warmup_steps=5` und `n_min_trials=3`. Beide Studien endeten mit 9 vollständigen und 11 per Pruning beendeten Trials, ohne Fehler.

- **Studie 01 – breite Suche:** AdamW und `CosineAnnealingLR` waren fest vorgegeben. Gesucht wurden Startlernrate (`0.00003–0.0008`, logarithmisch), Batch (`32`/`64`), Dropout (`0.1–0.6`, Schritt `0.1`), Bildgröße (`224`/`260`), Weight Decay (`0.000001–0.01`, logarithmisch), Klassengewichte (an/aus) und Label Smoothing (`0`/`0.05`/`0.1`). Die ersten zwei Trials starteten mit LR `0.0003`, Batch `64`, Weight Decay `0.00001`, Klassengewichten und Smoothing `0`: einmal Dropout `0.5` bei `224`, einmal `0.3` bei `260`.
- **Studie 02 – näher am Paper:** Adam, konstante Lernrate, `224 × 224`, kein Weight Decay, keine Klassengewichte und kein Label Smoothing. Gesucht wurden **nur** Lernrate (`0.0001–0.003`, logarithmisch), Batch (`32`/`64`/`128`) und Dropout (`0.2–0.8`, Schritt `0.1`). Der erste Trial startete mit der Paper-Kombination `0.003 / 128 / 0.5` und erreichte 93,39 % auf der Validierung. Der zweite variierte davon nur die Lernrate auf `0.0003`. Der vorangegangene, abgebrochene Lauf mit 20 Epochen und Patience 3 blieb separat und ging nicht in die Auswahl ein.

**Auswahlregel beider Studien:** höchste Validierungsgenauigkeit, bei Gleichstand niedrigerer zugehöriger ungewichteter Validierungsverlust. Für die finale Auswahl zählten nur vollständig beendete Trials. In Studie 01 hatten Trial 008 und 012 dieselbe Validierungsgenauigkeit; Trial 008 gewann mit Loss `0.16121` gegenüber `0.17317`. Pro Studie wurde die Auswahl in `selection.json` festgehalten, bevor nur der Gewinner getestet wurde.

| Ausgewerteter Checkpoint | Validierungsgenauigkeit | Testgenauigkeit | Richtige Testbilder | Test-Macro-F1 |
|---|---:|---:|---:|---:|
| Ausgangslauf `00_baseline`, Epoche 5 | 88,81 % | 89,45 % | 839/938 | 90,38 % |
| Ablation `03_lower_lr`, Epoche 3 | 93,28 % | 93,50 % | 877/938 | 94,31 % |
| **Studie 01: Trial 008, Epoche 11** | **96,80 %** | **95,74 %** | **898/938** | **96,25 %** |
| Studie 02: Trial 003, Epoche 14 | 96,38 % | 95,31 % | 894/938 | 95,79 % |

Studie 01 liegt **2,24 Prozentpunkte** über `03_lower_lr` und **0,43 Prozentpunkte** über Studie 02. Mehrere Einstellungen änderten sich gleichzeitig. Die Differenz lässt sich daher nicht allein AdamW, dem Scheduler oder der Bildgröße zuschreiben. Beide Studien verwenden denselben schon zuvor ausgewerteten Testsplit; das ist kein neuer unabhängiger Holdout. Macro-F1 gewichtet alle fünf Klassen gleich.

## 4. Exakte Gewinnerkonfigurationen

| Einstellung | Studie 01: bester Gesamtlauf `trial_008` | Studie 02: bester Adam-Lauf `trial_003` |
|---|---|---|
| Optimizer | `AdamW` | `Adam` |
| Startlernrate | `0.00016971391568471937` | `0.00016998978382700775` |
| Scheduler | `CosineAnnealingLR`, `T_max=30`, `eta_min = Startlernrate × 0.01` | keiner, Lernrate konstant |
| Weight Decay | `0.00011134097843203769` | `0.0` |
| Trainings-Batchgröße | `32` | `32` |
| Bildgröße | `260 × 260` | `224 × 224` |
| Dropout an allen drei Stellen | `0.4` | `0.2` |
| Klassengewichte / Label Smoothing | aus / `0.0` | aus / `0.0` |
| Seed / Worker / AMP | `42` / `4` / an | `42` / `4` / an |
| Maximale Epochen / Patience | `30` / `6` | `30` / `6` |
| Gespeichert / Training beendet | Epoche `11` / `17` | Epoche `14` / `20` |

Beide Optimizer nutzten PyTorch-Standardwerte `betas=(0.9, 0.999)`, `eps=1e-8`, `amsgrad=False`. Die Konfigurationen liegen in den jeweiligen Trial-Ordnern in `config.json` und `hyperparameters.json`. Die Epochenzahl im Scheduler ist das **geplante** Budget, nicht die Gewinner-Epoche oder die tatsächlich trainierte Dauer.

- **Gesamtgewinner:** [Checkpoint](optuna_search/results/study_01/trials/trial_008/best_efficientnet_b2.pt) · [Auswahl](optuna_search/results/study_01/selection.json) · [Testmetriken](optuna_search/results/study_01/final_result.json). SHA-256 des Original-Checkpoints: `31d957db216e91f9df9b0173c47b3901f44145fc25fae3029d326d4429351b13`.
- **Paper-näherer Gewinner:** [Checkpoint](optuna_search/results/study_02_paper_adam_e30_p6/trials/trial_003/best_efficientnet_b2.pt) · [Auswahl](optuna_search/results/study_02_paper_adam_e30_p6/selection.json) · [Testmetriken](optuna_search/results/study_02_paper_adam_e30_p6/final_result.json).

## 5. Reproduktion ab Projektstamm (Linux/CUDA)

### Umgebung und Splits

Die Optuna-Studien liefen auf einer **RTX 4080 SUPER** mit Python `3.12.10`, PyTorch `2.11.0+cu128`, torchvision `0.26.0+cu128`, CUDA `12.8` und Optuna `4.9.0`. Die Projektumgebung mit `uv.lock` enthält u. a. NumPy `2.2.6`, pandas `2.3.3`, Pillow `12.3.0` und scikit-learn `1.9.1`. Beim ersten Training müssen die ImageNet-Gewichte erreichbar sein oder bereits im Torch-Cache liegen.

```bash
uv sync --frozen --python 3.12.10
source .venv/bin/activate
python -c 'import torch, torchvision, optuna; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, optuna.__version__, torch.cuda.get_device_name())'
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

Wenn die Split-CSVs noch fehlen, bereite sie mit `python data/prepare_data.py --seed 42 --download` vor. Falls der automatische Kaggle-Download nicht funktioniert, nach [Download-Anleitung](data/DATEN_DOWNLOAD.md) entpacken und `python data/prepare_data.py --seed 42` ausführen. Die gelabelte Eingabe-CSV kann unter `data/raw/train/train.csv` oder `data/raw/train.csv` liegen; die Bilder der verwendeten Aufteilung liegen unter `data/raw/train/images/`.

Vorhandene Splits weiterverwenden und prüfen. Die Neugenerierung aus den aktuellen Rohdaten mit Seed 42 wurde in einem separaten Verzeichnis überprüft: Alle drei CSVs sind bytegleich.

```bash
sha256sum -c <<'EOF'
ede40209ff4fc278c501568e8b14265c493094b853452b04867eaf18b7de0b8d  data/splits/train.csv
6daff53c838d875f8b2d96e076bd3c16b579e42e06940babbaf8ba3817491653  data/splits/val.csv
e185db63d9d1b8f426f29d67a3e1ed8f133b5ae4cfbe2f8d80e53c150810f560  data/splits/test.csv
EOF
```

Bei abweichenden Prüfsummen zuerst den Datensatzstand und die Umgebung prüfen oder die Original-Splits übernehmen. Die verwendete Label-CSV unter `data/raw/train/train.csv` hat SHA-256 `d2f21e7eaca1d94bdc8d1387de0df5dd23d6837f36cd03189feddc7132312934`.

### Ausgangslauf und Ablation wiederholen

In neue Ausgabeordner schreiben, damit die Originale erhalten bleiben:

```bash
ablation=auswertung/results/repro_ablation
python main.py --epochs 20 --batch-size 32 --lr 0.003 --skip-test --output-dir "$ablation/00_baseline"
python main.py --epochs 20 --batch-size 32 --lr 0.003 --amp --skip-test --output-dir "$ablation/01a_amp_control_batch32"
python main.py --epochs 20 --batch-size 128 --lr 0.003 --amp --skip-test --output-dir "$ablation/01b_amp_batch128"
python main.py --epochs 20 --batch-size 128 --lr 0.003 --amp --class-weights --skip-test --output-dir "$ablation/02_class_weights"
python main.py --epochs 20 --batch-size 128 --lr 0.0003 --amp --class-weights --skip-test --output-dir "$ablation/03_lower_lr"
python -m auswertung.compare_experiments --root "$ablation"
```

Für die vorhandenen Testwerte siehe `auswertung/results/ablation/00_baseline/metriken_gesamt.json` und `auswertung/results/ablation/03_lower_lr/metriken_gesamt.json`. Soll die **neue** Ablation getestet werden, zuerst den Gewinner aus `$ablation/comparison.json` ablesen und dessen Verzeichnis an `python -m auswertung.evaluate_checkpoint --run-dir ...` übergeben. Für den historischen Ausgangsvergleich lässt sich `$ablation/00_baseline` separat genauso auswerten.

### A. Ganze Optuna-Suche wiederholen

Für Studie 01 stimmt der Trainingsquellcode im Git-Stand `63d90de3a74d4da7ce0df93a2347ae507a335ea6` mit dem gespeicherten Studien-Snapshot überein. Der folgende Befehl funktioniert mit diesem Stand und mit dem aktuellen Standardprofil:

```bash
python -m optuna_search --device cuda --trials 20 --epochs 30 --patience 6 \
  --seed 42 --num-workers 4 \
  --output-dir optuna_search/results/repro_study_01 --evaluate-best
```

Studie 02 benötigt den Quellstand mit `--profile paper`. Der genaue Trainingscode liegt lokal in `optuna_search/results/study_02_paper_adam_e30_p6/source/optuna_search/search.py` (SHA-256 `9d0a933193a9c23a3387c553197baa33cd646f38a9632a184855cc7de8422e73`). Falls `--profile` in einem älteren Checkout fehlt, diesen Code aus dem Snapshot in eine separate Arbeitskopie des genannten Git-Stands übernehmen.

```bash
python -m optuna_search --profile paper --device cuda --trials 20 --epochs 30 --patience 6 \
  --seed 42 --num-workers 4 \
  --output-dir optuna_search/results/repro_study_02 --evaluate-best
```

`selection.json` nennt den Sieger und seine Epoche; `final_result.json` die Testmetriken. `trials.csv` enthält alle Trial-Parameter, `study_config.json` den Suchraum, die Softwareversionen und Prüfsummen. Optuna speichert den Zwischenstand in `study.sqlite3`. Für eine möglichst identische Suche den Prozess seriell und ohne Unterbrechung laufen lassen: Beim Fortsetzen startet die Zufallsfolge des Samplers mit `Seed + Anzahl angelegter Trials` neu. Hardware-, Treiber- oder Bibliotheksunterschiede können die Ergebnisse trotz gleichem Seed verändern.

### B. Nur die Konfiguration des besten Trials trainieren

Wenn die Hyperparametersuche nicht wiederholt werden soll, trainiert `FixedTrial` genau die Parameter von Trial 008. Derselbe Optuna-Trainer behält das Auswahlkriterium, AMP und den Lernratenverlauf bei. Das ist ein frischer Einzellauf ohne Vergleiche mit anderen Trials; der historische Trial 008 wurde ebenfalls nicht geprunt.

```bash
python - <<'PY'
from pathlib import Path

import optuna
import torch
from optuna_search.search import train_trial

if not torch.cuda.is_available():
    raise SystemExit("CUDA wird für die Reproduktion mit AMP benötigt.")

output = Path("optuna_search/results/repro_trial_008")
output.mkdir(parents=True)  # Bricht ab, falls der Ordner bereits existiert.
trial = optuna.trial.FixedTrial({
    "learning_rate": 0.00016971391568471937,
    "dropout": 0.4,
    "weight_decay": 0.00011134097843203769,
    "batch_size": 32,
    "image_size": 260,
    "use_class_weights": False,
    "label_smoothing": 0.0,
}, number=8)
score = train_trial(trial, output, epochs=30, patience=6, seed=42,
                    num_workers=4, device=torch.device("cuda"))
print(f"Validierungsgenauigkeit: {score:.4%}")
PY

# Nur für den neu trainierten Checkpoint, falls seine Testmetriken benötigt werden:
python -m auswertung.evaluate_checkpoint --run-dir optuna_search/results/repro_trial_008/trials/trial_008
```

Bei bereits vorhandenem Original-Checkpoint genügt für die historischen Metriken das Lesen von `final_result.json`. `evaluate_checkpoint` überschreibt keine vorhandenen Testausgaben. Die Split-CSVs, Rohdaten, Checkpoints, Trial-Ausgaben und XAI-Bilder sind von Git ausgeschlossen und müssen für eine Reproduktion an einem anderen Ort als lokale Dateien vorliegen oder neu erzeugt werden.

## 6. Erklärungen der Vorhersagen (XAI)

Zuerst wurden mit `03_lower_lr` Grad-CAM an `features.8` (7 × 7 Positionen bei 224-Pixel-Eingabe), Grad-CAM an `features.3.1` (28 × 28), LayerCAM an derselben frühen Schicht sowie Vanilla Gradient, SmoothGrad und Integrated Gradients verglichen. Die Beispiele `1010906.jpg` (`cruise`) und `2778079.jpg` (`tanker`) stammen aus dem Validierungssplit. Zum Vergleich der Schichten blieb Grad-CAM als Methode gleich; zum Vergleich von Grad-CAM und LayerCAM wurde dieselbe frühe Schicht verwendet.

```bash
checkpoint=auswertung/results/ablation/03_lower_lr/best_efficientnet_b2.pt
python -m xai --checkpoint "$checkpoint" --image data/raw/train/images/1010906.jpg \
  --target-class cruise --method all --run-name repro_methods_cruise
python -m xai --checkpoint "$checkpoint" --image data/raw/train/images/2778079.jpg \
  --target-class tanker --method all --run-name repro_methods_tanker
```

Die **jüngste Auswertung** verwendete dagegen den Gewinner von **Studie 02** (Trial 003, Epoche 14): dasselbe Cruise-Bild, vorhergesagte und erklärte Klasse `cruise`, Grad-CAM an `features.3.1` mit **28 × 28** Positionen vor dem Hochskalieren. Die Karte zeigt Details an den Schiffen, aber auch Aktivierungen im Wasser und an der Bergkante. Die höhere Auflösung allein belegt keine bessere Erklärung.

```bash
python -m xai --checkpoint optuna_search/results/study_02_paper_adam_e30_p6/trials/trial_003/best_efficientnet_b2.pt \
  --image data/raw/train/images/1010906.jpg --target-class cruise \
  --method gradcam_highres --layer features.3.1 --device cuda \
  --alpha 0.45 --percentile 99 --run-name repro_cruise_study02_28x28
```

Ergebnisdateien: [Original, Heatmap und Overlay](xai/gradcam/results/cruise_study02_trial003_gradcam_28x28_highres/grad_cam.png), [Vorhersage und Metadaten](xai/gradcam/results/cruise_study02_trial003_gradcam_28x28_highres/prediction.json). Bei einem neu trainierten Modell den Pfad zum tatsächlich ausgewählten Checkpoint aus `selection.json` verwenden. Für genau 28 × 28 Positionen an dieser Schicht im gezeigten Vergleich bleibt die Eingabe bei 224 × 224 Pixeln.
