"""Compare saved CNN and VLM predictions and render their errors on a shared test split."""

import argparse
import json
from hashlib import sha256
from html import escape
from os.path import relpath
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote

import pandas as pd

from scripts.paths import CLASSIFICATION, OUTPUT, PROJECT, SPLITS

from auswertung.evaluate import report_metrics
from cnn.config import CLASSES


CNN_RUN = CLASSIFICATION / "optuna_search/results/bereinigt_trial_008/trials/trial_008"
VLM_RUN = PROJECT.parent / "vlm/results/test_bereinigt"
REPORT = OUTPUT / "vergleich_cnn_vlm"
KEYS = ["path", "label_true"]
MODELS = ("CNN", "VLM")


def load_predictions(manifest, cnn_run, vlm_run):
    settings = json.loads((vlm_run / "run_config.json").read_text(encoding="utf-8"))
    if settings["test_sha256"] != sha256(manifest.read_bytes()).hexdigest():
        raise ValueError(f"VLM and report use different test manifests: {manifest}")
    test = pd.read_csv(manifest).rename(columns={"label": "label_true"})[KEYS]
    if test.empty or test["path"].duplicated().any() or not test["label_true"].isin(CLASSES).all():
        raise ValueError(f"Invalid test manifest: {manifest}")
    for model, run in zip(MODELS, (cnn_run, vlm_run), strict=True):
        prediction = pd.read_csv(run / "test_predictions.csv")
        if not prediction["label_pred"].isin(CLASSES).all():
            raise ValueError(f"{model} returned an unknown class")
        position = prediction.set_index("path", verify_integrity=True)
        if len(prediction) != len(test) or set(position.index) != set(test["path"]):
            raise ValueError(f"{model} used a different set of test images")
        ordered = position.loc[test["path"]].reset_index()
        if not ordered[KEYS].equals(test[KEYS]):
            raise ValueError(f"{model} used different reference labels")
        test[model] = ordered["label_pred"]
    return test, settings


def write_metrics(test, folder):
    labels = {label: index for index, label in enumerate(CLASSES)}
    actual = test["label_true"].map(labels).tolist()
    overall, per_class = [], []
    for model in MODELS:
        target = folder / model.lower()
        predicted = test[model].map(labels).tolist()
        metrics = report_metrics(actual, predicted, target)
        overall.append({
            "modell": model, "testbilder": len(test),
            "korrekt": int(test[model].eq(test["label_true"]).sum()),
            **{name: metrics[name] for name in ("accuracy", "precision_macro", "recall_macro", "f1_macro")},
        })
        classes = pd.read_csv(target / "metriken_pro_klasse.csv").drop(columns="specificity_ovr")
        classes.insert(0, "modell", model)
        per_class.append(classes)
    totals = pd.DataFrame(overall)
    by_label = pd.concat(per_class, ignore_index=True)
    totals.to_csv(folder / "metriken_gesamt.csv", index=False)
    by_label.to_csv(folder / "metriken_pro_klasse.csv", index=False)
    return totals, by_label


def preview(row, output):
    source = CLASSIFICATION / row.path
    if not source.is_file():
        raise FileNotFoundError(source)
    url = quote(Path(relpath(source, output)).as_posix(), safe="/")
    filename = escape(source.name)
    badges = []
    for model in MODELS:
        predicted = getattr(row, model)
        correct = predicted == row.label_true
        mark = "richtig" if correct else "falsch"
        badges.append(f'<span class="{mark}">{model}: <strong>{escape(predicted)}</strong> · {mark}</span>')
    return f"""<article>
  <div class="original">Original-Label: <strong>{escape(row.label_true)}</strong> <code>{filename}</code></div>
  <a href="{url}" target="_blank" rel="noopener" aria-label="Originalbild {filename} öffnen">
    <img src="{url}" alt="Testbild {filename}" loading="lazy" decoding="async">
  </a>
  <div class="predictions">{"".join(badges)}</div>
</article>"""


def gallery(errors, model, output):
    groups = []
    for label in CLASSES:
        subset = errors.loc[errors["label_true"] == label]
        if subset.empty:
            continue
        images = "\n".join(preview(row, output) for row in subset.itertuples(index=False))
        opened = " open" if not groups else ""
        groups.append(f"""<details{opened}>
  <summary>{escape(label)} · {len(subset)} Bilder</summary>
  <div class="gallery">{images}</div>
</details>""")
    if not groups:
        groups.append("<p>Keine Fehlklassifikationen.</p>")
    return f"""<section id="{model.lower()}-fehler">
  <h2>{model} falsch klassifiziert · {len(errors)} Bilder</h2>
  {"".join(groups)}
</section>"""


def percent(value):
    return f"{100 * value:.2f} %".replace(".", ",")


def metric_table(metrics, names, percent_columns):
    return metrics.rename(columns=names).to_html(
        index=False, border=0, formatters={names[key]: percent for key in percent_columns},
    )


def write_report(folder, output, test, settings, totals, by_label):
    cnn_wrong = test["CNN"].ne(test["label_true"])
    vlm_wrong = test["VLM"].ne(test["label_true"])
    test.loc[cnn_wrong | vlm_wrong].to_csv(folder / "fehlervergleich.csv", index=False)
    total_table = metric_table(totals, {
        "modell": "Modell", "testbilder": "Testbilder", "korrekt": "Korrekt", "accuracy": "Accuracy",
        "precision_macro": "Precision (Macro)", "recall_macro": "Recall (Macro)", "f1_macro": "F1 (Macro)",
    }, ("accuracy", "precision_macro", "recall_macro", "f1_macro"))
    label_table = metric_table(by_label, {
        "modell": "Modell", "klasse": "Klasse", "support": "Bilder", "accuracy_ovr": "Accuracy (OvR)",
        "precision": "Precision", "recall": "Recall", "f1": "F1",
    }, ("accuracy_ovr", "precision", "recall", "f1"))
    matrices = "\n".join(f"""<figure>
  <figcaption>{model} · <a href="{model.lower()}/konfusionsmatrix.csv">CSV</a></figcaption>
  <a href="{model.lower()}/konfusionsmatrix.png"><img src="{model.lower()}/konfusionsmatrix.png"
    alt="Konfusionsmatrix des {model}"></a>
</figure>""" for model in MODELS)
    intro = f"""<header>
  <h1>Schiffsklassifikation: CNN und VLM im Test</h1>
  <p>Identische Testbilder für beide Modelle: <strong>{len(test)}</strong>.
    CNN: EfficientNet‑B2. VLM: {escape(settings["model"])}.</p>
  <p>Jedes VLM-Testbild wurde einzeln mit dem folgenden Zero-Shot-Prompt bewertet.
    Die Entscheidung ist das bestbewertete Klassenwort (Teacher Forcing).</p>
  <blockquote lang="en">{escape(settings["prompt"])}</blockquote>
  <nav aria-label="Abschnitte">
    <a href="#metriken">Metriken</a>
    <a href="#matrizen">Konfusionsmatrizen</a>
    <a href="#cnn-fehler">CNN falsch ({cnn_wrong.sum()})</a>
    <a href="#vlm-fehler">VLM falsch ({vlm_wrong.sum()})</a>
  </nav>
</header>"""
    body = f"""<main>
  <section id="metriken">
    <h2>Metriken über alle Testbilder</h2>
    {total_table}
    <p>Macro mittelt über die fünf Klassen mit gleichem Gewicht.
      <a href="metriken_gesamt.csv">Gesamtmetriken als CSV</a></p>
    <h3>Metriken pro Klasse</h3>
    {label_table}
    <p>Accuracy pro Klasse bedeutet One-vs-Rest (OvR): korrekte Zuordnungen für diese
      Klasse sowie korrekte Ablehnungen, geteilt durch alle Testbilder.
      <a href="metriken_pro_klasse.csv">Klassenmetriken als CSV</a></p>
  </section>
  <section id="matrizen">
    <h2>Konfusionsmatrizen</h2>
    <p>Zeilen: Original-Label. Spalten: vorhergesagte Klasse.</p>
    <div class="matrices">{matrices}</div>
  </section>
  <section>
    <h2>Fehlklassifikationen im Vergleich</h2>
    <p>Nur CNN falsch: <strong>{(cnn_wrong & ~vlm_wrong).sum()}</strong> ·
      nur VLM falsch: <strong>{(vlm_wrong & ~cnn_wrong).sum()}</strong> ·
      beide falsch: <strong>{(cnn_wrong & vlm_wrong).sum()}</strong>.</p>
    <p>Jede Galerie enthält alle Fehler des jeweiligen Modells; gemeinsame Fehler stehen
      in beiden. Die Originalbilder öffnen per Klick.
      <a href="fehlervergleich.csv">Fehler beider Modelle als CSV</a></p>
  </section>
  {gallery(test.loc[cnn_wrong], "CNN", output)}
  {gallery(test.loc[vlm_wrong], "VLM", output)}
</main>"""
    (folder / "index.html").write_text(f"{HTML_HEADER}\n{intro}\n{body}\n</body>\n</html>\n", encoding="utf-8")


HTML_HEADER = """<!doctype html>
<html lang="de">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CNN und VLM – Testauswertung</title>
  <style>
    :root { font-family: system-ui, sans-serif; color: #172633; background: #f3f6f7; }
    body { max-width: 90rem; margin: auto; padding: 1.5rem; }
    section { margin-top: 2rem; }
    a { color: #175c63; }
    blockquote { margin-left: 0; padding: .5rem 1rem; border-left: .25rem solid #16766f; background: #fff; }
    nav { display: flex; flex-wrap: wrap; gap: .6rem; }
    nav a { border: 1px solid #bfd4d8; background: #fff; padding: .5rem .75rem; border-radius: .4rem; }
    table { display: block; overflow-x: auto; border-collapse: collapse; background: #fff; }
    th, td { padding: .4rem .65rem; border: 1px solid #d5dfe2; white-space: nowrap; }
    td { text-align: right; }
    td:first-child, th { text-align: left; }
    .matrices, .gallery { display: grid; gap: .8rem; }
    .matrices { grid-template-columns: repeat(auto-fit, minmax(min(100%, 28rem), 1fr)); }
    .matrices figure { margin: 0; }
    .matrices img { display: block; width: 100%; }
    .gallery { grid-template-columns: repeat(auto-fill, minmax(min(100%, 18rem), 1fr)); }
    details { margin: .7rem 0; }
    summary { cursor: pointer; font-weight: 600; padding: .4rem 0; }
    article { background: white; border: 1px solid #d5dfe2; border-radius: .55rem; padding: .65rem; }
    .original { margin-bottom: .45rem; }
    .original code { display: block; color: #465d69; }
    .gallery img { display: block; width: 100%; height: 11rem; object-fit: contain; background: #edf2f4; }
    .predictions { display: flex; flex-wrap: wrap; gap: .35rem; margin-top: .5rem; }
    .predictions span { padding: .2rem .4rem; border-radius: .3rem; font-size: .9rem; }
    .richtig { color: #21564c; background: #ddf2eb; }
    .falsch { color: #7d2428; background: #fbe4e6; }
  </style>
</head>
<body>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cnn-run", type=Path, default=CNN_RUN)
    parser.add_argument("--vlm-run", type=Path, default=VLM_RUN)
    parser.add_argument("--test-split", type=Path, default=SPLITS / "test.csv")
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"{output} already exists; choose a new --output directory.")

    test, settings = load_predictions(args.test_split, args.cnn_run, args.vlm_run)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".vergleich-", dir=output.parent) as temp:
        staged = Path(temp)
        totals, by_label = write_metrics(test, staged)
        write_report(staged, output, test, settings, totals, by_label)
        staged.rename(output)
    print(totals.to_string(index=False), flush=True)
    print(f"Report: {output / 'index.html'}")


if __name__ == "__main__":
    main()
