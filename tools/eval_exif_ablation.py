#!/usr/bin/env python3
"""Ablationsexperiment: was passiert, wenn man einer datierten Sammlung die Zeit nimmt?

Motivation. `real_data_exif` ist der einzige echte Datensatz mit 100 % EXIF und damit
der einzige, für den eine **Ground Truth der Reisetage** vorliegt. Nimmt man dieselben
Bilder und entfernt die Zeitinformation, lässt sich der undatierte Pfad der Pipeline
zum ersten Mal *gegen eine bekannte Wahrheit* messen, statt ihn nur zu beschreiben.
Auf `real_data` ging das nicht — dort ist die Wahrheit unbekannt.

Vier Varianten, weil "EXIF löschen" allein die Zeit **nicht** entfernt:

    A_exif      Original, 100 % EXIF                      Referenz
    B_noexif    EXIF entfernt, Dateiname unverändert      Zeit steckt noch im Namen
    C_neutral   + neutrale Namen, Reihenfolge erhalten    kein Zeitsignal
    D_shuffled  + neutrale Namen, Reihenfolge zufällig    Ablation der Reihenfolge

B ist notwendig, weil `IMG_20250303_130439282.jpg` das Android-Muster in
`pipeline/timestamps.py` trifft und sekundengenau dieselbe Zeit liefert wie das EXIF.
D ist notwendig, weil C die Sendereihenfolge als Signal behält (`--sequence-weight`):
ohne diese Variante ließe sich nicht trennen, was der Bildinhalt trägt und was die
Reihenfolge.

Das EXIF wird mit `exiftool -all=` entfernt, also **ohne Neukodierung** — die
JPEG-Scandaten bleiben Byte für Byte gleich. Sonst änderten sich Schärfe, pHash und
CLIP-Embedding, und der gemessene Unterschied wäre nicht mehr dem fehlenden
Zeitstempel zuzuordnen. Der Aufruf verifiziert das über die dekodierten Pixel.

Aufruf:

    python tools/eval_exif_ablation.py --build --run --analyse --workdir /tmp/ablation

Voraussetzungen: `exiftool` im Pfad, laufender Ollama-Server für `--run`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from typing import Dict, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tools._metrics import pairwise_prf

from pipeline.clipmodel import ClipEncoder
from pipeline.exif import read_exif_datetime
from pipeline.stage1 import iter_images
from pipeline.stage2 import (
    apply_time_policy,
    assign_chapters,
    build_records,
    cluster_events_hybrid,
    read_report_sharpness,
    read_report_time_signals,
)

VARIANTS = ["A_exif", "B_noexif", "C_neutral", "D_shuffled"]
SEED = 42


# ==========================================================================
# Aufbau der Varianten
# ==========================================================================
def pixel_digest(path: str) -> str:
    """SHA-256 der *dekodierten* Pixel — unabhängig von Metadaten im Container."""
    from PIL import Image

    with Image.open(path) as im:
        return hashlib.sha256(im.convert("RGB").tobytes()).hexdigest()


def build(source: str, workdir: str) -> None:
    names = sorted(n for n in os.listdir(source) if n.lower().endswith((".jpg", ".jpeg", ".png")))
    if not names:
        raise SystemExit(f"Keine Bilder in {source!r}")
    print(f"Quelle: {len(names)} Bilder aus {source}")

    dirs = {v: os.path.join(workdir, v) for v in VARIANTS}
    for path in dirs.values():
        shutil.rmtree(path, ignore_errors=True)
        os.makedirs(path)

    for name in names:  # A: unverändert
        shutil.copy2(os.path.join(source, name), os.path.join(dirs["A_exif"], name))
    for name in names:  # B: gleiche Namen, EXIF weg
        shutil.copy2(os.path.join(source, name), os.path.join(dirs["B_noexif"], name))
    subprocess.run(
        ["exiftool", "-all=", "-overwrite_original", "-q", "-q", dirs["B_noexif"]], check=True
    )

    # C/D: `foto_0001.jpg` trifft keines der Muster in pipeline/timestamps.py — der
    # generische Fall dort verlangt eine Jahreszahl `20xx`.
    shuffled = list(names)
    random.Random(SEED).shuffle(shuffled)
    mapping = {"C_neutral": {}, "D_shuffled": {}}
    for variant, order in (("C_neutral", names), ("D_shuffled", shuffled)):
        for index, name in enumerate(order, start=1):
            new = f"foto_{index:04d}.jpg"
            mapping[variant][new] = name
            shutil.copy2(os.path.join(dirs["B_noexif"], name), os.path.join(dirs[variant], new))

    with open(os.path.join(workdir, "mapping.json"), "w", encoding="utf-8") as handle:
        json.dump(mapping, handle, indent=1)

    # -- Verifikation: Pixel unverändert, Zeitsignal wie beabsichtigt --------
    sample = names[:: max(1, len(names) // 25)][:25]
    identical = sum(
        pixel_digest(os.path.join(dirs["A_exif"], n)) == pixel_digest(os.path.join(dirs["B_noexif"], n))
        for n in sample
    )
    print(f"Pixel nach exiftool identisch: {identical}/{len(sample)} (Stichprobe)")
    if identical != len(sample):
        raise SystemExit("exiftool hat die Bilddaten verändert — Vergleich wäre wertlos")

    from pipeline.timestamps import assess_axis, extract_time_signal, summarise

    for variant, path in dirs.items():
        paths = sorted(os.path.join(path, f) for f in os.listdir(path))
        signals = [extract_time_signal(p) for p in paths]
        axis = assess_axis(signals)
        print(
            f"  {variant:<11} {summarise(signals).by_source} "
            f"| Achse nutzbar={axis.usable} Tage={axis.distinct_days}"
        )


def run(workdir: str) -> None:
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    python = os.path.join(repo, ".venv", "bin", "python")
    python = python if os.path.exists(python) else sys.executable
    for variant in VARIANTS:
        print(f"== {variant}")
        log = os.path.join(workdir, f"log_{variant}.txt")
        with open(log, "w", encoding="utf-8") as handle:
            subprocess.run(
                [
                    python, os.path.join(repo, "run_pipeline.py"),
                    "--input", os.path.join(workdir, variant),
                    "--workdir", os.path.join(workdir, f"out_{variant}"),
                ],
                cwd=repo, stdout=handle, stderr=subprocess.STDOUT, check=True,
            )
        for line in open(log, encoding="utf-8"):
            if line.startswith(("[1/3]", "[2/3]", "[3/3]", "[zeit]")):
                print("   " + line.rstrip())


# ==========================================================================
# Auswertung
# ==========================================================================
def pairwise_scores(pred: Sequence, truth: Sequence) -> Dict[str, float]:
    """Paarweise Clustergüte — dieselbe Definition wie tools/eval_cluster.py."""
    precision, recall, f1 = pairwise_prf(truth, pred)
    return {"precision": precision, "recall": recall, "f1": f1}


def purity(pred: Sequence, truth: Sequence) -> float:
    groups: Dict[object, list] = defaultdict(list)
    for p, t in zip(pred, truth):
        groups[p].append(t)
    total = sum(len(v) for v in groups.values())
    return sum(Counter(v).most_common(1)[0][1] for v in groups.values()) / total if total else 0.0


def reconstruct(workdir: str, variant: str, to_original) -> Dict[str, object]:
    """Volle Clusterzuordnung nachbauen — die Stage-2-JSON enthält nur die Auswahl."""
    out = os.path.join(workdir, f"out_{variant}")
    report = os.path.join(out, "stage1_report.csv")
    records = build_records(
        iter_images(os.path.join(out, "filtered_stage1")),
        read_report_sharpness(report),
        read_report_time_signals(report),
    )
    apply_time_policy(records)

    # Dieselbe Reihenfolge wie in run_stage2, damit die Etappenbildung vergleichbar
    # bleibt. Neu kodieren statt einlesen: die Pipeline legt keine Embeddings ab.
    ordered = [r.path for r in records]
    matrix, used = ClipEncoder().encode_images(ordered, batch_size=64, progress=True)
    embeddings = dict(zip(used, matrix))

    events = cluster_events_hybrid(records, embeddings)
    chapters = assign_chapters(events, embeddings)
    rows = [
        {
            "file": os.path.basename(rec.path),
            "path": rec.path,
            "section": ev.day if not ev.undated else f"K{ev.chapter}",
            "original": to_original(variant, os.path.basename(rec.path)),
        }
        for ev in events
        for rec in ev.images
    ]
    return {"rows": rows, "events": len(events), "chapters": chapters, "embeddings": embeddings}


SPECULATIVE = re.compile(
    r"\b(wirkt|vermutlich|scheint|möglicherweise|vielleicht|offenbar|gemütlich|meditativ)\b",
    re.IGNORECASE,
)
PICTURE_TALK = re.compile(
    r"(zu sehen|im Hintergrund|im Vordergrund|rechts|links|die Aufnahme|das Foto|das Bild)",
    re.IGNORECASE,
)


def text_metrics(workdir: str, variant: str) -> Dict[str, int]:
    text = open(os.path.join(workdir, f"out_{variant}", "diary.md"), encoding="utf-8").read()
    body = "\n".join(l for l in text.splitlines() if not l.startswith(("!", "#", ">", "*", "-", "_")))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", body) if len(s.split()) > 2]
    return {
        "words": len(body.split()),
        "sentences": len(sentences),
        "speculative": len(SPECULATIVE.findall(body)),
        "picture_sentences": sum(1 for s in sentences if PICTURE_TALK.search(s)),
        "chapters": len(re.findall(r"^## ", text, re.M)),
    }


def analyse(source: str, workdir: str) -> None:
    truth = {}
    for name in sorted(os.listdir(source)):
        if name.lower().endswith(".jpg"):
            moment = read_exif_datetime(os.path.join(source, name))
            if moment:
                truth[name] = moment
    mapping = json.load(open(os.path.join(workdir, "mapping.json"), encoding="utf-8"))

    def to_original(variant: str, filename: str) -> str:
        return mapping.get(variant, {}).get(filename, filename)

    def true_day(variant: str, filename: str) -> str:
        moment = truth.get(to_original(variant, filename))
        return moment.strftime("%Y-%m-%d") if moment else "?"

    data = {v: reconstruct(workdir, v, to_original) for v in VARIANTS}

    print("\n== 1. Struktur je Lauf " + "=" * 50)
    print(f"{'Variante':<12}{'Bilder':>8}{'Etappen':>9}{'Kapitel':>9}{'gewählt':>9}")
    for v in VARIANTS:
        sel = json.load(
            open(os.path.join(workdir, f"out_{v}", "stage2_selection.json"), encoding="utf-8")
        )
        print(
            f"{v:<12}{len(data[v]['rows']):>8}{data[v]['events']:>9}"
            f"{data[v]['chapters']:>9}{sel['selected_count']:>9}"
        )

    print("\n== 2. Gruppierung gegen den echten EXIF-Tag " + "=" * 30)
    print(f"{'Variante':<12}{'Precision':>11}{'Recall':>9}{'F1':>8}{'Reinheit':>10}{'gemischt':>10}")
    for v in VARIANTS:
        rows = [r for r in data[v]["rows"] if true_day(v, r["file"]) != "?"]
        pred = [r["section"] for r in rows]
        gold = [true_day(v, r["file"]) for r in rows]
        by: Dict[str, Counter] = defaultdict(Counter)
        for r, g in zip(rows, gold):
            by[r["section"]][g] += 1
        mixed = sum(1 for c in by.values() if len(c) > 1)
        sc = pairwise_scores(pred, gold)
        print(
            f"{v:<12}{sc['precision']:>11.3f}{sc['recall']:>9.3f}{sc['f1']:>8.3f}"
            f"{purity(pred, gold):>10.3f}{f'{mixed}/{len(by)}':>10}"
        )

    print("\n== 3. Ist der Bildinhalt tagestrennend? (CLIP) " + "=" * 27)
    rows = data["A_exif"]["rows"]
    emb = data["A_exif"]["embeddings"]
    vecs, days, times = [], [], []
    for r in rows:
        if r["path"] in emb and true_day("A_exif", r["file"]) != "?":
            vecs.append(emb[r["path"]])
            days.append(true_day("A_exif", r["file"]))
            times.append(truth[to_original("A_exif", r["file"])].timestamp())
    M = np.stack(vecs)
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    S = M @ M.T
    day_arr, t_arr = np.array(days), np.array(times)
    iu = np.triu_indices(len(M), k=1)
    same = (day_arr[:, None] == day_arr[None, :])[iu]
    sim = S[iu]
    order = np.argsort(sim)
    ranks = np.empty(len(sim), dtype=float)
    ranks[order] = np.arange(1, len(sim) + 1)
    n_pos, n_neg = int(same.sum()), int((~same).sum())
    auc = (ranks[same].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    np.fill_diagonal(S, -2)
    nn = S.argmax(axis=1)
    print(f"  Kosinus, Paare vom selben Tag   {sim[same].mean():.3f}")
    print(f"  Kosinus, Paare anderer Tage     {sim[~same].mean():.3f}")
    print(f"  AUC 'selber Tag'                {auc:.3f}")
    print(f"  nächster Nachbar selber Tag     {np.mean(day_arr[nn] == day_arr):.1%}")
    print(f"  Median-Zeitabstand zum Nachbarn {np.median(np.abs(t_arr[nn] - t_arr)):.0f} s")

    print("\n== 4. Captions: sieht das Vision-Modell etwas anderes? " + "=" * 19)
    caps = {}
    for v in VARIANTS:
        sel = json.load(
            open(os.path.join(workdir, f"out_{v}", "stage2_selection.json"), encoding="utf-8")
        )
        caps[v] = {
            to_original(v, img["file"]): img.get("caption", "")
            for ev in sel["events"]
            for img in ev["selected"]
        }
    for i, a in enumerate(VARIANTS):
        for b in VARIANTS[i + 1 :]:
            shared = set(caps[a]) & set(caps[b])
            same_n = sum(1 for k in shared if caps[a][k] == caps[b][k])
            print(f"  {a:<11} vs {b:<11} gemeinsam {len(shared):>3}, identisch {same_n:>3}")

    print("\n== 5. Tagebuchtext " + "=" * 55)
    print(f"{'Variante':<12}{'Wörter':>8}{'Sätze':>7}{'spekulativ':>12}{'Bildsprache':>13}{'Kapitel':>9}")
    for v in VARIANTS:
        m = text_metrics(workdir, v)
        print(
            f"{v:<12}{m['words']:>8}{m['sentences']:>7}{m['speculative']:>12}"
            f"{m['picture_sentences']:>13}{m['chapters']:>9}"
        )

    print("\n== 6. Reihenfolge der ausgewählten Bilder " + "=" * 32)
    for v in VARIANTS:
        sel = json.load(
            open(os.path.join(workdir, f"out_{v}", "stage2_selection.json"), encoding="utf-8")
        )
        seq = [
            truth[to_original(v, img["file"])].timestamp()
            for ev in sel["events"]
            for img in ev["selected"]
            if to_original(v, img["file"]) in truth
        ]
        arr = np.array(seq)
        inv = sum(1 for i in range(len(arr)) for j in range(i + 1, len(arr)) if arr[i] > arr[j])
        total = len(arr) * (len(arr) - 1) // 2
        rho = np.corrcoef(np.arange(len(arr)), np.argsort(np.argsort(arr)))[0, 1]
        print(f"  {v:<12} n={len(arr):>3}  Spearman={rho:>6.3f}  Inversionen={inv}/{total} ({inv/total:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", default="real_data_exif", help="Datensatz mit EXIF")
    parser.add_argument("--workdir", default="out/ablation")
    parser.add_argument("--build", action="store_true", help="Varianten erzeugen")
    parser.add_argument("--run", action="store_true", help="Pipeline über alle vier laufen lassen")
    parser.add_argument("--analyse", action="store_true", help="Auswertung")
    args = parser.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    if not (args.build or args.run or args.analyse):
        parser.error("mindestens eines von --build/--run/--analyse angeben")
    if args.build:
        build(args.input, args.workdir)
    if args.run:
        run(args.workdir)
    if args.analyse:
        analyse(args.input, args.workdir)


if __name__ == "__main__":
    main()
