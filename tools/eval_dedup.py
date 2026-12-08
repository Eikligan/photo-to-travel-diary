#!/usr/bin/env python3
"""Bewertet die pHash-Schwelle der Duplikaterkennung gegen die Ground Truth des Testdatensatzes.

    python tools/eval_dedup.py --data Data_testset

Hintergrund: die zulässige Schwelle hängt daran, **wie viele** Bilder überhaupt
miteinander verglichen werden. Beim zeitfensterbasierten Verfahren sind es nur die
Aufnahmen derselben Minuten, ein großzügiger Wert ist dort unschädlich. Beim globalen
Vergleich (``--dedup-strategy pairwise``) ist derselbe Wert unbrauchbar:
zwei zufällige 64-Bit-pHashes liegen im Mittel 32 Bit auseinander. Dieses Skript macht
den Zusammenhang messbar und begründet die Defaults in ``pipeline/stage1.py``.

Ground Truth kommt aus ``manifest.csv`` (erzeugt von ``tools/make_test_dataset.py``):

* **Duplikatpaar** = zwei Bilder mit derselben ``source_file``, also Serienbilder oder
  absichtlich degradierte Varianten desselben Originals. Das ist das, was Stage 1
  finden *soll*.
* Zwei Bilder derselben ``scene``, aber verschiedener ``source_file``, sind
  verschiedene Aufnahmen desselben Ortes. Sie zusammenzufassen ist in dieser Anwendung
  vertretbar, deshalb werden sie getrennt ausgewiesen und nicht als harter Fehler
  gezählt — der harte Fehler ist die Verschmelzung über *Szenengrenzen* hinweg.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from pipeline.hashindex import hash_to_int
from pipeline.stage1 import compute_hashes, iter_images

DEFAULT_THRESHOLDS = [0, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 30]


def phash_variants(path: str) -> List[int]:
    """Die vier Rotationsvarianten des pHash als Integer."""
    with Image.open(path) as image:
        return [hash_to_int(h) for h in compute_hashes(image.convert("RGB"), False, False)["phash"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="Data_testset", help="Ordner mit manifest.csv")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--thresholds",
        type=int,
        nargs="*",
        default=DEFAULT_THRESHOLDS,
        help="Zu prüfende Hamming-Distanzen",
    )
    parser.add_argument("--csv", default=None, help="Ergebnis zusätzlich als CSV schreiben")
    args = parser.parse_args()

    manifest_path = os.path.join(args.data, "manifest.csv")
    if not os.path.exists(manifest_path):
        raise SystemExit(
            f"{manifest_path} fehlt. Testdatensatz erzeugen:\n"
            "  python tools/make_test_dataset.py --input Data --output Data_testset --seed 42"
        )
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = {row["file"]: row for row in csv.DictReader(handle)}

    paths = [p for p in iter_images(args.data) if os.path.basename(p) in rows]
    if not paths:
        raise SystemExit(f"Keine Bilder aus manifest.csv in {args.data!r} gefunden.")
    print(f"{len(paths)} Bilder, {len(set(r['scene'] for r in rows.values()))} Szenen")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        variants = np.array(list(pool.map(phash_variants, paths)), dtype=np.uint64)

    source = np.array([rows[os.path.basename(p)]["source_file"] for p in paths])
    scene = np.array([rows[os.path.basename(p)]["scene"] for p in paths])

    # Paarweise Minimaldistanz über alle Rotationskombinationen, blockweise gegen den Speicher.
    count = len(paths)
    distances = np.empty((count, count), dtype=np.int16)
    for start in range(0, count, 128):
        block = variants[start : start + 128]
        distances[start : start + 128] = np.bitwise_count(
            block[:, None, :, None] ^ variants[None, :, None, :]
        ).min(axis=(2, 3))

    upper = np.triu_indices(count, k=1)
    pair_distance = distances[upper]
    same_source = source[upper[0]] == source[upper[1]]
    same_scene = scene[upper[0]] == scene[upper[1]]
    positives = int(same_source.sum())
    print(f"{positives} echte Duplikatpaare (gleiche Quelldatei) von {len(pair_distance)} Paaren\n")

    header = f"{'Schwelle':>9} {'TP':>7} {'FP':>9} {'davon Szene':>12} {'Precision':>10} {'Recall':>8} {'F1':>7}"
    print(header)
    print("-" * len(header))
    results = []
    for threshold in args.thresholds:
        hit = pair_distance <= threshold
        true_positive = int((hit & same_source).sum())
        false_positive = int((hit & ~same_source).sum())
        cross_scene = int((hit & ~same_source & ~same_scene).sum())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
        recall = true_positive / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append(
            {
                "threshold": threshold,
                "tp": true_positive,
                "fp": false_positive,
                "fp_cross_scene": cross_scene,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
        print(
            f"{threshold:>9} {true_positive:>7} {false_positive:>9} {cross_scene:>12} "
            f"{precision:>10.3f} {recall:>8.3f} {f1:>7.3f}"
        )

    best = max(results, key=lambda row: row["f1"])
    print(f"\nBestes F1 bei Schwelle {best['threshold']} (F1 = {best['f1']:.3f}).")
    print(
        "„davon Szene“ zählt nur die Verschmelzungen über Szenengrenzen hinweg — die "
        "eigentlichen Fehler. Die übrigen Falschtreffer sind verschiedene Aufnahmen "
        "desselben Ortes."
    )

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"CSV geschrieben: {args.csv}")


if __name__ == "__main__":
    main()
