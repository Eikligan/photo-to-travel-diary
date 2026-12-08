#!/usr/bin/env python3
"""Bewertet die Distanzschwelle des CLIP-Szenen-Clusterings gegen die Ground Truth.

    python tools/eval_cluster.py --data Data_testset

Begründet den Default ``DEFAULT_SCENE_DISTANCE`` in ``pipeline/cluster.py``. Das
Clustering ist der Ersatz für die Etappenbildung, wenn keine Aufnahmezeit vorliegt —
es muss also Bilder derselben Szene zusammenbringen, ohne verschiedene Orte zu
verschmelzen.

Ausgewertet wird **paarweise**: für jedes Bildpaar wird verglichen, ob es laut
Manifest zusammengehört und ob das Clustering es zusammengelegt hat. Das ist
unempfindlich gegen die Zahl der Cluster und direkt als Precision/Recall lesbar.

**Wichtige Einschränkung** (steht auch im Modul-Docstring von ``pipeline/cluster.py``):
gegen die *Etappen* des Testdatensatzes ist diese Auswertung nicht aussagekräftig.
``tools/make_test_dataset.py`` würfelt unabhängige INRIA-Szenen zu synthetischen
Etappen zusammen; die haben per Konstruktion keine gemeinsame Bildsprache. Nur die
Auswertung gegen ``scene`` (``--truth scene``, Default) misst etwas Sinnvolles.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pipeline.clipmodel import ClipEncoder
from pipeline.cluster import agglomerative_average, cosine_distance_matrix
from pipeline.stage1 import iter_images

DEFAULT_THRESHOLDS = [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.24, 0.28, 0.32, 0.40]


def truth_labels(rows: dict, paths: List[str], mode: str) -> np.ndarray:
    """Ground-Truth-Label je Bild: ``scene`` (Motiv) oder ``event`` (synthetische Etappe)."""
    if mode == "scene":
        return np.array([rows[os.path.basename(p)]["scene"] for p in paths])
    return np.array(
        [
            "|".join(
                rows[os.path.basename(p)][key] for key in ("trip", "day_index", "unit_key")
            )
            for p in paths
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default="Data_testset", help="Ordner mit manifest.csv")
    parser.add_argument(
        "--truth",
        choices=["scene", "event"],
        default="scene",
        help="Bezugsgröße; 'event' ist auf dem synthetischen Datensatz nicht aussagekräftig",
    )
    parser.add_argument("--thresholds", type=float, nargs="*", default=DEFAULT_THRESHOLDS)
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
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

    encoder = ClipEncoder(device=args.device)
    matrix, _used = encoder.encode_images(paths, batch_size=64, progress=True)

    truth = truth_labels(rows, paths, args.truth)
    print(f"{len(paths)} Bilder, {len(set(truth))} echte Gruppen ({args.truth})")
    if args.truth == "event":
        print(
            "Hinweis: die Etappen des Testdatensatzes sind synthetisch zusammengewürfelt "
            "und semantisch nicht zusammenhängend — die Zahlen unten sind entsprechend niedrig."
        )

    distances = cosine_distance_matrix(matrix)
    upper = np.triu_indices(len(paths), k=1)
    same_truth = truth[upper[0]] == truth[upper[1]]

    header = f"{'Distanz':>8} {'Cluster':>8} {'Precision':>10} {'Recall':>8} {'F1':>7}"
    print(f"\n{header}\n" + "-" * len(header))
    results = []
    for threshold in args.thresholds:
        labels = agglomerative_average(distances, threshold)
        same_pred = labels[upper[0]] == labels[upper[1]]
        true_positive = int((same_pred & same_truth).sum())
        false_positive = int((same_pred & ~same_truth).sum())
        false_negative = int((~same_pred & same_truth).sum())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 1.0
        recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 1.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        results.append(
            {
                "threshold": threshold,
                "clusters": int(len(set(labels.tolist()))),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )
        print(
            f"{threshold:>8.2f} {results[-1]['clusters']:>8} "
            f"{precision:>10.3f} {recall:>8.3f} {f1:>7.3f}"
        )

    best = max(results, key=lambda row: row["f1"])
    print(f"\nBestes F1 bei Distanz {best['threshold']:.2f} (F1 = {best['f1']:.3f}).")

    if args.csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"CSV geschrieben: {args.csv}")


if __name__ == "__main__":
    main()
