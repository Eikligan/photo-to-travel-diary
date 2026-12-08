#!/usr/bin/env python3
"""Kalibriert ``scene_distance`` gegen echte Etappen — der letzte ViT-B/32-Wert.

``DEFAULT_SCENE_DISTANCE = 0.12`` stammt aus derselben Modellära wie die Kapitelschwelle
aus N.5 und war bis hierher der einzige unkalibrierte Schwellwert: es fehlte eine Ground
Truth für *Etappen*. Die YFCC-Sets liefern sie. Jedes Set ist ein Nutzer an **einem** Tag,
die Aufnahmezeiten stehen im Manifest, und der datierte Pfad definiert eine Etappe als
Block ohne Zeitlücke über ``--event-gap-minutes``. Genau diese Blöcke sind die Referenz,
gegen die das inhaltliche Clustering gemessen wird.

    YFCC_RAW=/pfad/zu/yfcc python tools/yfcc_scene_eval.py
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tools._metrics import pairwise_prf as pairwise

from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.cluster import DEFAULT_SCENE_DISTANCE, cluster_embeddings

#: Die Sets aus O.1 (je ein Nutzer an je einem Tag, Spalte ``set``). Erzeugt von
#: ``tools/yfcc_fetch_sets.py``, das nur Sets mit mindestens zwei echten Etappen behält.
#:
#: Die erste Fassung dieser Daten lag im Temp-Verzeichnis und ist mit dessen Leerung
#: verschwunden — die Etappentabelle in O.8 war damit eine Zeitlang nicht nachrechenbar.
#: Deshalb liegt der Ordner jetzt unter ``YFCC100M/`` und wird nicht mehr neu erzeugt.
RAW = os.environ.get("YFCC_RAW", os.path.join("YFCC100M", "scene_sets"))
GAP_MINUTES = 90.0
GRID = (0.08, 0.12, 0.16, 0.20, 0.24, 0.28, 0.32, 0.40, 0.48, 0.56)


def truth_events(times, gap_minutes: float = GAP_MINUTES):
    """Etappen als Blöcke ohne Zeitlücke — dieselbe Regel wie im datierten Pfad."""
    labels, current = [], 0
    for index, stamp in enumerate(times):
        if index and (stamp - times[index - 1]).total_seconds() > gap_minutes * 60:
            current += 1
        labels.append(current)
    return labels


def main() -> None:
    manifest = os.path.join(RAW, "manifest.csv")
    if not os.path.exists(manifest):
        raise SystemExit(
            f"{manifest} fehlt — erst die Sets laden (siehe BEFUNDE.md O.1). Die "
            "Quellmetadaten liegen unter YFCC100M/yfcmmf00m-cities."
        )
    rows = [r for r in csv.DictReader(open(manifest, encoding="utf-8")) if os.path.exists(r["file"])]
    by_set = collections.defaultdict(list)
    for row in rows:
        by_set[(row["city"], row["set"])].append(row)

    encoder = ClipEncoder()
    embeddings = {}
    paths = [r["file"] for r in rows]
    raw, used = encoder.encode_images(paths, batch_size=64, progress=True, normalize=False)
    embeddings.update(zip(used, unit_vectors(raw)))
    print()

    print(f"{len(by_set)} Sets, Referenz: Zeitlücke > {GAP_MINUTES:.0f} min\n")
    print(f"{'Distanz':>8s} | {'Cluster (Md)':>12s} | {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
    print("-" * 50)

    scored = []
    for distance in GRID:
        rounds = []
        for members in by_set.values():
            usable = [r for r in members if r["file"] in embeddings]
            if len(usable) < 20:
                continue
            usable.sort(key=lambda r: r["taken_dt"])
            times = [dt.datetime.strptime(r["taken_dt"], "%Y-%m-%dT%H:%M:%SZ")
                     if "T" in r["taken_dt"] else
                     dt.datetime.strptime(r["taken_dt"], "%Y-%m-%d %H:%M:%S")
                     for r in usable]
            truth = truth_events(times)
            if len(set(truth)) < 2:  # ohne mehrere Etappen ist nichts zu messen
                continue
            matrix = np.stack([embeddings[r["file"]] for r in usable])
            predicted = cluster_embeddings(matrix, distance).tolist()
            rounds.append(pairwise(truth, predicted) + (len(set(predicted)), len(set(truth))))
        if not rounds:
            continue
        array = np.array([r[:3] for r in rounds])
        clusters = statistics.median(r[3] for r in rounds)
        mark = "  <- Default" if abs(distance - DEFAULT_SCENE_DISTANCE) < 1e-9 else ""
        print(f"{distance:8.2f} | {clusters:12.0f} | {array[:,0].mean():6.3f} "
              f"{array[:,1].mean():6.3f} {array[:,2].mean():6.3f}{mark}")
        scored.append((array[:, 2].mean(), distance))
        if abs(distance - GRID[0]) < 1e-9:
            print(f"{'':8s} | (echte Etappen im Median: "
                  f"{statistics.median(r[4] for r in rounds):.0f})")

    if scored:
        best = max(scored)
        print(f"\nBestes F1 bei Distanz {best[1]} (F1 {best[0]:.3f}); "
              f"Default {DEFAULT_SCENE_DISTANCE} liefert "
              f"{dict((d, f) for f, d in scored).get(DEFAULT_SCENE_DISTANCE, float('nan')):.3f}")


if __name__ == "__main__":
    main()
