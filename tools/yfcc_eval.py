#!/usr/bin/env python3
"""YFCC-„summary set" als unabhängiger Prüfstein — Ort und Tag gegen echte Wahrheit.

    python tools/yfcc_fetch.py && python tools/yfcc_eval.py

Erzeugt die Tabellen aus BEFUNDE.md Abschnitt O.

Fünf Sammlungen, je ein Reisender, je ~100 Fotos über 4–7 Tage. Die Bilder tragen kein
EXIF; Koordinaten und Aufnahmezeit stehen ausschließlich im Manifest. Die Pipeline kann
also strukturell nicht schummeln.
"""
from __future__ import annotations

import collections
import csv
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tools._metrics import pairwise_prf as pairwise

from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.exif import haversine_km
from pipeline.geolocate import (
    CONCENTRATION_RADIUS_KM,
    GeoSettings,
    gallery_probabilities,
    locate,
    place_mask,
)
from pipeline.stage2 import ImageRecord, assign_chapters, cluster_events_hybrid


DATA = os.environ.get("YFCC_OUT", os.path.join("YFCC100M", "summary_images"))
MANIFEST = os.path.join(DATA, "manifest.csv")


def main() -> None:
    rows = [r for r in csv.DictReader(open(MANIFEST, encoding="utf-8")) if os.path.exists(r["file"])]
    by_city = collections.defaultdict(list)
    for row in rows:
        by_city[row["city"]].append(row)
    print(f"{len(rows)} Fotos in {len(by_city)} Sammlungen\n")

    encoder = ClipEncoder()
    paths = [r["file"] for r in rows]
    raw, used = encoder.encode_images(paths, batch_size=64, progress=True, normalize=False)
    unit = unit_vectors(raw)
    index = {path: i for i, path in enumerate(used)}
    print()

    # ---------- 1. GeoCLIP gegen die echten Koordinaten ----------
    print("=== Ortsbestimmung gegen echte Koordinaten ===")
    print(f"{'Sammlung':12s} {'n':>4s} {'Streuung':>9s} {'Fehler':>8s} {'je Bild Md':>11s} "
          f"{'≤50km':>6s} {'Konz.':>6s} {'benannt':>7s}")
    print("-" * 74)
    geo_rows = []
    for city in sorted(by_city):
        members = [r for r in by_city[city] if r["file"] in index]
        idx = [index[r["file"]] for r in members]
        truth = [(float(r["lat"]), float(r["lon"])) for r in members]
        centre = (statistics.median(p[0] for p in truth), statistics.median(p[1] for p in truth))
        spread = statistics.median(haversine_km(p, centre) for p in truth)

        result = locate(encoder, raw[idx], unit[idx], GeoSettings(mode="auto"))
        error = haversine_km(result.regions[0], centre) if result.regions else float("nan")

        # Einzelvorhersage je Ortsbild gegen die *eigene* wahre Koordinate — das
        # schärfste Maß, und dasselbe wie im Modulkopf von geolocate.py.
        mask = place_mask(encoder, unit[idx])
        per_image = []
        if mask.any():
            probabilities, gallery = gallery_probabilities(raw[idx][mask])
            predicted = np.asarray(gallery[probabilities.argmax(axis=1)], dtype=np.float64)
            true_masked = [truth[i] for i in range(len(truth)) if mask[i]]
            per_image = [haversine_km(tuple(p), t) for p, t in zip(predicted, true_masked)]
        median_error = statistics.median(per_image) if per_image else float("nan")
        within = sum(1 for d in per_image if d <= 50.0) / len(per_image) if per_image else 0.0

        geo_rows.append((city, spread, error, median_error, within, result.region_share, result.trusted))
        print(f"{city:12s} {len(members):4d} {spread:8.1f}k {error:7.1f}k {median_error:10.1f}k "
              f"{within:6.0%} {result.region_share:6.0%} {str(result.trusted):>7s}")

    # ---------- 2. Alle Sammlungen gemeinsam ----------
    print("\n=== Alle Sammlungen in einem Topf (L.6) ===")
    allidx = list(range(len(used)))
    mixed = locate(encoder, raw[allidx], unit[allidx], GeoSettings(mode="auto"))
    print(f"  Region {mixed.regions[:1]}, Konzentration {mixed.region_share:.0%}, "
          f"benannt={mixed.trusted}, Kandidaten={len(mixed.candidates)}")

    # ---------- 3. Kapitel gegen echte Aufnahmetage ----------
    print("\n=== Kapitel gegen echte Aufnahmetage (Verfahren wie K.3) ===")

    def evaluate(members, shuffle: bool):
        order = sorted(members, key=lambda r: os.path.basename(r["file"]))
        if shuffle:
            order = list(order)
            random.Random(42).shuffle(order)
            names = [f"RND{i:04d}.jpg" for i in range(len(order))]
        else:
            names = [os.path.basename(r["file"]) for r in order]
        embeddings, records = {}, []
        for row, name in zip(order, names):
            embeddings[row["file"]] = unit[index[row["file"]]]
            records.append(ImageRecord(path=row["file"], file=name))
        events = cluster_events_hybrid(records, embeddings)
        count = assign_chapters(events, embeddings)
        chapter_of = {img.path: e.chapter for e in events for img in e.images}
        truth = {r["file"]: r["day"] for r in order}
        keys = [r["file"] for r in order if r["file"] in chapter_of]
        return (count, len({truth[k] for k in keys})) + pairwise(
            [truth[k] for k in keys], [chapter_of[k] for k in keys]
        )

    print(f"{'Sammlung':12s} {'n':>4s} {'Tage':>5s} {'Kap':>4s} | {'Prec':>6s} {'Rec':>6s} "
          f"{'F1':>6s} | {'F1 zufällig':>11s}")
    print("-" * 70)
    normal, control = [], []
    for city in sorted(by_city):
        members = [r for r in by_city[city] if r["file"] in index]
        count, days, prec, rec, f1 = evaluate(members, shuffle=False)
        _, _, cprec, _, cf1 = evaluate(members, shuffle=True)
        normal.append((prec, rec, f1))
        control.append((cprec, cf1))
        print(f"{city:12s} {len(members):4d} {days:5d} {count:4d} | {prec:6.3f} {rec:6.3f} "
              f"{f1:6.3f} | {cf1:11.3f}")
    arr, carr = np.array(normal), np.array(control)
    print("-" * 70)
    print(f"{'Mittel':12s} {'':4s} {'':5s} {'':4s} | {arr[:,0].mean():6.3f} "
          f"{arr[:,1].mean():6.3f} {arr[:,2].mean():6.3f} | {carr[:,1].mean():11.3f}")
    print(f"  Precision zufällige Reihenfolge: {carr[:,0].mean():.3f}")


if __name__ == "__main__":
    main()
