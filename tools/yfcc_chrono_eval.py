#!/usr/bin/env python3
"""Der undatierte Pfad an Reisen mit **chronologischer** Dateireihenfolge.

O.4 hat gezeigt, dass die Kapitelbildung an einer grob chronologischen Reihenfolge hängt
— aber im günstigen Regime lag dort nur *eine* Sammlung (Venedig, Spearman 0,75). Dieses
Werkzeug misst zehn rekonstruierte Reisen, deren Upload-Reihenfolge der Aufnahmezeit
exakt folgt (Spearman 1,000), gegen die echten Aufnahmetage.

    YFCC_CHRONO=/pfad python tools/yfcc_chrono_eval.py
"""
from __future__ import annotations

import collections
import csv
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from tools._metrics import pairwise_prf as pairwise

from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.stage2 import ImageRecord, assign_chapters, cluster_events_hybrid

#: Die Reisen liegen dort, wo ``yfcc_fetch_trips.py`` sie ablegt — nicht mehr im
#: Temp-Verzeichnis. Ein Datensatz, der beim nächsten Neustart verschwindet, lässt sich
#: nicht nachmessen; die Zahlen in O.7 und O.14 hängen an genau diesen Bildern.
DATA = os.environ.get("YFCC_CHRONO", "YFCC100M")


def main() -> None:
    # ``yfcc_fetch_trips.py`` schreibt ``trips_manifest.csv`` neben die Bildordner;
    # ``manifest.csv`` bleibt als Name für ein selbst zusammengestelltes Verzeichnis.
    manifest = os.path.join(DATA, "trips_manifest.csv")
    if not os.path.exists(manifest):
        manifest = os.path.join(DATA, "manifest.csv")
    if not os.path.exists(manifest):
        raise SystemExit(
            f"Kein Manifest in {DATA!r}. Die Reisen erzeugt "
            "``python tools/yfcc_fetch_trips.py`` (braucht Netz)."
        )
    rows = [r for r in csv.DictReader(open(manifest, encoding="utf-8")) if os.path.exists(r["file"])]
    by_trip = collections.defaultdict(list)
    for row in rows:
        by_trip[row["trip"]].append(row)

    encoder = ClipEncoder()
    raw, used = encoder.encode_images([r["file"] for r in rows], batch_size=64,
                                      progress=True, normalize=False)
    emb = dict(zip(used, unit_vectors(raw)))
    print()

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
            if row["file"] in emb:
                embeddings[row["file"]] = emb[row["file"]]
                records.append(ImageRecord(path=row["file"], file=name))
        events = cluster_events_hybrid(records, embeddings)
        count = assign_chapters(events, embeddings)
        chapter = {i.path: e.chapter for e in events for i in e.images}
        truth = {r["file"]: r["day"] for r in order}
        keys = [k for k in truth if k in chapter]
        return (count,) + pairwise([truth[k] for k in keys], [chapter[k] for k in keys])

    print(f"{'Reise':22s} {'n':>4s} {'Tage':>5s} {'Kap':>4s} | {'Prec':>6s} {'Rec':>6s} {'F1':>6s} "
          f"| {'F1 zufällig':>11s}")
    print("-" * 78)
    normal, control = [], []
    for trip in sorted(by_trip):
        members = by_trip[trip]
        days = len({r["day"] for r in members})
        count, prec, rec, f1 = evaluate(members, shuffle=False)
        _, cprec, _, cf1 = evaluate(members, shuffle=True)
        normal.append((prec, rec, f1))
        control.append((cprec, cf1))
        print(f"{trip:22s} {len(members):4d} {days:5d} {count:4d} | {prec:6.3f} {rec:6.3f} "
              f"{f1:6.3f} | {cf1:11.3f}")
    arr, carr = np.array(normal), np.array(control)
    print("-" * 78)
    print(f"{'Mittel':22s} {'':4s} {'':5s} {'':4s} | {arr[:,0].mean():6.3f} {arr[:,1].mean():6.3f} "
          f"{arr[:,2].mean():6.3f} | {carr[:,1].mean():11.3f}")
    print(f"  Precision bei zufälliger Reihenfolge: {carr[:,0].mean():.3f}")


if __name__ == "__main__":
    main()
