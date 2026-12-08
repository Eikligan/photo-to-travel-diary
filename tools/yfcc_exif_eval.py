#!/usr/bin/env python3
"""Zwei Auswertungen auf dem YFCC-Summary-Set:

1. **Mit Metadaten.** Die echte Aufnahmezeit wird als EXIF in Kopien der Bilder
   geschrieben (New York, Istanbul, Amsterdam, Venedig). Damit läuft dieselbe Sammlung
   einmal durch den datierten und einmal durch den undatierten Pfad — die Ablation aus
   Abschnitt K, aber an fremden Daten.
2. **Gegen die menschliche Auswahl.** ``*_humansummary.mat`` enthält je Stadt 20–38
   Annotatoren mit je 10 gewählten Fotos. Das ist die Ground Truth, die Befund D fehlt.
"""
from __future__ import annotations

import collections
import csv
import datetime as dt
import json
import os
import shutil
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import h5py
import numpy as np

from tools._metrics import pairwise_prf

from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.exif import build_exif_bytes, write_jpeg_with_exif
from pipeline.stage1 import collect_time_signals
from pipeline.stage2 import (
    DEFAULT_MIN_PER_SECTION,
    ImageRecord,
    assign_chapters,
    build_records,
    cluster_events_hybrid,
    select_representatives,
)

SP = os.environ.get('YFCC_OUT', os.path.join('YFCC100M', 'summary_images'))
SUMMARY = os.environ.get("YFCC_SUMMARY", "YFCC100M/summary-set (1)")
DATA = SP
STAMPED = os.path.join(SP, "..", "yfcc_exif")
WITH_EXIF = ("New York", "Istanbul", "Amsterdam", "Venice", "Tokyo")
MAT_NAME = {"New York": "NewYork", "Istanbul": "Istanbul", "Amsterdam": "Amsterdam",
            "Venice": "Venice", "Tokyo": "Tokyo", "Paris": "Paris"}


def human_picks(city: str):
    path = os.path.join(SUMMARY, f"{MAT_NAME[city]}_humansummary.mat")
    if not os.path.exists(path):
        return []
    out = []
    with h5py.File(path, "r") as handle:
        summary = handle["humansummary"]
        for i in range(summary.shape[0]):
            cell = handle[summary[i, 0]]
            picks = []
            for j in range(cell.shape[0]):
                arr = handle[cell[j, 0]][()]
                picks.append("".join(chr(int(c)) for c in np.array(arr).ravel()))
            out.append(picks)
    return out


def original_names(city: str):
    """Die Zuordnung UP####.jpg -> ursprünglicher Dateiname, wie beim Laden erzeugt."""
    records = json.load(open(os.path.join(SUMMARY, f"{city}.json"), encoding="utf-8"))
    records = [r for r in records if r.get("latitude") and r.get("longitude") and r.get("url")]
    records.sort(key=lambda r: str(r.get("name") or r.get("url")))
    return {f"UP{i:04d}.jpg": str(r.get("name") or "") for i, r in enumerate(records)}


def stamp_exif(rows_by_city):
    """Kopien mit echter Aufnahmezeit im EXIF."""
    shutil.rmtree(STAMPED, ignore_errors=True)
    made = {}
    for city in WITH_EXIF:
        target = os.path.join(STAMPED, city.replace(" ", "_"))
        os.makedirs(target, exist_ok=True)
        count = 0
        for row in rows_by_city[city]:
            taken = row["datetaken"]
            try:
                stamp = dt.datetime.strptime(taken, "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            out = os.path.join(target, os.path.basename(row["file"]))
            write_jpeg_with_exif(row["file"], out, build_exif_bytes(stamp))
            count += 1
        made[city] = target
        print(f"  {city:11s} {count} Bilder mit EXIF-Aufnahmezeit")
    return made


def main() -> None:
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"), encoding="utf-8"))
            if os.path.exists(r["file"])]
    by_city = collections.defaultdict(list)
    for row in rows:
        by_city[row["city"]].append(row)

    print("=== EXIF-Kopien schreiben ===")
    stamped = stamp_exif(by_city)

    encoder = ClipEncoder()
    print("\n=== Gruppierung mit und ohne Metadaten ===")
    print(f"{'Sammlung':11s} {'Tage':>5s} | {'ohne EXIF: Abschnitte':>21s} {'Prec':>6s} {'Rec':>6s} "
          f"{'F1':>6s} | {'mit EXIF: Tage':>15s} {'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
    print("-" * 100)

    def score(truth_map, group_map, keys):
        """Dieselbe Metrik wie überall — nur mit Dicts statt Listen als Eingabe."""
        return pairwise_prf([truth_map[k] for k in keys], [group_map[k] for k in keys])

    selection_results = {}
    for city in WITH_EXIF:
        members = by_city[city]
        truth = {os.path.basename(r["file"]): r["day"] for r in members}

        # -- ohne Metadaten (Bilder wie geladen, kein EXIF) --
        paths = sorted(r["file"] for r in members)
        raw, used = encoder.encode_images(paths, batch_size=64, progress=False, normalize=False)
        emb = dict(zip(used, unit_vectors(raw)))
        records = [ImageRecord(path=p, file=os.path.basename(p)) for p in used]
        events = cluster_events_hybrid(records, emb)
        assign_chapters(events, emb)
        group = {os.path.basename(i.path): f"K{e.chapter}" for e in events for i in e.images}
        keys = [k for k in truth if k in group]
        p0, r0, f0 = score(truth, group, keys)
        sections_without = len({group[k] for k in keys})

        # -- mit Metadaten (EXIF-Kopien) --
        spaths = sorted(os.path.join(stamped[city], f) for f in os.listdir(stamped[city]))
        srecords = build_records(
            spaths, {}, dict(zip((os.path.basename(p) for p in spaths), collect_time_signals(spaths)))
        )
        semb = {r.path: emb[os.path.join(os.path.dirname(paths[0]), os.path.basename(r.path))]
                for r in srecords
                if os.path.join(os.path.dirname(paths[0]), os.path.basename(r.path)) in emb}
        srecords = [r for r in srecords if r.path in semb]
        sevents = cluster_events_hybrid(srecords, semb)
        sgroup = {os.path.basename(i.path): (e.day or "?") for e in sevents for i in e.images}
        skeys = [k for k in truth if k in sgroup]
        p1, r1, f1 = score(truth, sgroup, skeys)
        days_found = len({sgroup[k] for k in skeys})

        print(f"{city:11s} {len({truth[k] for k in keys}):5d} | {sections_without:21d} "
              f"{p0:6.3f} {r0:6.3f} {f0:6.3f} | {days_found:15d} {p1:6.3f} {r1:6.3f} {f1:6.3f}")

        # Auswahl für den Vergleich mit den Menschen merken (datierter Pfad)
        for event in sevents:
            select_representatives(event, semb, per_event=3, ratio=0.15, min_per_event=1)
        chosen = [os.path.basename(i.path) for e in sevents for i in e.selected()]
        ranked = sorted(
            ((i.score, os.path.basename(i.path)) for e in sevents for i in e.images),
            reverse=True,
        )
        selection_results[city] = (chosen, [name for _, name in ranked])

    # ---------- Auswahl gegen die menschliche Zusammenfassung ----------
    print("\n=== Bildauswahl gegen die menschliche Zusammenfassung (Budget 10) ===")
    print(f"{'Sammlung':11s} {'Annot.':>6s} {'Mensch↔Mensch':>13s} {'Pipeline':>9s} "
          f"{'Zufall':>7s} {'Konsens-Top10':>13s}")
    print("-" * 68)
    for city in WITH_EXIF:
        annotators = human_picks(city)
        if not annotators:
            continue
        mapping = original_names(city)
        chosen, ranked = selection_results[city]
        top10 = [mapping.get(name, "") for name in ranked[:10]]

        counts = collections.Counter(x for a in annotators for x in a)
        consensus = {name for name, _ in counts.most_common(10)}

        pairs = [len(set(a) & set(b)) for i, a in enumerate(annotators) for b in annotators[i + 1:]]
        human = statistics.mean(pairs) if pairs else float("nan")
        overlap = statistics.mean(len(set(top10) & set(a)) for a in annotators)
        pool = len(mapping)
        chance = 10 * 10 / pool
        print(f"{city:11s} {len(annotators):6d} {human:12.2f} {overlap:9.2f} {chance:7.2f} "
              f"{len(set(top10) & consensus):13d}")


if __name__ == "__main__":
    main()
