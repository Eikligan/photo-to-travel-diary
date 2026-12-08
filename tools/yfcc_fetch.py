#!/usr/bin/env python3
"""Lädt den YFCC-„summary set": sechs Städte, je ein Nutzer, je ~100 Fotos.

    python tools/yfcc_fetch.py            # nach \/yfcc_summary
    YFCC_OUT=/pfad python tools/yfcc_fetch.py

Grundlage der Messungen in BEFUNDE.md Abschnitt O. Die Bilder landen bewusst
*außerhalb* des Projekts: sie sollen den Lauf nicht überleben.

Die Sammlungen tragen im JSON echte Koordinaten und Aufnahmezeiten — beides bleibt
**außerhalb** der Bilder (Flickr liefert sie ohne EXIF aus). Die Pipeline sieht also
weder Ort noch Zeit; hier steht die Wahrheit, gegen die gemessen wird.

Die Dateinamen tragen die Aufnahmereihenfolge *nicht*: sortiert wird nach der
Foto-ID, also grob nach Upload. Das entspricht dem Messenger-Fall aus K.6.
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import urllib.request

BASE = os.environ.get("YFCC_SUMMARY", "YFCC100M/summary-set (1)")
OUT = os.environ.get("YFCC_OUT", os.path.join("YFCC100M", "summary_images"))
HEADERS = {"User-Agent": "Mozilla/5.0 (research; bachelor thesis dataset fetch)"}


def fetch(job):
    url, target = job
    for candidate in (url, url.replace("http://", "https://")):
        try:
            request = urllib.request.Request(candidate, headers=HEADERS)
            with urllib.request.urlopen(request, timeout=25) as response:
                if response.status != 200:
                    continue
                data = response.read()
            if len(data) < 4000:
                continue
            with open(target, "wb") as handle:
                handle.write(data)
            return True
        except Exception:
            continue
    return False


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    manifest = open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8")
    writer = csv.writer(manifest)
    writer.writerow(["city", "file", "day", "datetaken", "lat", "lon", "title", "tags"])

    for name in sorted(os.listdir(BASE)):
        if not name.endswith(".json"):
            continue
        city = os.path.splitext(name)[0]
        records = json.load(open(os.path.join(BASE, name), encoding="utf-8"))
        records = [r for r in records if r.get("latitude") and r.get("longitude") and r.get("url")]
        # Nach Foto-ID sortieren: das ist grob die Upload-Reihenfolge und *nicht* die
        # Aufnahmereihenfolge — der ehrliche Gegenpart zum Messenger-Fall.
        records.sort(key=lambda r: str(r.get("name") or r.get("url")))
        city_dir = os.path.join(OUT, city.replace(" ", "_"))
        os.makedirs(city_dir, exist_ok=True)
        jobs, meta = [], []
        for index, record in enumerate(records):
            target = os.path.join(city_dir, f"UP{index:04d}.jpg")
            jobs.append((record["url"], target))
            meta.append((target, record))
        with concurrent.futures.ThreadPoolExecutor(10) as pool:
            results = list(pool.map(fetch, jobs))
        live = 0
        for ok, (target, record) in zip(results, meta):
            if not ok:
                continue
            live += 1
            taken = record.get("datetaken", "")
            writer.writerow([
                city, target, taken[:10], taken,
                record["latitude"], record["longitude"],
                (record.get("title") or "")[:80], (record.get("tags") or "")[:120],
            ])
        days = sorted({(r.get("datetaken") or "")[:10] for _, r in meta})
        print(f"{city:12s} {live:4d}/{len(jobs)} geladen, {len(days)} Tage "
              f"({days[0]} .. {days[-1]})", flush=True)
    manifest.close()


if __name__ == "__main__":
    main()
