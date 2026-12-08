#!/usr/bin/env python3
"""Lädt echte Mehrtagesreisen aus dem YFCC100M-Städtedatensatz — einmal roh, einmal mit EXIF.

Der Städteteil ist nach (Nutzer, Stadt, Tag) gruppiert, ein einzelnes Set also
eintägig. Mehrere Sets desselben Nutzers an aufeinanderfolgenden Tagen ergeben eine
echte Reise einer Person — genau der Anwendungsfall der Pipeline, mit dem Aufnahmetag
als Ground Truth.

Ausgewählt werden Reisen, deren **Upload-Reihenfolge der Aufnahmereihenfolge folgt**
(Spearman ≥ 0.95). Das ist der günstige Fall aus ``BEFUNDE.md`` O.7; ohne diese
Vorauswahl misst man den Zufallsfall aus O.4.

Es entstehen zwei Ordner:

* ``trips/``      — die Bilder, wie Flickr sie ausliefert: **ohne jedes EXIF**
* ``trips_exif/`` — dieselben Bilder mit der echten Aufnahmezeit im EXIF

Damit lässt sich der Vergleich aus O.5 selbst nachfahren: identisches Bildmaterial,
einmal durch den undatierten und einmal durch den datierten Pfad.

    python tools/yfcc_fetch_trips.py                 # 10 Reisen, ~200 Bilder je Reise
    python tools/yfcc_fetch_trips.py --trips 4 --per-trip 120

**Kein GPS.** Die Städte-CSVs führen keine Koordinaten, nur ``taken_dt``. Wer EXIF *mit*
GPS braucht, nimmt den Summary-Set (``tools/yfcc_fetch.py``) — dessen JSONs haben
Breiten- und Längengrad je Foto.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import glob
import os
import statistics
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.exif import build_exif_bytes, write_jpeg_with_exif

BASE = os.environ.get("YFCC_CITIES", os.path.join("YFCC100M", "yfcmmf00m-cities"))
OUT = os.environ.get("YFCC_TRIPS", "YFCC100M")
CITIES = ("Amsterdam", "Istanbul", "New York", "Paris", "Tokyo", "Venice")
HEADERS = {"User-Agent": "Mozilla/5.0 (research; bachelor thesis dataset fetch)"}


def spearman(left, right) -> float:
    rank_l = {value: index for index, value in enumerate(sorted(left))}
    rank_r = {value: index for index, value in enumerate(sorted(right))}
    x = [rank_l[v] for v in left]
    y = [rank_r[v] for v in right]
    mx, my = statistics.mean(x), statistics.mean(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den = (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5
    return num / den if den else 0.0


def parse_taken(value: str) -> dt.datetime:
    for pattern in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(value, pattern)
        except ValueError:
            continue
    raise ValueError(value)


def find_trips(min_rho: float):
    """Zusammenhängende Reisen (≥ 3 Tage, Lücke ≤ 2 Tage) mit chronologischem Upload."""
    by_user = collections.defaultdict(list)
    for city in CITIES:
        for path in glob.glob(os.path.join(BASE, city, "*.csv")):
            with open(path, encoding="utf-8", errors="replace") as handle:
                rows = [
                    r for r in csv.DictReader(handle, delimiter="\t")
                    if r.get("url_s") and (r.get("taken_dt") or "").strip()
                    and (r.get("upload_dt") or "").strip()
                ]
            if rows:
                by_user[(city, rows[0]["user_s"])].append((rows[0]["taken_dt"][:10], rows))

    found = []
    for (city, user), sets in by_user.items():
        sets.sort(key=lambda item: item[0])
        run = [sets[0]]
        runs = []
        for previous, current in zip(sets, sets[1:]):
            gap = dt.date.fromisoformat(current[0]) - dt.date.fromisoformat(previous[0])
            if gap.days <= 2:
                run.append(current)
            else:
                if len(run) >= 3:
                    runs.append(list(run))
                run = [current]
        if len(run) >= 3:
            runs.append(list(run))
        for candidate in runs:
            rows = [r for _, rs in candidate for r in rs]
            if not 100 <= len(rows) <= 900:
                continue
            rho = spearman([r["upload_dt"] for r in rows], [r["taken_dt"] for r in rows])
            if rho >= min_rho:
                found.append((city, user, candidate, rho, len(rows)))
    return found


def fetch(job) -> bool:
    url, target = job
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=25) as r:
            if r.status != 200:
                return False
            data = r.read()
        if len(data) < 4000:  # Flickrs Platzhalter für gelöschte Bilder
            return False
        with open(target, "wb") as handle:
            handle.write(data)
        return True
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="YFCC-Reisen laden, roh und mit EXIF")
    parser.add_argument("--trips", type=int, default=10, help="Zahl der Reisen")
    parser.add_argument("--per-trip", type=int, default=200, help="Bilder je Reise")
    parser.add_argument("--per-city", type=int, default=2, help="höchstens so viele je Stadt")
    parser.add_argument("--min-rho", type=float, default=0.95,
                        help="Mindest-Spearman zwischen Upload- und Aufnahmereihenfolge")
    args = parser.parse_args()

    if not os.path.isdir(BASE):
        raise SystemExit(f"{BASE} nicht gefunden (YFCC_CITIES setzen).")

    raw_dir = os.path.join(OUT, "trips")
    exif_dir = os.path.join(OUT, "trips_exif")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(exif_dir, exist_ok=True)

    print("Reisen suchen …", flush=True)
    candidates = find_trips(args.min_rho)
    seen = collections.Counter()
    picked = []
    for entry in sorted(candidates, key=lambda c: (-c[3], -c[4])):
        if seen[entry[0]] >= args.per_city or len(picked) >= args.trips:
            continue
        seen[entry[0]] += 1
        picked.append(entry)
    print(f"{len(candidates)} Kandidaten, {len(picked)} ausgewählt\n")

    manifest = open(os.path.join(OUT, "trips_manifest.csv"), "w", newline="", encoding="utf-8")
    writer = csv.writer(manifest)
    writer.writerow(["trip", "city", "user", "rho", "file", "file_exif", "day", "taken_dt"])

    total_raw = total_exif = 0
    for city, user, run, rho, _ in picked:
        per_day = max(1, args.per_trip // len(run))
        rows = []
        for day, entries in run:
            entries = sorted(entries, key=lambda r: (r["upload_dt"], r["id"]))
            if len(entries) > per_day:
                step = len(entries) / per_day
                entries = [entries[int(i * step)] for i in range(per_day)]
            rows += [(day, r) for r in entries]
        # Dateiname trägt die Upload-Reihenfolge über die ganze Reise.
        rows.sort(key=lambda item: (item[1]["upload_dt"], item[1]["id"]))

        trip = f"{city.replace(' ', '_')}_{abs(hash(user)) % 10000:04d}"
        for folder in (raw_dir, exif_dir):
            os.makedirs(os.path.join(folder, trip), exist_ok=True)

        jobs = [
            (r["url_s"], os.path.join(raw_dir, trip, f"UP{i:04d}.jpg"))
            for i, (_, r) in enumerate(rows)
        ]
        with concurrent.futures.ThreadPoolExecutor(10) as pool:
            results = list(pool.map(fetch, jobs))

        stamped = 0
        for ok, (day, row), (_, target) in zip(results, rows, jobs):
            if not ok:
                continue
            total_raw += 1
            name = os.path.basename(target)
            copy = os.path.join(exif_dir, trip, name)
            try:
                write_jpeg_with_exif(
                    target, copy, build_exif_bytes(parse_taken(row["taken_dt"]))
                )
                stamped += 1
            except Exception:  # noqa: BLE001 - defektes JPEG überspringen
                copy = ""
            writer.writerow([trip, city, user, f"{rho:.3f}", target, copy, day, row["taken_dt"]])
        total_exif += stamped
        days = sorted({d for d, _ in rows})
        print(f"  {trip:22s} rho={rho:.3f}  {sum(results):4d}/{len(jobs)} geladen, "
              f"{stamped} mit EXIF, {len(days)} Tage ({days[0]} … {days[-1]})", flush=True)

    manifest.close()
    print(f"\n{total_raw} Bilder in {raw_dir}/ (ohne EXIF)")
    print(f"{total_exif} Bilder in {exif_dir}/ (mit Aufnahmezeit)")
    print(f"Manifest: {os.path.join(OUT, 'trips_manifest.csv')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
