#!/usr/bin/env python3
"""Lädt die YFCC-Ein-Tag-Sets — die Ground Truth für *Etappen* aus ``BEFUNDE.md`` O.8.

Der Städteteil des Datensatzes ist nach (Nutzer, Stadt, Tag) gruppiert: eine CSV ist
**ein Nutzer an einem Tag**. Damit trägt ein Set keine Tagesstruktur — aber es trägt
Aufnahmezeiten, und der datierte Pfad definiert eine Etappe als Block ohne Zeitlücke
über ``--event-gap-minutes``. Genau diese Blöcke sind die Referenz, gegen die
``tools/yfcc_scene_eval.py`` das inhaltliche Clustering misst.

Abgegrenzt gegen die beiden anderen Abrufwerkzeuge:

* ``yfcc_fetch.py``       — Summary-Set, sechs Reisende über mehrere Tage, **mit** GPS
* ``yfcc_fetch_trips.py`` — Mehrtagesreisen, Ground Truth ist der *Tag*
* dieses hier            — Ein-Tag-Sets, Ground Truth ist die *Etappe*

Ausgewählt werden nur Sets, an denen sich überhaupt etwas messen lässt: genug Fotos und
eine Zeitspanne, die mehr als einen Block zulässt. Sets ohne innere Zeitlücke sind für
die Frage wertlos — bei einer einzigen echten Etappe ist jede Vorhersage trivial.

**Der Ordner bleibt liegen.** Die Vorgängerfassung dieser Daten lag im
Temp-Verzeichnis und ist mit dessen Leerung verschwunden; die Etappentabelle in O.8 war
damit nicht mehr nachrechenbar. Deshalb schreibt dieses Werkzeug nach ``YFCC100M/``.

    python tools/yfcc_fetch_sets.py                      # 25 Sets je Stadt
    python tools/yfcc_fetch_sets.py --per-city 40 --per-set 100
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import datetime as dt
import glob
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = os.environ.get("YFCC_CITIES", os.path.join("YFCC100M", "yfcmmf00m-cities"))
OUT = os.environ.get("YFCC_RAW", os.path.join("YFCC100M", "scene_sets"))
CITIES = ("Amsterdam", "Istanbul", "New York", "Paris", "Tokyo", "Venice")
HEADERS = {"User-Agent": "Mozilla/5.0 (research; bachelor thesis dataset fetch)"}

#: Dieselbe Lücke, mit der ``yfcc_scene_eval`` die echten Etappen bildet. Hier nur zur
#: *Auswahl* der Sets benutzt — gemessen wird dort, über mehrere Definitionen.
GAP_MINUTES = 90.0


def parse_taken(value: str) -> dt.datetime:
    for pattern in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(value, pattern)
        except ValueError:
            continue
    raise ValueError(value)


def event_count(times, gap_minutes: float = GAP_MINUTES) -> int:
    """Zahl der Blöcke ohne Zeitlücke — die Regel des datierten Pfades."""
    blocks = 1
    for previous, current in zip(times, times[1:]):
        if (current - previous).total_seconds() > gap_minutes * 60:
            blocks += 1
    return blocks


def candidate_sets(min_rows: int):
    """Sets mit genug Fotos und mindestens zwei echten Etappen, je Stadt sortiert."""
    found = collections.defaultdict(list)
    for city in CITIES:
        for path in sorted(glob.glob(os.path.join(BASE, city, "*.csv"))):
            with open(path, encoding="utf-8", errors="replace") as handle:
                rows = [
                    r for r in csv.DictReader(handle, delimiter="\t")
                    if r.get("url_s") and (r.get("taken_dt") or "").strip()
                ]
            if len(rows) < min_rows:
                continue
            try:
                rows.sort(key=lambda r: parse_taken(r["taken_dt"]))
                times = [parse_taken(r["taken_dt"]) for r in rows]
            except ValueError:
                continue  # defekte Zeitangabe — das Set trägt keine Referenz
            blocks = event_count(times)
            if blocks < 2:
                continue  # eine einzige Etappe: nichts zu unterscheiden
            found[city].append((os.path.splitext(os.path.basename(path))[0], rows, blocks))
    # Viele Etappen zuerst — die Sets, an denen sich das Verfahren am ehesten blamiert.
    for city in found:
        found[city].sort(key=lambda item: (-item[2], -len(item[1])))
    return found


def fetch(job) -> bool:
    url, target = job
    try:
        request = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(request, timeout=25) as response:
            if response.status != 200:
                return False
            data = response.read()
        if len(data) < 4000:  # Flickrs Platzhalter für gelöschte Bilder
            return False
        with open(target, "wb") as handle:
            handle.write(data)
        return True
    except Exception:  # noqa: BLE001 - ein toter Link darf den Lauf nicht abbrechen
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--per-city", type=int, default=25, help="Sets je Stadt")
    parser.add_argument("--per-set", type=int, default=80, help="höchstens so viele Fotos je Set")
    parser.add_argument("--min-rows", type=int, default=40,
                        help="Mindestzahl Fotos, bevor ein Set überhaupt in Frage kommt")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    if not os.path.isdir(BASE):
        raise SystemExit(f"{BASE} nicht gefunden (YFCC_CITIES setzen).")
    os.makedirs(OUT, exist_ok=True)

    print("Sets suchen …", flush=True)
    pools = candidate_sets(args.min_rows)
    print(f"{sum(len(v) for v in pools.values())} brauchbare Sets "
          f"({', '.join(f'{c}: {len(pools[c])}' for c in CITIES if c in pools)})\n")

    handle = open(os.path.join(OUT, "manifest.csv"), "w", newline="", encoding="utf-8")
    writer = csv.writer(handle)
    writer.writerow(["city", "set", "user", "file", "day", "taken_dt", "echte_etappen"])

    total = 0
    for city in CITIES:
        for name, rows, blocks in pools.get(city, [])[: args.per_city]:
            if len(rows) > args.per_set:  # gleichmäßig ausdünnen, Zeitstruktur erhalten
                step = len(rows) / args.per_set
                rows = [rows[int(i * step)] for i in range(args.per_set)]
            folder = os.path.join(OUT, city.replace(" ", "_"), name)
            os.makedirs(folder, exist_ok=True)
            jobs = [
                (r["url_s"], os.path.join(folder, f"S{i:04d}.jpg"))
                for i, r in enumerate(rows)
            ]
            with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
                results = list(pool.map(fetch, jobs))
            for ok, row, (_, target) in zip(results, rows, jobs):
                if not ok:
                    continue
                total += 1
                writer.writerow([city, name, row.get("user_s", ""), target,
                                 row["taken_dt"][:10], row["taken_dt"], blocks])
            handle.flush()
            print(f"  {city:<11} {name:<26} {sum(results):3d}/{len(jobs):3d} geladen, "
                  f"{blocks} echte Etappen", flush=True)

    handle.close()
    print(f"\n{total} Bilder in {OUT}/")
    print(f"Manifest: {os.path.join(OUT, 'manifest.csv')}")
    print("Auswertung: python tools/yfcc_scene_eval.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
