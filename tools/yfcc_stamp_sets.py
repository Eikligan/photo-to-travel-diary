#!/usr/bin/env python3
"""Schreibt die echte Aufnahmezeit als EXIF in eine Kopie der Ein-Tag-Sets.

Die von Flickr ausgelieferten JPEGs tragen kein EXIF (``BEFUNDE.md`` O.1) — die Wahrheit
steht nur im Manifest daneben. Für den *undatierten* Pfad ist das der Normalfall und
gewollt. Für den datierten fehlt damit die Eingabe.

Dieses Werkzeug schließt die Lücke, ohne die Rohdaten anzufassen: es liest
``scene_sets/manifest.csv`` und legt unter ``scene_sets_exif/`` dieselben Bilder mit
``DateTimeOriginal`` ab. Damit lässt sich derselbe Vergleich fahren wie in O.5, nur eine
Ebene tiefer — **identisches Bildmaterial, einmal durch die Etappenbildung über
Zeitlücken und einmal über den Bildinhalt**.

Die Originale bleiben ohne EXIF liegen. In place zu stempeln würde den Datensatz für
seinen eigentlichen Zweck unbrauchbar machen: Stage 1 und Stage 2 fänden Zeitstempel und
nähmen den datierten Pfad, und ``yfcc_scene_eval.py`` misst dann nicht mehr, was es
messen soll. Dieselbe Trennung wie ``trips``/``trips_exif``.

**Kein GPS.** Die Städte-CSVs führen keine Koordinaten (nur ``taken_dt``). Wer EXIF mit
Breiten- und Längengrad braucht, nimmt den Summary-Set aus ``tools/yfcc_fetch.py``.

    python tools/yfcc_stamp_sets.py
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.exif import build_exif_bytes, write_jpeg_with_exif

RAW = os.environ.get("YFCC_RAW", os.path.join("YFCC100M", "scene_sets"))
OUT = os.environ.get("YFCC_RAW_EXIF", os.path.join("YFCC100M", "scene_sets_exif"))


def parse_taken(value: str) -> dt.datetime:
    for pattern in ("%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(value, pattern)
        except ValueError:
            continue
    raise ValueError(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", default=os.path.join(RAW, "manifest.csv"))
    args = parser.parse_args()

    if not os.path.exists(args.manifest):
        raise SystemExit(
            f"{args.manifest} fehlt — erst 'python tools/yfcc_fetch_sets.py' laufen lassen."
        )
    with open(args.manifest, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"{args.manifest} ist leer.")

    stamped = skipped = 0
    for row in rows:
        source = row["file"]
        if not os.path.exists(source):
            row["file_exif"] = ""
            skipped += 1
            continue
        # Zielpfad spiegelt die Ordnerstruktur der Rohdaten, damit Stadt und Set
        # ohne Manifest ablesbar bleiben.
        target = os.path.join(OUT, os.path.relpath(source, RAW))
        try:
            write_jpeg_with_exif(
                source, target, build_exif_bytes(parse_taken(row["taken_dt"]))
            )
            row["file_exif"] = target
            stamped += 1
        except Exception as exc:  # noqa: BLE001 - ein defektes JPEG darf den Lauf nicht kippen
            row["file_exif"] = ""
            skipped += 1
            if skipped <= 5:
                print(f"  übersprungen ({os.path.basename(source)}): {exc}")

    fields = [f for f in rows[0] if f != "file_exif"]
    fields.insert(fields.index("file") + 1, "file_exif")
    with open(args.manifest, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    print(f"{stamped} Bilder mit Aufnahmezeit in {OUT}/")
    if skipped:
        print(f"{skipped} übersprungen (fehlend oder kein verwertbares JPEG)")
    print(f"Manifest um Spalte 'file_exif' ergänzt: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
