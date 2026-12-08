#!/usr/bin/env python3
"""Baut aus ``Data/`` einen synthetischen Testdatensatz mit realistischer Reisestruktur.

Hintergrund: die Pipeline setzt auf zeitlich zusammenhängende Aufnahmen (Zeitfenster-
Deduplizierung in Stage 1, Event-Clustering in Stage 2). Der Ausgangsdatensatz
(INRIA-Holidays-artig) besteht dagegen aus ~500 unabhängigen Szenen über viele Jahre.
Dieses Skript kopiert die Bilder und schreibt **nur die Metadaten** neu, sodass ein
Datensatz mit mehreren Reisen, mehreren Tagen pro Reise und mehreren Etappen pro Tag
entsteht.

Regeln der Umdatierung:

* **Bilder mit identischem Original-Aufnahmedatum bleiben zusammen.** Ein solches
  Datum bildet eine unteilbare Einheit (``unit``) und landet immer vollständig auf
  *einem* synthetischen Tag. Bilder ohne lesbares EXIF-Datum werden nach ihrer
  Szenen-ID (Dateinamenpräfix) gruppiert und ebenso behandelt.
* **Mehrere Einheiten dürfen sich einen Tag teilen**, damit ein Tag mehr Material hat
  als der Originaltag. Jede Einheit bekommt dabei ihr eigenes Zeitfenster.
* **Keine zwei Bilder eines Tages haben denselben Zeitstempel.** Zwischen zwei
  Einheiten liegt eine Lücke von ``--unit-gap-minutes`` (Standard 100 min, also mehr
  als das Event-Fenster von Stage 2 → getrennte Etappen), innerhalb einer Einheit
  liegen Szenen ``--scene-gap-minutes`` auseinander und Serienbilder derselben Szene
  nur Sekunden (→ genau die Bursts, die Stage 1 deduplizieren soll).

Zusätzlich werden GPS-Koordinaten gesetzt (eine Stadt pro Reise, leichte Streuung pro
Etappe) und optional degradierte Varianten erzeugt (unscharf/zu dunkel/zu hell), damit
der Qualitätsfilter etwas zu tun hat.

Die Originalbilddaten werden byteweise übernommen (nur das EXIF-Segment wird getauscht),
Schärfe- und Helligkeitswerte bleiben also identisch zum Original. Einzige Ausnahme sind
die absichtlich degradierten Varianten — die müssen neu kodiert werden.

Beispiel:
    python tools/make_test_dataset.py --input Data --output Data_testset --seed 42
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageEnhance, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.exif import build_exif_bytes, read_exif_datetime, write_jpeg_with_exif  # noqa: E402

JPEG_EXTS = {".jpg", ".jpeg"}

# (Stadt, Breite, Länge) — eine Stadt je Reise.
CITIES: List[Tuple[str, float, float]] = [
    ("Lissabon", 38.7223, -9.1393),
    ("Prag", 50.0755, 14.4378),
    ("Neapel", 40.8518, 14.2681),
    ("Bergen", 60.3913, 5.3221),
    ("Sevilla", 37.3891, -5.9845),
    ("Edinburgh", 55.9533, -3.1883),
    ("Split", 43.5081, 16.4402),
    ("Ljubljana", 46.0569, 14.5058),
    ("Porto", 41.1579, -8.6291),
    ("Thessaloniki", 40.6401, 22.9444),
]

VARIANTS = ("blur", "dark", "bright")


@dataclass
class SourceImage:
    path: str
    stem: str
    scene: str  # Szenen-ID (Dateinamenpräfix ohne die letzten beiden Ziffern)
    original_date: str
    original_time: Optional[datetime]


@dataclass
class Unit:
    """Alle Bilder eines identischen Original-Aufnahmedatums — unteilbar."""

    key: str
    scenes: List[List[SourceImage]] = field(default_factory=list)

    @property
    def image_count(self) -> int:
        return sum(len(scene) for scene in self.scenes)


@dataclass
class PlacedImage:
    source: SourceImage
    timestamp: datetime
    trip: int
    day_index: int
    unit_key: str
    scene: str
    burst_index: int
    gps: Tuple[float, float]
    variant: str = "original"


def collect_sources(input_dir: str) -> List[SourceImage]:
    sources: List[SourceImage] = []
    skipped = 0
    for name in sorted(os.listdir(input_dir)):
        path = os.path.join(input_dir, name)
        stem, ext = os.path.splitext(name)
        if not os.path.isfile(path):
            continue
        if ext.lower() not in JPEG_EXTS:
            skipped += 1
            continue
        moment = read_exif_datetime(path)
        # Szenen-ID: INRIA-Holidays kodiert die Szene in den führenden Ziffern,
        # die letzten beiden Ziffern nummerieren die Aufnahmen derselben Szene.
        scene = stem[:-2] if len(stem) > 2 else stem
        sources.append(
            SourceImage(
                path=path,
                stem=stem,
                scene=scene,
                original_date=moment.strftime("%Y-%m-%d") if moment else "",
                original_time=moment,
            )
        )
    if skipped:
        print(f"[hinweis] {skipped} Nicht-JPEG-Dateien übersprungen (EXIF-Splice nur für JPEG).")
    return sources


def build_units(sources: Sequence[SourceImage]) -> List[Unit]:
    """Gruppiert nach Original-Aufnahmedatum; ohne Datum ersatzweise nach Szene."""
    by_key: Dict[str, List[SourceImage]] = defaultdict(list)
    for source in sources:
        key = source.original_date or f"unbekannt:{source.scene}"
        by_key[key].append(source)

    units: List[Unit] = []
    for key in sorted(by_key):
        by_scene: Dict[str, List[SourceImage]] = defaultdict(list)
        for source in by_key[key]:
            by_scene[source.scene].append(source)
        scenes = []
        for scene_key in sorted(by_scene):
            images = sorted(
                by_scene[scene_key], key=lambda s: (s.original_time or datetime.min, s.stem)
            )
            scenes.append(images)
        # Szenen nach ihrer ursprünglichen Uhrzeit ordnen -> Tagesablauf bleibt plausibel
        scenes.sort(key=lambda images: (images[0].original_time or datetime.min, images[0].stem))
        units.append(Unit(key=key, scenes=scenes))
    return units


def unit_duration_seconds(unit: Unit, scene_gap: float, burst_gap: float) -> float:
    photos = unit.image_count
    return (photos - len(unit.scenes)) * burst_gap + max(0, len(unit.scenes) - 1) * scene_gap


def layout_unit(
    unit: Unit,
    start: datetime,
    available_seconds: float,
    scene_gap_seconds: float,
    rng: random.Random,
) -> Tuple[List[Tuple[SourceImage, datetime, str, int]], datetime]:
    """Verteilt die Bilder einer Einheit ab ``start``; Rückgabe inkl. Endzeitpunkt.

    Reicht das Zeitbudget nicht, werden die Szenenabstände gestaucht (Untergrenze:
    ``MIN_SCENE_GAP``), damit die Einheit trotzdem an einem Tag Platz findet.
    """
    MIN_SCENE_GAP = 6 * 60.0
    MIN_BURST_GAP = 12.0
    MAX_BURST_GAP = 75.0

    burst_gap = (MIN_BURST_GAP + MAX_BURST_GAP) / 2
    needed = unit_duration_seconds(unit, scene_gap_seconds, burst_gap)
    scene_gap = scene_gap_seconds
    if needed > available_seconds and len(unit.scenes) > 1:
        slack = available_seconds - (unit.image_count - len(unit.scenes)) * burst_gap
        scene_gap = max(MIN_SCENE_GAP, slack / max(1, len(unit.scenes) - 1))

    placed: List[Tuple[SourceImage, datetime, str, int]] = []
    cursor = start
    for scene_index, scene in enumerate(unit.scenes):
        if scene_index > 0:
            cursor += timedelta(seconds=scene_gap * rng.uniform(0.85, 1.15))
        for burst_index, source in enumerate(scene):
            if burst_index > 0:
                cursor += timedelta(seconds=rng.uniform(MIN_BURST_GAP, MAX_BURST_GAP))
            placed.append((source, cursor, source.scene, burst_index))
    return placed, cursor


def jitter_gps(base: Tuple[float, float], radius_km: float, rng: random.Random) -> Tuple[float, float]:
    """Zufälliger Punkt im Umkreis von ``radius_km`` um ``base``."""
    lat, lon = base
    dlat = rng.uniform(-radius_km, radius_km) / 111.0
    scale = max(0.2, abs(math.cos(math.radians(lat))))
    dlon = rng.uniform(-radius_km, radius_km) / (111.0 * scale)
    return round(lat + dlat, 6), round(lon + dlon, 6)


def plan_dataset(
    units: Sequence[Unit],
    start_date: datetime,
    day_start_hour: int,
    day_end_hour: int,
    unit_gap_minutes: float,
    scene_gap_minutes: float,
    max_units_per_day: int,
    days_per_trip: int,
    trip_gap_days: int,
    rng: random.Random,
) -> List[PlacedImage]:
    """Verteilt alle Einheiten auf Reisen → Tage → Etappen."""
    placed: List[PlacedImage] = []
    unit_gap = unit_gap_minutes * 60.0
    scene_gap = scene_gap_minutes * 60.0

    trip_index = 1
    day_in_trip = 0
    current_date = start_date
    city = CITIES[0]
    day_center = jitter_gps((city[1], city[2]), 3.0, rng)

    cursor: Optional[datetime] = None
    units_today = 0
    day_index_global = 0
    used_timestamps: set = set()

    def open_new_day(new_trip: bool) -> None:
        nonlocal current_date, trip_index, day_in_trip, cursor, units_today
        nonlocal city, day_center, day_index_global, used_timestamps
        if new_trip:
            trip_index += 1
            day_in_trip = 0
            current_date = current_date + timedelta(days=trip_gap_days + rng.randint(0, 10))
            city = CITIES[(trip_index - 1) % len(CITIES)]
        else:
            current_date = current_date + timedelta(days=1)
        day_in_trip += 1
        day_index_global += 1
        day_center = jitter_gps((city[1], city[2]), 3.0, rng)
        cursor = current_date.replace(hour=day_start_hour, minute=rng.randint(0, 45), second=0)
        units_today = 0
        used_timestamps = set()

    # ersten Tag initialisieren
    day_in_trip = 1
    day_index_global = 1
    cursor = current_date.replace(hour=day_start_hour, minute=rng.randint(0, 45), second=0)

    for unit in units:
        day_end = cursor.replace(hour=day_end_hour, minute=0, second=0)  # type: ignore[union-attr]
        start = cursor if units_today == 0 else cursor + timedelta(seconds=unit_gap)  # type: ignore[operator]
        available = (day_end - start).total_seconds()

        if units_today >= max_units_per_day or available <= 60:
            open_new_day(new_trip=day_in_trip >= days_per_trip)
            start = cursor  # type: ignore[assignment]
            day_end = start.replace(hour=day_end_hour, minute=0, second=0)
            available = (day_end - start).total_seconds()

        entries, end = layout_unit(unit, start, available, scene_gap, rng)
        etappe_gps = jitter_gps(day_center, 1.5, rng)

        for source, moment, scene, burst_index in entries:
            stamp = moment.replace(microsecond=0)
            while stamp in used_timestamps:  # Sicherheitsnetz gegen Kollisionen
                stamp += timedelta(seconds=1)
            used_timestamps.add(stamp)
            placed.append(
                PlacedImage(
                    source=source,
                    timestamp=stamp,
                    trip=trip_index,
                    day_index=day_index_global,
                    unit_key=unit.key,
                    scene=scene,
                    burst_index=burst_index,
                    gps=etappe_gps,
                )
            )
        cursor = end
        units_today += 1

    return placed


def add_degraded_variants(
    placed: List[PlacedImage], fraction: float, rng: random.Random
) -> List[PlacedImage]:
    """Erzeugt zusätzliche, absichtlich schlechte Aufnahmen innerhalb derselben Serie."""
    if fraction <= 0:
        return placed
    by_day: Dict[Tuple[int, int], List[PlacedImage]] = defaultdict(list)
    for item in placed:
        by_day[(item.trip, item.day_index)].append(item)
    used: Dict[Tuple[int, int], set] = {
        key: {item.timestamp for item in items} for key, items in by_day.items()
    }

    extra: List[PlacedImage] = []
    for item in placed:
        if rng.random() >= fraction:
            continue
        variant = rng.choice(VARIANTS)
        stamp = item.timestamp + timedelta(seconds=rng.randint(3, 11))
        key = (item.trip, item.day_index)
        while stamp in used[key]:
            stamp += timedelta(seconds=1)
        used[key].add(stamp)
        extra.append(
            PlacedImage(
                source=item.source,
                timestamp=stamp,
                trip=item.trip,
                day_index=item.day_index,
                unit_key=item.unit_key,
                scene=item.scene,
                burst_index=item.burst_index,
                gps=item.gps,
                variant=variant,
            )
        )
    return placed + extra


def degrade_image(path: str, variant: str, rng: random.Random) -> Image.Image:
    with Image.open(path) as img:
        image = img.convert("RGB")
    if variant == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(2.0, 5.0)))
    if variant == "dark":
        return ImageEnhance.Brightness(image).enhance(rng.uniform(0.06, 0.14))
    return ImageEnhance.Brightness(image).enhance(rng.uniform(2.4, 3.4))


def write_dataset(
    placed: Sequence[PlacedImage], output_dir: str, manifest_path: str, rng: random.Random
) -> Dict[str, object]:
    os.makedirs(output_dir, exist_ok=True)
    ordered = sorted(placed, key=lambda item: (item.timestamp, item.source.stem, item.variant))

    rows: List[Dict[str, object]] = []
    seq_per_day: Dict[Tuple[int, int], int] = defaultdict(int)
    for item in ordered:
        key = (item.trip, item.day_index)
        seq_per_day[key] += 1
        suffix = "" if item.variant == "original" else f"-{item.variant}"
        name = (
            f"T{item.trip:02d}_D{item.day_index:02d}_{seq_per_day[key]:04d}"
            f"_{item.source.stem}{suffix}.jpg"
        )
        target = os.path.join(output_dir, name)
        exif_payload = build_exif_bytes(
            item.timestamp,
            gps=item.gps,
            description=f"testset trip={item.trip} day={item.day_index} scene={item.scene}",
        )
        if item.variant == "original":
            write_jpeg_with_exif(item.source.path, target, exif_payload)
        else:
            image = degrade_image(item.source.path, item.variant, rng)
            image.save(target, format="JPEG", quality=92, exif=b"Exif\x00\x00" + exif_payload)

        rows.append(
            {
                "file": name,
                "source_file": os.path.basename(item.source.path),
                "variant": item.variant,
                "trip": item.trip,
                "day_index": item.day_index,
                "date": item.timestamp.strftime("%Y-%m-%d"),
                "timestamp": item.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "unit_key": item.unit_key,
                "scene": item.scene,
                "burst_index": item.burst_index,
                "lat": item.gps[0],
                "lon": item.gps[1],
                "original_date": item.source.original_date,
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    days = {(row["trip"], row["day_index"]) for row in rows}
    return {
        "images": len(rows),
        "originals": sum(1 for row in rows if row["variant"] == "original"),
        "degraded": sum(1 for row in rows if row["variant"] != "original"),
        "trips": len({row["trip"] for row in rows}),
        "days": len(days),
        "first_day": min(row["timestamp"] for row in rows),
        "last_day": max(row["timestamp"] for row in rows),
        "manifest": manifest_path,
        "output_dir": output_dir,
    }


def verify(manifest_path: str) -> List[str]:
    """Prüft die zugesicherten Eigenschaften des Datensatzes."""
    problems: List[str] = []
    with open(manifest_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    by_day_time: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    unit_days: Dict[str, set] = defaultdict(set)
    for row in rows:
        by_day_time[(row["date"], row["timestamp"])].append(row["file"])
        if row["original_date"]:
            unit_days[row["original_date"]].add((row["trip"], row["day_index"]))

    for (date, stamp), files in by_day_time.items():
        if len(files) > 1:
            problems.append(f"Zeitstempel-Kollision am {date} um {stamp}: {files}")
    for original_date, days in unit_days.items():
        if len(days) > 1:
            problems.append(
                f"Bilder vom Originaldatum {original_date} wurden auf {len(days)} Tage verteilt"
            )
    return problems


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Synthetischen Reise-Testdatensatz erzeugen")
    parser.add_argument("--input", default="Data", help="Quellordner mit den Originalbildern")
    parser.add_argument("--output", default="Data_testset", help="Zielordner")
    parser.add_argument("--manifest", default=None, help="CSV-Manifest (Standard: <output>/../manifest)")
    parser.add_argument("--seed", type=int, default=42, help="Zufallssaat (Reproduzierbarkeit)")
    parser.add_argument("--start-date", default="2023-04-14", help="Erster Reisetag (YYYY-MM-DD)")
    parser.add_argument("--days-per-trip", type=int, default=6, help="Tage je Reise")
    parser.add_argument("--trip-gap-days", type=int, default=45, help="Mindestpause zwischen Reisen")
    parser.add_argument("--max-units-per-day", type=int, default=4, help="Max. Etappen pro Tag")
    parser.add_argument("--unit-gap-minutes", type=float, default=100.0, help="Pause zwischen Etappen")
    parser.add_argument("--scene-gap-minutes", type=float, default=14.0, help="Pause zwischen Szenen")
    parser.add_argument("--day-start-hour", type=int, default=8)
    parser.add_argument("--day-end-hour", type=int, default=21)
    parser.add_argument(
        "--degrade-fraction",
        type=float,
        default=0.08,
        help="Anteil zusätzlicher, absichtlich schlechter Aufnahmen (0 = keine)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Nur die ersten N Quellbilder nutzen")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rng = random.Random(args.seed)

    sources = collect_sources(args.input)
    if args.limit:
        sources = sources[: args.limit]
    if not sources:
        raise SystemExit(f"Keine JPEGs in {args.input!r} gefunden.")

    units = build_units(sources)
    placed = plan_dataset(
        units,
        start_date=datetime.strptime(args.start_date, "%Y-%m-%d"),
        day_start_hour=args.day_start_hour,
        day_end_hour=args.day_end_hour,
        unit_gap_minutes=args.unit_gap_minutes,
        scene_gap_minutes=args.scene_gap_minutes,
        max_units_per_day=args.max_units_per_day,
        days_per_trip=args.days_per_trip,
        trip_gap_days=args.trip_gap_days,
        rng=rng,
    )
    placed = add_degraded_variants(placed, args.degrade_fraction, rng)

    manifest_path = args.manifest or os.path.join(args.output, "manifest.csv")
    summary = write_dataset(placed, args.output, manifest_path, rng)

    problems = verify(manifest_path)
    summary["units"] = len(units)
    summary["checks_failed"] = problems

    with open(os.path.join(args.output, "testset_summary.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)

    print(
        f"{summary['images']} Bilder geschrieben ({summary['originals']} Originale, "
        f"{summary['degraded']} degradiert) aus {len(units)} Einheiten\n"
        f"{summary['trips']} Reisen, {summary['days']} Tage, "
        f"{summary['first_day']} bis {summary['last_day']}\n"
        f"Manifest: {manifest_path}"
    )
    if problems:
        print("\nPRÜFUNG FEHLGESCHLAGEN:")
        for problem in problems[:20]:
            print(f"  - {problem}")
        raise SystemExit(1)
    print("Prüfung ok: keine doppelten Zeitstempel, Original-Datumsgruppen nicht getrennt.")


if __name__ == "__main__":
    main()
