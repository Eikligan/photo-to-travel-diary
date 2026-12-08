#!/usr/bin/env python3
"""Smoke-Tests für die Pipeline — ohne Netzwerk, ohne pytest lauffähig.

    python tests/test_pipeline.py            # nutzt Data/ (erste 40 Bilder)
    python tests/test_pipeline.py --data Data_testset

Getestet werden die Teile, die ohne Modell auskommen (EXIF, Stage 1, Event-Clustering,
Auswahl-Logik, Stage-3-Rendering). Der CLIP- und der LLM-Pfad werden bewusst
ausgeklammert: beide brauchen Modellgewichte bzw. Netzwerk.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pipeline import exif, stage1, stage2, stage3

FAILURES: list = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok   {message}")
    else:
        print(f"  FAIL {message}")
        FAILURES.append(message)


def make_fixture(source_dir: str, workdir: str, count: int = 40) -> str:
    """Kopiert ein paar Bilder und setzt EXIF-Zeiten/GPS auf eine bekannte Struktur.

    Aufbau: zwei Tage, je zwei Etappen; innerhalb einer Etappe ein Burst aus zwei
    Aufnahmen desselben Motivs (dasselbe Quellbild, 20 s auseinander) — das muss
    Stage 1 als Duplikat erkennen.
    """
    fixture = os.path.join(workdir, "fixture")
    os.makedirs(fixture, exist_ok=True)
    sources = [
        os.path.join(source_dir, name)
        for name in sorted(os.listdir(source_dir))
        if name.lower().endswith((".jpg", ".jpeg"))
    ][:count]
    if len(sources) < 8:
        raise SystemExit(f"Zu wenige Bilder in {source_dir!r} für den Test.")

    base = datetime(2024, 5, 1, 9, 0, 0)
    index = 0
    for day in range(2):
        for etappe in range(2):
            start = base + timedelta(days=day, hours=etappe * 4)
            for shot in range(2):
                source = sources[(day * 2 + etappe) % len(sources)]
                stamp = start + timedelta(seconds=shot * 20)
                payload = exif.build_exif_bytes(stamp, gps=(48.0 + day * 0.01, 11.0 + etappe * 0.01))
                exif.write_jpeg_with_exif(
                    source, os.path.join(fixture, f"img_{index:03d}.jpg"), payload
                )
                index += 1
    return fixture


def test_exif_roundtrip(fixture: str) -> None:
    print("EXIF")
    path = os.path.join(fixture, "img_000.jpg")
    moment = exif.read_exif_datetime(path)
    check(moment == datetime(2024, 5, 1, 9, 0, 0), "DateTimeOriginal wird korrekt gelesen")
    check(
        not hasattr(exif, "read_gps"),
        "GPS wird nicht mehr gelesen — die Ortsbestimmung läuft über GeoCLIP",
    )
    check(
        abs(exif.haversine_km((48.0, 11.0), (48.0, 11.0)) - 0.0) < 1e-9
        and 0.5 < exif.haversine_km((48.0, 11.0), (48.01, 11.0)) < 1.5,
        "haversine_km liefert plausible Distanzen",
    )


def test_stage1(fixture: str, workdir: str) -> str:
    print("Stage 1")
    out_dir = os.path.join(workdir, "filtered")
    report = os.path.join(workdir, "report.csv")
    result = stage1.filter_images(
        input_dir=fixture,
        output_dir=out_dir,
        report_path=report,
        time_window_minutes=5.0,
        workers=4,
        progress=False,
    )
    kept_files = sorted(os.listdir(out_dir))
    check(len(result.rows) == 8, f"jedes Bild landet im Report (8 erwartet, {len(result.rows)})")
    check(len(kept_files) == len(result.kept), "kopierte Dateien == behaltene Bilder")
    check(
        any(row["reason"].startswith("duplicate") for row in result.rows),
        "Bursts innerhalb des Zeitfensters werden als Duplikat erkannt",
    )
    check(len(result.kept) == 4, f"4 Motive überleben (tatsächlich {len(result.kept)})")

    sequential = stage1.filter_images(
        input_dir=fixture, output_dir=None, report_path=None, workers=1, progress=False
    )
    check(
        [row["path"] for row in sequential.rows] == [row["path"] for row in result.rows]
        and [row["status"] for row in sequential.rows] == [row["status"] for row in result.rows],
        "Threading ändert das Ergebnis nicht (deterministisch)",
    )

    sharpness = stage1.read_report_sharpness(report)
    check(len(sharpness) == 8, "Report lässt sich als Schärfe-Tabelle einlesen")
    return report


def test_stage2_clustering(fixture: str, report: str) -> list:
    print("Stage 2 – Clustering & Auswahl")
    paths = stage1.iter_images(fixture)
    records = stage2.build_records(
        paths,
        stage1.read_report_sharpness(report),
        stage1.read_report_time_signals(report),
    )
    check(
        [r.timestamp for r in records] == sorted(r.timestamp for r in records),
        "Records sind chronologisch sortiert",
    )
    events = stage2.cluster_events(records, gap_minutes=90.0)
    check(len(events) == 4, f"4 Etappen erkannt (tatsächlich {len(events)})")
    check(len({e.day for e in events}) == 2, "Etappen verteilen sich auf zwei Tage")

    # Auswahl mit synthetischen Embeddings: zwei klar getrennte Cluster im Event.
    rng = np.random.default_rng(0)
    embeddings = {}
    for event in events:
        for position, image in enumerate(event.images):
            base = np.zeros(8, dtype=np.float32)
            base[position % 2] = 1.0
            vector = base + rng.normal(0, 0.01, 8).astype(np.float32)
            embeddings[image.path] = vector / np.linalg.norm(vector)
    for event in events:
        stage2.select_representatives(event, embeddings, per_event=2, ratio=1.0, min_per_event=1)
    selected = [img for event in events for img in event.selected()]
    check(len(selected) == 8 or len(selected) == len(events) * 2, "pro Etappe werden Bilder gewählt")
    check(all(img.score > 0 for img in selected), "Scores werden gesetzt")

    for image in selected:
        image.caption = "Testmotiv"
        image.tags = ["test"]
    return events


def test_stage3(events: list, workdir: str, fixture: str) -> None:
    print("Stage 3 – Narrativ")
    selection = {
        "image_count": 8,
        "selected_count": sum(len(e.selected()) for e in events),
        "event_count": len(events),
        "days": sorted({e.day for e in events}),
        "events": [e.to_json() for e in events],
    }
    selection_path = os.path.join(workdir, "selection.json")
    with open(selection_path, "w", encoding="utf-8") as handle:
        json.dump(selection, handle)

    markdown_path = os.path.join(workdir, "diary.md")
    html_path = os.path.join(workdir, "diary.html")
    result = stage3.run_stage3(
        selection_path=selection_path,
        output_markdown=markdown_path,
        output_html=html_path,
        backend="offline",
        title="Testtagebuch",
        progress=False,
    )
    text = open(markdown_path, encoding="utf-8").read()
    check(result["days"] == 2, "zwei Tage im Tagebuch")
    check(result["trips"] == 1, "aufeinanderfolgende Tage bilden eine Reise")
    check("Testtagebuch" in text and "Testmotiv" in text, "Titel und Captions stehen im Markdown")
    check(os.path.getsize(html_path) > 200, "HTML-Ausgabe wird geschrieben")

    # -- Bilder werden eingebettet, nicht verlinkt ------------------------
    # Regression: die Oberfläche legt die Bilder in ein Sitzungsverzeichnis, das beim
    # Beenden gelöscht wird. Eine heruntergeladene diary.html mit relativen Pfaden
    # zeigte deshalb dauerhaft nichts — die Bedingung war für niemanden erfüllbar.
    embedded_path = os.path.join(workdir, "diary_embedded.html")
    stage3.run_stage3(
        selection_path=selection_path,
        output_markdown=os.path.join(workdir, "diary_embedded.md"),
        output_html=embedded_path,
        backend="offline",
        title="Testtagebuch",
        image_dir=fixture,
        progress=False,
    )
    page = open(embedded_path, encoding="utf-8").read()
    sources = re.findall(r'<img src="([^"]*)', page)
    check(len(sources) > 0, f"die Galerie enthält Bilder ({len(sources)})")
    check(
        all(src.startswith("data:image/jpeg;base64,") for src in sources),
        "jedes Bild steckt als data:-URI in der Datei, keins ist verlinkt",
    )
    check("@media print" in page, "die Seite bringt ein Druck-Stylesheet für den PDF-Weg mit")

    # Der ausdrückliche Gegenfall bleibt erreichbar (CLI, wo das Workdir stehen bleibt).
    linked_path = os.path.join(workdir, "diary_linked.html")
    stage3.run_stage3(
        selection_path=selection_path,
        output_markdown=os.path.join(workdir, "diary_linked.md"),
        output_html=linked_path,
        backend="offline",
        title="Testtagebuch",
        image_dir=fixture,
        embed_images=False,
        progress=False,
    )
    linked = re.findall(r'<img src="([^"]*)', open(linked_path, encoding="utf-8").read())
    check(
        linked and not any(src.startswith("data:") for src in linked),
        "mit embed_images=False bleiben es relative Pfade",
    )

    days = [
        stage3.Day(date="2024-05-01"),
        stage3.Day(date="2024-05-02"),
        stage3.Day(date="2024-08-10"),
    ]
    for day in days:
        day.events = [
            {
                "day": day.date,
                "start": f"{day.date}T09:00:00",
                "end": f"{day.date}T10:00:00",
                "image_count": 1,
                "selected": [],
            }
        ]
    trips = stage3.group_trips(days, trip_gap_days=2.0)
    check(len(trips) == 2, "eine Lücke von Monaten trennt zwei Reisen")


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-Tests der Pipeline")
    parser.add_argument("--data", default="Data", help="Ordner mit Ausgangsbildern")
    parser.add_argument("--keep", action="store_true", help="Temporäres Verzeichnis behalten")
    args = parser.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(f"Testdaten fehlen: {args.data!r}")

    workdir = tempfile.mkdtemp(prefix="pipeline-tests-")
    try:
        fixture = make_fixture(args.data, workdir)
        test_exif_roundtrip(fixture)
        report = test_stage1(fixture, workdir)
        events = test_stage2_clustering(fixture, report)
        test_stage3(events, workdir, fixture)
    finally:
        if args.keep:
            print(f"\nArbeitsverzeichnis: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} Test(s) fehlgeschlagen:")
        for failure in FAILURES:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("Alle Tests bestanden.")


if __name__ == "__main__":
    main()
