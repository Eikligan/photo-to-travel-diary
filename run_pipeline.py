#!/usr/bin/env python3
"""Führt Stage 1 → 2 → 3 in einem Aufruf aus.

Beispiel (lokales Modell auf der eigenen GPU, Default):
    ollama serve &
    python run_pipeline.py --input Data_testset --workdir out

Beispiel (ganz ohne LLM, deterministisch — für Tests und Vergleichsmessungen):
    python run_pipeline.py --input Data_testset --workdir out --backend offline
"""

from __future__ import annotations

import argparse
import os
import time
import tempfile
import shutil
import atexit

from pipeline import stage1
from pipeline import faces as facemod
from pipeline.cluster import DEFAULT_CHAPTER_DISTANCE, DEFAULT_SEQUENCE_WEIGHT
from pipeline.geolocate import DEFAULT_RADIUS_KM, GeoSettings
from pipeline.landmarks import settings_from_args
from pipeline.localllm import DEFAULT_TEXT_MODEL, DEFAULT_VISION_MODEL
from pipeline.stage2 import (
    DEFAULT_MIN_CHAPTER_IMAGES,
    DEFAULT_MIN_PER_SECTION,
    confirm_on_tty,
)
from pipeline.stage1 import filter_images
from pipeline.stage2 import run_stage2
from pipeline.stage3 import run_stage3


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gesamte Pipeline (Stage 1–3)")
    parser.add_argument("--input", default="Data", help="Eingabeordner mit Fotos")
    parser.add_argument("--output", default=None, help="Ausgabeordner für Markdown/HTML")
    parser.add_argument("--workdir", default=None, help="Ordner für alle Zwischen-/Endergebnisse")
    parser.add_argument(
        "--backend",
        choices=["local", "offline"],
        default="local",
        help=(
            "Backend für Captions (Stage 2) und Fließtext (Stage 3): "
            "local = eigenes Modell via Ollama (Default), offline = ohne LLM"
        ),
    )
    parser.add_argument(
        "--vision-model", default=None, help=f"Default lokal: {DEFAULT_VISION_MODEL}"
    )
    parser.add_argument("--text-model", default=None, help=f"Default lokal: {DEFAULT_TEXT_MODEL}")
    parser.add_argument(
        "--llm-url", default=None, help="Basis-URL des lokalen Servers (Default http://localhost:11434)"
    )
    parser.add_argument("--title", default="Reisetagebuch")
    parser.add_argument("--workers", type=int, default=min(8, (os.cpu_count() or 4)))
    parser.add_argument("--per-event", type=int, default=3)
    parser.add_argument(
        "--min-per-section",
        type=int,
        default=DEFAULT_MIN_PER_SECTION,
        help=f"Min. Bilder je Tagebuchabschnitt (Tag/Kapitel); Default {DEFAULT_MIN_PER_SECTION}",
    )
    parser.add_argument("--max-total", type=int, default=None, help="Obergrenze ausgewählter Bilder")
    parser.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Rückfrage bei einer Sammlung ohne Aufnahmezeiten überspringen "
            "(die Warnung erscheint weiterhin)"
        ),
    )
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")

    group = parser.add_argument_group("Zeit & Gruppierung")
    group.add_argument(
        "--dedup-strategy",
        choices=stage1.DEDUP_STRATEGIES,
        default="auto",
        help="Kandidatensuche für Duplikate (siehe stage1_filter.py --help)",
    )
    group.add_argument(
        "--chapter-distance",
        type=float,
        default=DEFAULT_CHAPTER_DISTANCE,
        help=(
            "Grobheit der Kapitel, wenn die Sammlung keine Aufnahmezeiten hat "
            f"(Default {DEFAULT_CHAPTER_DISTANCE}; größer = weniger, breitere Kapitel)"
        ),
    )

    group.add_argument(
        "--sequence-weight",
        type=float,
        default=DEFAULT_SEQUENCE_WEIGHT,
        help=(
            "Wie stark die Teilungsreihenfolge die Kapitel trennt "
            f"(Default {DEFAULT_SEQUENCE_WEIGHT}; 0 = nur Bildähnlichkeit)"
        ),
    )
    group.add_argument(
        "--min-chapter-images",
        type=int,
        default=DEFAULT_MIN_CHAPTER_IMAGES,
        help=(
            f"Kapitel unter dieser Bildzahl an den Nachbarn anhängen (Default "
            f"{DEFAULT_MIN_CHAPTER_IMAGES}; 1 = nicht zusammenfassen)"
        ),
    )

    group = parser.add_argument_group("Wahrzeichen (optional)")
    group.add_argument(
        "--landmark",
        action="append",
        default=None,
        metavar="NAME",
        help="Wahrzeichen, das in der Sammlung vorkommen kann (mehrfach angebbar)",
    )
    group.add_argument(
        "--landmarks-file",
        default=None,
        help="Textdatei mit einem Wahrzeichen je Zeile (# = Kommentar)",
    )
    group.add_argument(
        "--geo",
        choices=["auto", "on", "off"],
        default="off",
        nargs="?",
        const="on",
        help=(
            "Kandidaten selbst bestimmen: GeoCLIP schätzt die Region, der Gazetteer "
            "liefert die Wahrzeichen im Umkreis (siehe pipeline/geolocate.py). Setzt "
            "EINE Reise bzw. EIN Land je Sammlung voraus."
        ),
    )
    group.add_argument(
        "--geo-radius",
        type=float,
        default=DEFAULT_RADIUS_KM,
        help=f"Umkreis um die geschätzte Region in km (Default {DEFAULT_RADIUS_KM})",
    )

    group = parser.add_argument_group("Gesichtserkennung (optional)")
    group.add_argument(
        "--face_dir",
        action = "append",
        default=None,
        help="Ordner mit Gesichtern für die Gesichtserkennung (mehrfaches --face_dir möglich für mehrere Personen)",
    )

    group = parser.add_argument_group("Schreibstil")
    group.add_argument("--style-file", default=None, help="Textdatei mit einer Stilprobe")
    group.add_argument(
        "--no-style", action="store_true", help="Stilprobe für diesen Lauf ignorieren"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.workdir:
        workdir = args.workdir
    else:
        workdir = tempfile.mkdtemp(prefix="pipeline_")
        atexit.register(shutil.rmtree, workdir, ignore_errors=True)
    os.makedirs(workdir, exist_ok=True)

    filtered_dir = os.path.join(workdir, "filtered_stage1")
    report_path = os.path.join(workdir, "stage1_report.csv")
    selected_dir = os.path.join(workdir, "selected_stage2")
    selection_json = os.path.join(workdir, "stage2_selection.json")
    diary_md = os.path.join(workdir, "diary.md") if not args.output else os.path.join(args.output, "diary.md")
    diary_html = os.path.join(workdir, "diary.html") if not args.output else os.path.join(args.output, "diary.html")

    # --- Stilprobe -------------------------------------------------------
    # Personen gibt es auf der Kommandozeile bewusst nicht: das Anlernen braucht
    # Bildauswahl und Sichtprüfung und läuft deshalb nur in der Oberfläche. Da
    # biometrische Daten nirgends gespeichert werden, gäbe es für die CLI ohnehin
    # nichts zu laden — ``--faces`` konnte hier nie etwas bewirken und ist entfernt.
    style_sample = ""
    if args.style_file and not args.no_style:
        with open(args.style_file, encoding="utf-8") as handle:
            style_sample = handle.read()
    if style_sample:
        print(f"[stil] Stilprobe aktiv ({len(style_sample.split())} Wörter)")

    started = time.perf_counter()
    result = filter_images(
        input_dir=args.input,
        output_dir=filtered_dir,
        report_path=report_path,
        workers=args.workers,
        dedup_strategy=args.dedup_strategy,
    )
    print(
        f"[1/3] Stage 1: {len(result.kept)} von {sum(result.counts.values())} Bildern behalten "
        f"— Zeitsignal {result.coverage.by_source}, Suche: {result.strategy} "
        f"({time.perf_counter() - started:.1f}s)"
    )

    started = time.perf_counter()
    selection = run_stage2(
        input_dir=filtered_dir,
        output_json=selection_json,
        output_dir=selected_dir,
        stage1_report=report_path if os.path.exists(report_path) else None,
        per_event=args.per_event,
        min_per_section=args.min_per_section,
        confirm=None if args.yes else confirm_on_tty,
        max_total=args.max_total,
        caption_backend=args.backend,
        model=args.vision_model,
        llm_url=args.llm_url,
        device=args.device,
        chapter_distance=args.chapter_distance,
        sequence_weight=args.sequence_weight,
        min_chapter_images=args.min_chapter_images,
        style_sample=style_sample,
        geo=GeoSettings(
            mode=args.geo,
            radius_km=args.geo_radius,
        ),
        landmarks=settings_from_args(
            landmarks=args.landmark,
            landmarks_file=args.landmarks_file,
        ),
        faces=facemod.settings_from_paths(args.face_dir) if args.face_dir else None,

    )
    print(
        f"[2/3] Stage 2: {selection['selected_count']} Bilder aus {selection['event_count']} Events "
        f"({time.perf_counter() - started:.1f}s)"
    )
    if selection.get("undated_event_count"):
        print(
            f"      {selection['inferred_time_count']} Bilder semantisch zugeordnet, "
            f"{selection['undated_event_count']} Etappen ohne Datum "
            f"in {selection.get('chapter_count', 0)} Kapiteln"
        )
    face_info = selection.get("faces") or {}
    if face_info.get("enabled"):
        print(
            f"      Gesichter: {face_info['faces_detected']} erkannt, "
            f"{face_info['images_with_known_people']} Bilder mit bekannten Personen "
            f"{face_info['per_person']}"
        )

    started = time.perf_counter()
    narrative = run_stage3(
        selection_path=selection_json,
        output_markdown=diary_md,
        output_html=diary_html,
        backend=args.backend,
        model=args.text_model,
        llm_url=args.llm_url,
        title=args.title,
        image_dir=selected_dir,
        style_sample=style_sample,
    )
    print(
        f"[3/3] Stage 3: {narrative['days']} Tage in {narrative['trips']} Reisen"
        + (
            f", {narrative['chapters']} Kapitel ohne Datum "
            f"({narrative['undated_groups']} Bildgruppen)"
            if narrative["undated_groups"]
            else ""
        )
        + f" ({time.perf_counter() - started:.1f}s)"
    )
    print(f"\nFertig: {diary_md}\n        {diary_html}")


if __name__ == "__main__":
    main()
