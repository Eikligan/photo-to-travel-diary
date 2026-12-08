#!/usr/bin/env python3
"""Stage 2 (CLI): Event-Clustering, semantische Auswahl und Captioning.

Beispiele:
    # ohne Netzwerk, deterministisch (CLIP-Zero-Shot-Captions)
    python stage2_select.py --input filtered_stage1 --output selected_stage2 \
        --json stage2_selection.json --stage1-report stage1_report.csv

    # Captions vom lokalen Vision-Modell (Default)
    python stage2_select.py --input filtered_stage1 --captions local

Die Implementierung liegt in ``pipeline/stage2.py``.
"""

from __future__ import annotations

import argparse

from pipeline.cluster import (
    DEFAULT_CHAPTER_DISTANCE,
    DEFAULT_SCENE_DISTANCE,
    DEFAULT_SEQUENCE_WEIGHT,
)
from pipeline import faces as facemod
from pipeline.geolocate import DEFAULT_RADIUS_KM, GeoSettings
from pipeline.landmarks import settings_from_args
from pipeline.localllm import DEFAULT_VISION_MODEL
from pipeline.stage2 import (
    DEFAULT_ASSIGN_DISTANCE,
    DEFAULT_MIN_PER_SECTION,
    confirm_on_tty,
    DEFAULT_MIN_CHAPTER_IMAGES,
    run_stage2,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 2: Auswahl + Captioning")
    parser.add_argument("--input", default="filtered_stage1", help="Bildordner (i.d.R. Stage-1-Ausgabe)")
    parser.add_argument("--output", default="selected_stage2", help="Zielordner für ausgewählte Bilder")
    parser.add_argument("--json", default="stage2_selection.json", help="Pfad der Ausgabe-JSON")
    parser.add_argument(
        "--yes",
        action="store_true",
        help=(
            "Rückfrage bei einer Sammlung ohne Aufnahmezeiten überspringen "
            "(die Warnung erscheint weiterhin)"
        ),
    )
    parser.add_argument(
        "--stage1-report",
        default="stage1_report.csv",
        help="Stage-1-CSV als Qualitätssignal (Schärfe); leer lassen zum Deaktivieren",
    )

    group = parser.add_argument_group("Event-Clustering")
    group.add_argument("--event-gap-minutes", type=float, default=90.0, help="Zeitlücke für neues Event")
    group.add_argument(
        "--scene-distance",
        type=float,
        default=DEFAULT_SCENE_DISTANCE,
        help="Kosinus-Distanz für das CLIP-Clustering der Bilder ohne Zeitsignal",
    )
    group.add_argument(
        "--assign-distance",
        type=float,
        default=DEFAULT_ASSIGN_DISTANCE,
        help="Bis zu dieser Distanz wird eine undatierte Bildgruppe einer datierten Etappe zugeschlagen",
    )
    group.add_argument(
        "--chapter-distance",
        type=float,
        default=DEFAULT_CHAPTER_DISTANCE,
        help="Grobheit der Kapitel für Sammlungen ganz ohne Aufnahmezeit",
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

    group = parser.add_argument_group("Auswahl")
    group.add_argument("--per-event", type=int, default=3, help="Max. Bilder pro Event")
    group.add_argument("--ratio", type=float, default=0.15, help="Anteil der Bilder eines Events")
    group.add_argument("--min-per-event", type=int, default=1, help="Min. Bilder pro Event")
    group.add_argument(
        "--min-per-section",
        type=int,
        default=DEFAULT_MIN_PER_SECTION,
        help=(
            "Min. Bilder je Tagebuchabschnitt (Tag bzw. Kapitel); "
            f"Default {DEFAULT_MIN_PER_SECTION}, 1 = alter Stand"
        ),
    )
    group.add_argument("--quality-weight", type=float, default=0.35, help="Gewicht der Schärfe im Score")
    group.add_argument("--diversity-weight", type=float, default=0.5, help="MMR-Strafe für Ähnlichkeit")
    group.add_argument("--max-total", type=int, default=None, help="Obergrenze ausgewählter Bilder")

    group = parser.add_argument_group("Captioning")
    group.add_argument(
        "--captions",
        choices=["local", "offline"],
        default="local",
        help=(
            "local = lokales Vision-Modell über Ollama (Default), "
            "offline = CLIP-Zero-Shot ohne jedes LLM"
        ),
    )
    group.add_argument(
        "--model",
        default=None,
        help=f"Vision-Modell; Default lokal: {DEFAULT_VISION_MODEL}",
    )
    group.add_argument(
        "--llm-url",
        default=None,
        help="Basis-URL des lokalen Servers (Default http://localhost:11434)",
    )
    group.add_argument("--caption-workers", type=int, default=4, help="Parallele Caption-Requests")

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
        default="auto",
        nargs="?",
        const="on",
        help=(
            "Kandidaten selbst bestimmen: GeoCLIP schätzt die Region, der Gazetteer "
            "liefert die Wahrzeichen im Umkreis. Ohne --landmark/--landmarks-file "
            "ist das der einzige Weg zu einer Kandidatenliste. Setzt EINE Reise bzw. "
            "EIN Land je Sammlung voraus — der Ort wird über alle Bilder gemeinsam "
            "geschätzt; bei gemischten Sammlungen werden die Benennungen falsch."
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

    group = parser.add_argument_group("CLIP")
    group.add_argument("--device", default="auto", help="auto | cpu | cuda")
    group.add_argument("--batch-size", type=int, default=32, help="Batchgröße für Embeddings")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_stage2(
        input_dir=args.input,
        output_json=args.json,
        output_dir=args.output,
        stage1_report=args.stage1_report or None,
        event_gap_minutes=args.event_gap_minutes,
        scene_distance=args.scene_distance,
        assign_distance=args.assign_distance,
        chapter_distance=args.chapter_distance,
        sequence_weight=args.sequence_weight,
        min_chapter_images=args.min_chapter_images,
        per_event=args.per_event,
        ratio=args.ratio,
        min_per_event=args.min_per_event,
        min_per_section=args.min_per_section,
        confirm=None if args.yes else confirm_on_tty,
        quality_weight=args.quality_weight,
        diversity_weight=args.diversity_weight,
        max_total=args.max_total,
        caption_backend=args.captions,
        model=args.model,
        llm_url=args.llm_url,
        landmarks=settings_from_args(
            landmarks=args.landmark,
            landmarks_file=args.landmarks_file,
        ),
        geo=GeoSettings(
            mode=args.geo,
            radius_km=args.geo_radius,
        ),
        faces=facemod.settings_from_paths(args.face_dir) if args.face_dir else None,
        caption_workers=args.caption_workers,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(
        f"{payload['selected_count']} von {payload['image_count']} Bildern ausgewählt "
        f"in {payload['event_count']} Events an {len(payload['days'])} Tagen. "
        f"JSON: {args.json}"
    )
    coverage = payload.get("time_coverage", {})
    if coverage.get("exif_ratio", 1.0) < 1.0:
        print(
            f"Zeitsignal: {coverage.get('by_source')} — "
            f"{payload.get('inferred_time_count', 0)} Bilder semantisch zugeordnet, "
            f"{payload.get('undated_event_count', 0)} Etappen ohne Datum"
        )
    if payload.get("model"):
        print(f"Caption-Modell: {payload['model']}")
    if payload.get("usage"):
        print(f"Token-Verbrauch: {payload['usage']}")


if __name__ == "__main__":
    main()
