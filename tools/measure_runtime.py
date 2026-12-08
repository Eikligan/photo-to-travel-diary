#!/usr/bin/env python3
"""Misst Laufzeit und Textlänge eines vollständigen Durchlaufs — gegen einen echten Server.

Zwei Fragen, eine Messung:

1. **Laufzeit.** Seit dem Wegfall der Caches (Embeddings und Modellantworten) kostet
   jeder Lauf die volle Rechenzeit. Der zweite Durchlauf (``--repeat 2``) belegt das:
   früher war er nahezu umsonst, jetzt dauert er wie der erste.
2. **Textlänge.** Ob das Modell die verlangte Länge trifft, lässt sich nur am echten
   Text messen. ``tests/test_text_length.py`` prüft die Vorgabe, dieses Werkzeug das
   Ergebnis.

    python tools/measure_runtime.py --input real_data_exif --repeat 2
    python tools/measure_runtime.py --input real_data --json messung_real_data.json

Der Zielordner wird je Lauf neu angelegt und am Ende gelöscht, sofern nicht
``--keep`` gesetzt ist — es sollen keine Bildkopien zurückbleiben.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.stage1 import filter_images
from pipeline.geolocate import GeoSettings
from pipeline.stage2 import run_stage2
from pipeline.stage3 import (
    _chapter_length,
    group_chapters,
    group_days,
    group_trips,
    run_stage3,
    undated_events,
)

# Zielwerte je Textsorte. Für Kapitel steht die Vorgabe erst zur Laufzeit fest (sie
# hängt an der Bildzahl), deshalb wird sie unten aus ``_chapter_length`` übersetzt.
CHAPTER_TARGETS = {
    "einen bis zwei Sätze": ("sentences", 1, 2),
    "zwei bis drei Sätze": ("sentences", 2, 3),
    "vier bis sechs Sätze": ("sentences", 4, 6),
    "einen Absatz von etwa 120 Wörtern": ("words", 90, 150),
    "zwei Absätze von zusammen etwa 220 Wörtern": ("words", 170, 270),
    "drei Absätze von zusammen etwa 350 Wörtern": ("words", 270, 430),
    "vier Absätze von zusammen etwa 500 Wörtern": ("words", 385, 615),
}
TRIP_TARGET = ("sentences", 3, 5)


# Vokabeln aus BEFUNDE.md J.3 — damit eine Prompt-Änderung gegen denselben Maßstab
# gemessen wird wie die Verbesserung, die den heutigen Prompt begründet hat.
IMAGE_TALK = (
    "zu sehen", "zu erkennen", "das bild", "im bild", "die aufnahme", "das foto",
    "im vordergrund", "im hintergrund", "links im", "rechts im", "abgebildet",
    "zeigt sich", "bildmitte", "aufgenommen wurde",
)
SPECULATION = (
    "vermutlich", "wirkt ", "scheint", "offenbar", "wohl ", "möglicherweise",
    "vielleicht", "dürfte", "anscheinend", "man könnte meinen",
)


def count_words(text: str) -> int:
    return len(text.split())


def count_sentences(text: str) -> int:
    """Grobe Satzzählung — Punkt/Frage/Ausruf am Wortende, Abkürzungen ignoriert."""
    return len([part for part in re.split(r"[.!?]+(?:\s|$)", text) if part.strip()])


def measure_texts(diary_markdown: str, selection: dict, words_per_day: int) -> dict:
    """Gemessene Länge je Textsorte gegen die Vorgabe aus dem Prompt.

    Die erzeugten Texte werden nicht neu angefragt, sondern aus dem Markdown gelesen:
    dort steht genau das, was im Tagebuch landet — inklusive der Nachbearbeitung durch
    ``clean_generated_text``.
    """
    days = group_days(selection)
    chapters = group_chapters(undated_events(selection))
    trips = group_trips(days)

    # Abschnittsweise zerlegen: Überschriften stammen aus dem Renderer, alles zwischen
    # zwei Überschriften ist Fließtext (Modell oder Offline-Fallback).
    blocks: List[tuple] = []
    current_heading: Optional[str] = None
    buffer: List[str] = []
    for line in diary_markdown.splitlines():
        if line.startswith("#"):
            if current_heading is not None:
                blocks.append((current_heading, "\n".join(buffer).strip()))
            current_heading = line.lstrip("# ").strip()
            buffer = []
        elif current_heading is not None:
            buffer.append(line)
    if current_heading is not None:
        blocks.append((current_heading, "\n".join(buffer).strip()))

    day_words: List[int] = []
    chapter_rows: List[dict] = []
    trip_sentences: List[int] = []
    all_prose: List[str] = []

    # Überschriften des Renderers: „## Reise 1 — 1.–3. Juli 2023“, „### Kapitel 2 — 12
    # Fotos“, „### Montag, 1. Juli 2023“. Vor dem „—“ steht die Kennung, dahinter die
    # Spanne bzw. die Bildzahl — verglichen wird deshalb der Teil davor.
    chapter_by_label = {chapter.label(): chapter for chapter in chapters}
    trip_labels = {f"Reise {trip.trip_id}" for trip in trips}
    day_labels = {day.label() for day in days}
    for heading, body in blocks:
        prose = "\n".join(
            line for line in body.splitlines() if not line.startswith(("!", "-", "*", "|", "<"))
        ).strip()
        if not prose:
            continue
        all_prose.append(prose)
        label = heading.split(" — ")[0].strip()
        if label in chapter_by_label:
            chapter = chapter_by_label[label]
            demand = _chapter_length(chapter)
            if demand not in CHAPTER_TARGETS:
                # Neue Stufe in ``_chapter_length``, hier noch nicht hinterlegt: melden
                # statt abbrechen, sonst kostet ein Tippfehler den ganzen Messlauf.
                print(f"  [warnung] keine Zielspanne für {demand!r} hinterlegt")
                continue
            unit, low, high = CHAPTER_TARGETS[demand]
            got = count_words(prose) if unit == "words" else count_sentences(prose)
            chapter_rows.append(
                {
                    "kapitel": chapter.number,
                    "bilder": len(chapter.selected),
                    "vorgabe": demand,
                    "einheit": unit,
                    "gemessen": got,
                    "im_rahmen": low <= got <= high,
                }
            )
        elif label in day_labels:
            day_words.append(count_words(prose))
        elif label in trip_labels:
            trip_sentences.append(count_sentences(prose))

    def summary(values: List[int]) -> dict:
        if not values:
            return {}
        return {
            "n": len(values),
            "min": min(values),
            "median": int(statistics.median(values)),
            "max": max(values),
            "mittel": round(statistics.fmean(values), 1),
        }

    day_stats = summary(day_words)
    if day_stats:
        # ±40 % um die Vorgabe: darunter fehlt der Tag, darüber erzählt das Modell
        # über die Faktenlage hinaus.
        low, high = words_per_day * 0.6, words_per_day * 1.4
        day_stats["vorgabe"] = words_per_day
        day_stats["im_rahmen"] = sum(1 for w in day_words if low <= w <= high)

    trip_stats = summary(trip_sentences)
    if trip_stats:
        trip_stats["vorgabe"] = "3–5 Sätze"
        trip_stats["im_rahmen"] = sum(
            1 for s in trip_sentences if TRIP_TARGET[1] <= s <= TRIP_TARGET[2]
        )

    prose_all = "\n".join(all_prose)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", prose_all) if s.strip()]
    with_image_talk = [s for s in sentences if any(w in s.lower() for w in IMAGE_TALK)]
    speculative = sum(prose_all.lower().count(w) for w in SPECULATION)

    return {
        "tage": day_stats,
        "reisen": trip_stats,
        "kapitel": chapter_rows,
        "kapitel_im_rahmen": sum(1 for row in chapter_rows if row["im_rahmen"]),
        # Maßstab aus J.3: Anteil der Sätze mit Bildbeschreibungs-Sprache und Zahl der
        # spekulativen Wendungen. Beide sollen bei einer Prompt-Änderung nicht steigen.
        "stil": {
            "woerter": count_words(prose_all),
            "saetze": len(sentences),
            "bildsprache": len(with_image_talk),
            "bildsprache_anteil": (
                round(len(with_image_talk) / len(sentences), 3) if sentences else 0.0
            ),
            "spekulativ": speculative,
            "beispiele": [s.strip()[:120] for s in with_image_talk[:3]],
        },
    }


def one_run(args: argparse.Namespace, run_index: int) -> dict:
    workdir = tempfile.mkdtemp(prefix=f"messung_{run_index}_")
    filtered_dir = os.path.join(workdir, "filtered_stage1")
    report_path = os.path.join(workdir, "stage1_report.csv")
    selection_json = os.path.join(workdir, "stage2_selection.json")
    diary_md = os.path.join(workdir, "diary.md")

    timings: Dict[str, float] = {}
    try:
        started = time.perf_counter()
        stage1 = filter_images(
            input_dir=args.input,
            output_dir=filtered_dir,
            report_path=report_path,
            workers=args.workers,
            progress=not args.quiet,
        )
        timings["stage1"] = time.perf_counter() - started

        started = time.perf_counter()
        selection = run_stage2(
            input_dir=filtered_dir,
            output_json=selection_json,
            output_dir=os.path.join(workdir, "selected_stage2"),
            stage1_report=report_path,
            caption_backend=args.backend,
            model=args.vision_model,
            device=args.device,
            progress=not args.quiet,
            # Wie die CLIs: Region schätzen, Namen nur bei konzentrierter Sammlung.
            geo=GeoSettings(mode=args.geo),
        )
        timings["stage2"] = time.perf_counter() - started

        started = time.perf_counter()
        narrative = run_stage3(
            selection_path=selection_json,
            output_markdown=diary_md,
            backend=args.backend,
            model=args.text_model,
            words_per_day=args.words_per_day,
            workers=args.workers,
            progress=not args.quiet,
        )
        timings["stage3"] = time.perf_counter() - started

        with open(diary_md, encoding="utf-8") as handle:
            diary = handle.read()
        with open(selection_json, encoding="utf-8") as handle:
            selection_data = json.load(handle)

        kept = len(stage1.kept)
        total = sum(stage1.counts.values())
        gesamt = sum(timings.values())
        result = {
            "lauf": run_index,
            "eingang": total,
            "nach_stage1": kept,
            "ausgewaehlt": selection["selected_count"],
            "etappen": selection["event_count"],
            "sekunden": {name: round(value, 1) for name, value in timings.items()},
            "sekunden_gesamt": round(gesamt, 1),
            "sekunden_pro_bild": round(gesamt / max(total, 1), 3),
            "stage2_sekunden_pro_bild": round(timings["stage2"] / max(kept, 1), 3),
            "usage_stage2": selection.get("usage") or {},
            "usage_stage3": narrative.get("usage") or {},
            "laenge": measure_texts(diary, selection_data, args.words_per_day),
        }
        if args.keep:
            result["workdir"] = workdir
        return result
    finally:
        if not args.keep:
            shutil.rmtree(workdir, ignore_errors=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Laufzeit und Textlänge eines Durchlaufs messen")
    parser.add_argument("--input", required=True, help="Bildordner")
    parser.add_argument("--repeat", type=int, default=1, help="Zahl der Durchläufe")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--words-per-day", type=int, default=180)
    parser.add_argument("--backend", choices=["local", "offline"], default="local")
    parser.add_argument("--vision-model", default=None)
    parser.add_argument("--text-model", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--geo", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--json", default=None, help="Ergebnis zusätzlich als JSON schreiben")
    parser.add_argument("--keep", action="store_true", help="Arbeitsordner nicht löschen")
    parser.add_argument("--quiet", action="store_true", help="Fortschrittsbalken unterdrücken")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not os.path.isdir(args.input):
        raise SystemExit(f"{args.input!r} ist kein Ordner")

    runs = []
    for index in range(1, args.repeat + 1):
        print(f"\n=== Lauf {index}/{args.repeat} über {args.input} ===", flush=True)
        run = one_run(args, index)
        runs.append(run)
        print(
            f"  Stage 1 {run['sekunden']['stage1']}s | "
            f"Stage 2 {run['sekunden']['stage2']}s | "
            f"Stage 3 {run['sekunden']['stage3']}s | "
            f"gesamt {run['sekunden_gesamt']}s "
            f"({run['sekunden_pro_bild']}s/Bild)"
        )
        laenge = run["laenge"]
        if laenge.get("tage"):
            tage = laenge["tage"]
            print(
                f"  Tagestexte: {tage['n']}, Median {tage['median']} Wörter "
                f"(Vorgabe {tage['vorgabe']}), im Rahmen {tage['im_rahmen']}/{tage['n']}"
            )
        if laenge.get("kapitel"):
            print(
                f"  Kapiteltexte: {len(laenge['kapitel'])}, "
                f"im Rahmen {laenge['kapitel_im_rahmen']}/{len(laenge['kapitel'])}"
            )
        stil = laenge.get("stil") or {}
        if stil.get("saetze"):
            print(
                f"  Stil: {stil['woerter']} Wörter, Bildsprache "
                f"{stil['bildsprache']}/{stil['saetze']} Sätze "
                f"({stil['bildsprache_anteil']:.0%}), spekulative Wendungen "
                f"{stil['spekulativ']}"
            )

    if len(runs) > 1:
        first, last = runs[0]["sekunden_gesamt"], runs[-1]["sekunden_gesamt"]
        faktor = last / first if first else 0
        print(
            f"\nZweiter Lauf: {last}s gegen {first}s beim ersten (Faktor {faktor:.2f}). "
            "Ohne Cache kostet die Wiederholung dasselbe."
        )

    payload = {"input": args.input, "runs": runs}
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
        print(f"JSON geschrieben: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
