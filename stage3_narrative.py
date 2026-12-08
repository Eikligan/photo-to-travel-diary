#!/usr/bin/env python3
"""Stage 3 (CLI): aus der Stage-2-Auswahl ein Reisetagebuch erzeugen.

Beispiele:
    # deterministisch, ohne Netzwerk
    python stage3_narrative.py --selection stage2_selection.json --output diary.md \
        --html diary.html --image-dir selected_stage2

    # Fließtext vom lokalen Textmodell (Default)
    python stage3_narrative.py --backend local --title "Sommer 2023"

Die Implementierung liegt in ``pipeline/stage3.py``.
"""

from __future__ import annotations

import argparse

from pipeline.stage3 import run_stage3
from pipeline.style import describe_sample


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 3: narrative Generierung")
    parser.add_argument("--selection", default="stage2_selection.json", help="Stage-2-JSON")
    parser.add_argument("--output", default="diary.md", help="Markdown-Ausgabe")
    parser.add_argument("--html", default=None, help="Optionale HTML-Ausgabe mit Bildern")
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Ordner der ausgewählten Bilder; nur dann werden Bilder eingebettet",
    )
    parser.add_argument("--title", default="Reisetagebuch", help="Titel des Tagebuchs")
    parser.add_argument(
        "--backend",
        choices=["local", "offline"],
        default="local",
        help=(
            "local = lokales Textmodell über Ollama (Default), "
            "offline = Template ohne LLM"
        ),
    )
    parser.add_argument("--model", default=None, help="Textmodell; Default lokal: qwen3:14b")
    parser.add_argument(
        "--llm-url",
        default=None,
        help="Basis-URL des lokalen Servers (Default http://localhost:11434)",
    )
    parser.add_argument(
        "--trip-gap-days",
        type=float,
        default=2.0,
        help="Größere Lücke zwischen zwei Tagen trennt zwei Reisen",
    )
    parser.add_argument("--words-per-day", type=int, default=180, help="Zielumfang je Tageseintrag")
    parser.add_argument("--workers", type=int, default=4, help="Parallele Requests")

    group = parser.add_argument_group("Schreibstil")
    group.add_argument(
        "--style-file", default=None, help="Textdatei mit einer Stilprobe (150–500 Wörter)"
    )
    return parser


def resolve_style(args: argparse.Namespace) -> str:
    """Stilprobe aus der angegebenen Datei; ohne ``--style-file`` bleibt sie leer."""
    if not args.style_file:
        return ""
    with open(args.style_file, encoding="utf-8") as handle:
        return handle.read()


def main() -> None:
    args = build_parser().parse_args()
    style_sample = resolve_style(args)
    if style_sample:
        print(f"Stilprobe: {describe_sample(style_sample)}")
    result = run_stage3(
        style_sample=style_sample,
        selection_path=args.selection,
        output_markdown=args.output,
        output_html=args.html,
        backend=args.backend,
        model=args.model,
        llm_url=args.llm_url,
        title=args.title,
        trip_gap_days=args.trip_gap_days,
        words_per_day=args.words_per_day,
        workers=args.workers,
        image_dir=args.image_dir,
    )
    print(
        f"{result['days']} Tage in {result['trips']} Reisen geschrieben "
        f"({result['backend']}{', ' + result['model'] if result.get('model') else ''}). "
        f"Ausgabe: {result['markdown']}"
        + (f", {result['html']}" if result["html"] else "")
    )
    if result.get("usage"):
        print(f"Token-Verbrauch: {result['usage']}")


if __name__ == "__main__":
    main()
