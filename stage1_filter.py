#!/usr/bin/env python3
"""Stage 1 (CLI): Qualitätsfilter + Deduplizierung für Bildkollektionen.

Beispiel:
    python stage1_filter.py --input Data --output filtered_stage1 --report stage1_report.csv

Die Implementierung liegt in ``pipeline/stage1.py``; dieses Skript ist nur die CLI.
"""

from __future__ import annotations

import argparse
import os

from pipeline import stage1
from pipeline.stage1 import filter_images


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Stage 1: Deduplizierung + Qualitätsprüfung")
    parser.add_argument("--input", default="Data", help="Eingabeordner mit Bildern")
    parser.add_argument("--output", default="filtered_stage1", help="Zielordner für Überlebende")
    parser.add_argument("--min-sharpness", type=float, default=10.0, help="Min. Laplace-Varianz")
    parser.add_argument("--min-brightness", type=float, default=30.0, help="Min. mittlere Helligkeit")
    parser.add_argument("--max-brightness", type=float, default=225.0, help="Max. mittlere Helligkeit")
    parser.add_argument(
        "--phash-threshold",
        type=int,
        default=None,
        help=(
            f"Max. Hamming-Distanz für Duplikate (Default {stage1.PHASH_THRESHOLD}, "
            "für beide Suchstrategien derselbe Wert — siehe pipeline/stage1.py)"
        ),
    )
    parser.add_argument("--report", default="stage1_report.csv", help="Pfad des CSV-Reports")

    group = parser.add_argument_group("Duplikatsuche")
    group.add_argument(
        "--dedup-strategy",
        choices=stage1.DEDUP_STRATEGIES,
        default="auto",
        help=(
            "auto = anhand des Zeitsignals entscheiden (Default), "
            "time-window = Zeit-Buckets (nur bei verlässlichem EXIF), "
            "pairwise = vollständiger Vergleich"
        ),
    )
    parser.add_argument(
        "--time-window-minutes",
        type=float,
        default=5.0,
        help="Duplikate nur innerhalb dieses Zeitfensters vergleichen (nur bei time-window)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, (os.cpu_count() or 4)),
        help="Threads für die Metrikberechnung (1 = sequentiell)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    result = filter_images(
        input_dir=args.input,
        output_dir=args.output,
        min_sharpness=args.min_sharpness,
        min_brightness=args.min_brightness,
        max_brightness=args.max_brightness,
        phash_threshold=args.phash_threshold,
        report_path=args.report,
        time_window_minutes=args.time_window_minutes,
        workers=args.workers,
        dedup_strategy=args.dedup_strategy,
    )

    counts = result.counts
    print(f"Zeitsignal — {result.coverage.describe()}")
    print(f"Duplikatsuche: {result.strategy} (pHash-Schwelle {result.phash_threshold})")
    print(
        f"{len(result.kept)} Bilder behalten "
        f"(verarbeitet: {sum(counts.values())}, "
        f"verworfen: {counts.get('rejected', 0)}, Fehler: {counts.get('error', 0)}). "
        f"Report: {args.report}"
    )


if __name__ == "__main__":
    main()
