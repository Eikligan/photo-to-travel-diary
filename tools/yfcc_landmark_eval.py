#!/usr/bin/env python3
"""Wahrzeichenerkennung gegen die Titel und Tags der Fotografen.

Für J.4 und Abschnitt L gab es bisher **keine** Ground Truth — die Margen-Schwelle ist
plausibel gesetzt, nicht gemessen. Der YFCC-Summary-Set liefert zu jedem Foto Titel und
Tags des Fotografen („New Mosque at night", „brandenburg gate berlin"). Benennt die
Pipeline ein Wahrzeichen, lässt sich prüfen, ob der Mensch dasselbe genannt hat.

Wichtig für die Auslegung: **fehlende Bestätigung ist kein Gegenbeweis.** Wer den
Eiffelturm fotografiert, nennt ihn im Titel oft nicht. Die Trefferquote ist deshalb eine
*Untergrenze*. Aussagekräftig ist der Abstand zur Kontrolle: derselbe Test mit einem
zufällig gezogenen anderen Kandidaten derselben Liste.

    YFCC_OUT=/pfad python tools/yfcc_landmark_eval.py
"""
from __future__ import annotations

import collections
import csv
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from pipeline import landmarks as landmark_mod
from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.geolocate import GeoSettings, locate
from pipeline.landmarks import LandmarkSettings

DATA = os.environ.get("YFCC_OUT", os.path.join("YFCC100M", "summary_images"))
STOP = {"the", "of", "de", "la", "le", "el", "und", "and", "at", "in", "von", "van"}


def tokens(text: str):
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 4 and t not in STOP}


def corroborated(name: str, haystack: str) -> bool:
    """Alle bedeutungstragenden Wörter des Namens kommen in Titel/Tags vor."""
    want = tokens(name)
    return bool(want) and want <= tokens(haystack)


def main() -> None:
    rows = [r for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"), encoding="utf-8"))
            if os.path.exists(r["file"])]
    by_city = collections.defaultdict(list)
    for row in rows:
        by_city[row["city"]].append(row)

    encoder = ClipEncoder()
    print(f"{'Sammlung':11s} {'Kand.':>6s} {'benannt':>8s} {'bestätigt':>10s} {'Quote':>6s} "
          f"{'Kontrolle':>10s}")
    print("-" * 60)
    totals = collections.Counter()
    for city in sorted(by_city):
        members = sorted(by_city[city], key=lambda r: r["file"])
        paths = [r["file"] for r in members]
        raw, used = encoder.encode_images(paths, batch_size=64, progress=False, normalize=False)
        unit = unit_vectors(raw)
        text_of = {r["file"]: f"{r.get('title', '')} {r.get('tags', '')}" for r in members}

        # Ohne Titel/Tags gibt es nichts zu bestätigen — das New-York-JSON des
        # Summary-Sets hat ein anderes Schema und führt beide Felder nicht. Solche
        # Sammlungen als „0 % bestätigt" zu zählen wäre ein Artefakt, kein Befund.
        if not any(t.strip() for t in text_of.values()):
            print(f"{city:11s} {'—':>6s} {'(keine Titel/Tags im Datensatz)':>42s}")
            continue

        result = locate(encoder, raw, unit, GeoSettings(mode="auto"))
        if not result.trusted or not result.candidates:
            print(f"{city:11s} {'—':>6s} {'(Ortsbestimmung abgewiesen)':>38s}")
            continue

        settings = LandmarkSettings(names=list(result.candidates))
        found = landmark_mod.identify(encoder, unit, settings)

        named = [(path, name) for path, name in zip(used, found) if name]
        hits = sum(1 for path, name in named if corroborated(name, text_of.get(path, "")))
        # Kontrolle: derselbe Test mit einem anderen Kandidaten aus derselben Liste.
        rng = random.Random(42)
        control = sum(
            1 for path, name in named
            if corroborated(rng.choice([c for c in result.candidates if c != name] or [name]),
                            text_of.get(path, ""))
        )
        quota = hits / len(named) if named else 0.0
        ctrl = control / len(named) if named else 0.0
        totals["named"] += len(named)
        totals["hits"] += hits
        totals["control"] += control
        print(f"{city:11s} {len(result.candidates):6d} {len(named):8d} {hits:10d} "
              f"{quota:6.0%} {ctrl:10.0%}")

    if totals["named"]:
        print("-" * 60)
        print(f"{'gesamt':11s} {'':6s} {totals['named']:8d} {totals['hits']:10d} "
              f"{totals['hits'] / totals['named']:6.0%} "
              f"{totals['control'] / totals['named']:10.0%}")


if __name__ == "__main__":
    main()
