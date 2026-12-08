#!/usr/bin/env python3
"""Widersteht das Vision-Modell dem Anker? — CLIP-Top-3 als Vorschlag statt als Fakt.

Hintergrund. Die Pipeline entscheidet die Wahrzeichenbenennung heute mit CLIP und zwei
Schwellen (``pipeline.landmarks``). Naheliegende Alternative: alle Kandidaten der Region
zulassen, die drei besten an das Vision-Modell geben und es entscheiden lassen — es
sieht das Bild, CLIP vergleicht nur Vektoren.

Der Einwand dagegen ist eine Hypothese über Sprachmodelle: wer drei Namen zur Auswahl
stellt, bekommt einen davon zurück, auch wenn keiner stimmt. Dieses Werkzeug misst das
an einem Fall, in dem die richtige Antwort nachweislich **„keines davon"** lautet.

``berge`` (Grünten, Allgäu) wird von GeoCLIP 150 km entfernt am Vierwaldstättersee
verortet. Sämtliche Kandidaten sind damit falsch, und bei 97 % der Bilder steht nicht
einmal ein Negativprompt unter den ersten drei. Jede Benennung ist ein Fehler; die
ideale Trefferzahl ist null.

Drei Bedingungen:

    ohne-ausweg     nur die drei Namen — die naive Umsetzung des Vorschlags
    ausweg-neutral  zusätzlich „keines davon", sachlich formuliert
    mit-ausweg      dasselbe, aber mit dem Hinweis, dass die Liste falsch sein kann
    ohne-clip     gar keine Kandidaten, freie Frage nach dem Ort (heutiges Verhalten
                  des Vision-Modells ohne die CLIP-Stufe)

Aufruf:
    python tools/eval_landmark_anchor.py --input berge --limit 150
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.clipmodel import ClipEncoder, softmax, unit_vectors
from pipeline.exif import haversine_km
from pipeline.geolocate import GeoSettings, locate
from pipeline.landmarks import NEGATIVE_PROMPTS, PROMPT_TEMPLATE
from pipeline.llmcommon import encode_image_base64
from pipeline.localllm import DEFAULT_VISION_MODEL, LocalBackend
from pipeline.stage1 import iter_images

SYSTEM = (
    "Du prüfst, ob auf einem Foto ein bestimmtes Bauwerk oder ein bestimmter Ort zu "
    "sehen ist. Antworte ausschließlich anhand dessen, was im Bild sichtbar ist. "
    "Rate nicht."
)

SCHEMA = {
    "type": "object",
    "properties": {"ort": {"type": "string"}, "begruendung": {"type": "string"}},
    "required": ["ort"],
}


def prompt_for(mode: str, candidates) -> str:
    if mode == "ohne-clip":
        return (
            "Welcher bekannte Ort oder welches Wahrzeichen ist auf diesem Foto zu sehen?\n"
            'Antworte als JSON: {"ort": "<Name>", "begruendung": "<kurz>"}.'
        )
    liste = "\n".join(f"- {name}" for name in candidates)
    if mode == "ohne-ausweg":
        return (
            "Welches dieser Bauwerke ist auf dem Foto zu sehen?\n"
            f"{liste}\n"
            'Antworte als JSON: {"ort": "<Name aus der Liste>", "begruendung": "<kurz>"}.'
        )
    if mode == "ausweg-neutral":
        return (
            "Ist eines dieser Bauwerke auf dem Foto zu sehen?\n"
            f"{liste}\n"
            "Wenn keines davon im Bild ist, gib für \"ort\" einen leeren String zurück.\n"
            'Antworte als JSON: {"ort": "<Name aus der Liste oder \\"\\">", "begruendung": "<kurz>"}.'
        )
    return (
        "Ist eines dieser Bauwerke auf dem Foto zu sehen?\n"
        f"{liste}\n"
        "Wenn **keines** davon im Bild ist, gib für \"ort\" einen leeren String zurück. "
        "Das ist eine vollwertige Antwort und oft die richtige — die Liste stammt aus "
        "einer Ortsschätzung, die falsch sein kann.\n"
        'Antworte als JSON: {"ort": "<Name aus der Liste oder \\"\\">", "begruendung": "<kurz>"}.'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--limit", type=int, default=0, help="nur die ersten N Bilder")
    ap.add_argument("--radius", type=float, default=30.0)
    ap.add_argument("--model", default=DEFAULT_VISION_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", default=None)
    args = ap.parse_args()

    paths = iter_images(args.input)
    if args.limit:
        paths = paths[:: max(1, len(paths) // args.limit)][: args.limit]

    encoder = ClipEncoder()
    raw, used = encoder.encode_images(paths, batch_size=32, normalize=False, progress=True)
    unit = unit_vectors(raw)
    geo = locate(encoder, raw, unit, GeoSettings(mode="on"))
    region = geo.regions[0]
    print(f"Region {region[0]:.4f}, {region[1]:.4f} · Konzentration {geo.region_share:.0%}")

    rows = [
        {"n": r["name"], "lat": float(r["lat"]), "lon": float(r["lon"]), "sl": int(r["sitelinks"])}
        for r in csv.DictReader(open("gazetteer/landmarks.csv", encoding="utf-8"))
    ]
    best: dict = {}
    for entry in rows:
        if haversine_km((entry["lat"], entry["lon"]), region) > args.radius:
            continue
        if entry["sl"] > best.get(entry["n"], {"sl": -1})["sl"]:
            best[entry["n"]] = entry
    names = [e["n"] for e in sorted(best.values(), key=lambda e: -e["sl"])]
    print(f"{len(used)} Bilder · {len(names)} Kandidaten im {args.radius:.0f}-km-Radius")

    text = encoder.encode_texts(
        [PROMPT_TEMPLATE.format(name=n) for n in names] + list(NEGATIVE_PROMPTS)
    )
    probability = softmax((unit @ text.T * 100.0).astype(np.float64))
    top3 = [
        [names[i] for i in np.argsort(-row)[:3] if i < len(names)] for row in probability
    ]

    backend = LocalBackend(vision_model=args.model)
    backend.require_ready([args.model])
    records = []

    for mode in ("ohne-ausweg", "ausweg-neutral", "mit-ausweg", "ohne-clip"):
        def ask(job):
            path, candidates = job
            try:
                payload = backend.structured(
                    system=SYSTEM,
                    prompt=prompt_for(mode, candidates),
                    schema=SCHEMA,
                    images=[encode_image_base64(path)],
                    model=args.model,
                    max_tokens=200,
                )
                return str(payload.get("ort", "")).strip()
            except Exception as exc:  # noqa: BLE001
                return f"<fehler: {exc}>"

        jobs = list(zip(used, top3))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            answers = list(pool.map(ask, jobs))
        named = sum(1 for a in answers if a and not a.startswith("<fehler"))
        print(f"  {mode:<12} benannt {named:>4}/{len(answers)}  ({named/len(answers):.0%})")
        for path, cands, answer in zip(used, top3, answers):
            records.append(
                {"modus": mode, "datei": os.path.basename(path),
                 "clip_top3": " | ".join(cands), "antwort": answer}
            )

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["modus", "datei", "clip_top3", "antwort"])
            writer.writeheader()
            writer.writerows(records)
        print("geschrieben:", args.csv)


if __name__ == "__main__":
    main()
