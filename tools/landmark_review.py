#!/usr/bin/env python3
"""Sichtprüfung der Wahrzeichen-Zuordnung: jedes Bild mit seinen drei besten Kandidaten.

Erzeugt eine einzelne HTML-Datei mit eingebetteten Vorschaubildern — ohne jede Schwelle,
damit sichtbar wird, *was* CLIP vorschlägt und nicht nur, was die Regeln durchlassen.

    python tools/landmark_review.py --input real_data_exif --out review.html
"""
from __future__ import annotations

import argparse
import csv
import html
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.clipmodel import ClipEncoder, softmax, unit_vectors
from pipeline.exif import haversine_km
from pipeline.geolocate import GeoSettings, locate
from pipeline.landmarks import NEGATIVE_PROMPTS, PROMPT_TEMPLATE
from pipeline.llmcommon import encode_image_base64
from pipeline.stage1 import iter_images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--radius", type=float, default=30.0)
    ap.add_argument("--thumb", type=int, default=520, help="Kantenlänge der Vorschau")
    args = ap.parse_args()

    paths = iter_images(args.input)
    encoder = ClipEncoder()
    raw, used = encoder.encode_images(paths, batch_size=32, normalize=False, progress=True)
    unit = unit_vectors(raw)

    geo = locate(encoder, raw, unit, GeoSettings(mode="on"))
    region = geo.regions[0] if geo.regions else None
    if region is None:
        raise SystemExit("Keine Region bestimmbar.")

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

    text = encoder.encode_texts(
        [PROMPT_TEMPLATE.format(name=n) for n in names] + list(NEGATIVE_PROMPTS)
    )
    probability = softmax((unit @ text.T * 100.0).astype(np.float64))

    def label(index: int) -> str:
        if index < len(names):
            return names[index]
        return f"kein Wahrzeichen — {NEGATIVE_PROMPTS[index - len(names)]}"

    parts = [
        "<!doctype html><html lang=de><head><meta charset=utf-8>",
        f"<title>Wahrzeichen-Sichtprüfung — {html.escape(args.input)}</title><style>",
        "body{font-family:system-ui,sans-serif;margin:0;background:#12161c;color:#e7ebf1}",
        "header{padding:1.5rem 2rem;border-bottom:1px solid #2a313c;position:sticky;top:0;background:#12161c}",
        "h1{margin:0 0 .4rem;font-size:1.2rem}",
        ".meta{color:#98a3b3;font-size:.85rem;font-variant-numeric:tabular-nums}",
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:1rem;padding:1.5rem 2rem}",
        ".card{background:#171c25;border:1px solid #29303b;border-radius:4px;overflow:hidden}",
        ".card img{width:100%;display:block;aspect-ratio:4/3;object-fit:cover;background:#0c0f14}",
        ".body{padding:.6rem .7rem}",
        ".file{font-family:ui-monospace,monospace;font-size:.7rem;color:#98a3b3;",
        "      white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin-bottom:.45rem}",
        ".row{display:flex;justify-content:space-between;gap:.5rem;font-size:.82rem;padding:.12rem 0}",
        ".row.top{font-weight:600}",
        ".row .p{font-family:ui-monospace,monospace;color:#8db3e2;font-variant-numeric:tabular-nums}",
        ".neg{color:#98a3b3;font-style:italic}",
        "</style></head><body>",
        "<header>",
        f"<h1>Wahrzeichen-Sichtprüfung — {html.escape(args.input)}</h1>",
        f'<div class=meta>{len(used)} Bilder · Region {region[0]:.4f}, {region[1]:.4f} · '
        f"Ortsbilder {geo.place_images}/{geo.total_images} · Konzentration {geo.region_share:.0%} · "
        f"{len(names)} Kandidaten im {args.radius:.0f}-km-Radius · "
        "<b>ohne jede Schwelle</b>, Top-3 wie CLIP sie liefert</div>",
        "</header><div class=grid>",
    ]
    for path, row in zip(used, probability):
        order = np.argsort(-row)[:3]
        try:
            src = "data:image/jpeg;base64," + encode_image_base64(path, max_edge=args.thumb)
        except Exception:  # noqa: BLE001
            continue
        parts.append("<div class=card>")
        parts.append(f'<img src="{src}" alt="">')
        parts.append(f'<div class=body><div class=file>{html.escape(os.path.basename(path))}</div>')
        for rank, index in enumerate(order):
            name = label(int(index))
            css = "row top" if rank == 0 else "row"
            if int(index) >= len(names):
                css += " neg"
            parts.append(
                f'<div class="{css}"><span>{html.escape(name)}</span>'
                f'<span class=p>{row[index]:.3f}</span></div>'
            )
        parts.append("</div></div>")
    parts.append("</div></body></html>")

    with open(args.out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(parts))
    print(f"{len(used)} Bilder → {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
