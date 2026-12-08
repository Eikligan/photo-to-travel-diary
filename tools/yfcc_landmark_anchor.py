#!/usr/bin/env python3
"""O.12 auf Daten mit Ground Truth: was kostet die Ablehnungsoption *wirklich*?

O.12 hat den Anker-Effekt an zwei Sammlungen gemessen, in denen „richtig" nur grob
bestimmbar war: in ``berge`` ist **jede** Benennung falsch (die Region liegt 150 km
daneben), in ``real_data_exif`` wurde von Hand nachgesehen. Damit ließ sich zeigen, dass
die Ablehnungsoption falsche Benennungen auf null bringt — aber nicht, ob die Benennungen,
die sie *zusätzlich* kostet, richtig oder falsch waren. Genau das ist die offene Frage:
31 → 6 in Berlin sieht teuer aus, wenn die 25 richtig waren, und billig, wenn nicht.

Der YFCC-Summary-Set schließt die Lücke. Er trägt zu jedem Foto Titel und Tags des
Fotografen, also denselben Prüfstein wie O.9: benennt das Verfahren ein Wahrzeichen,
lässt sich fragen, ob der Mensch dasselbe genannt hat. Damit bekommt jede Bedingung aus
O.12 nicht nur eine Zahl benannter Bilder, sondern eine **Bestätigungsquote**.

Dieselben Einschränkungen wie in O.9 gelten unverändert: eine fehlende Bestätigung ist
kein Gegenbeweis (wer den Markusdom fotografiert, schreibt das selten in den Titel), die
Quote ist eine Untergrenze, und aussagekräftig ist der Abstand zur Kontrolle. Neu ist,
dass alle Bedingungen **denselben** Untergrenzen-Test durchlaufen und deshalb
untereinander vergleichbar sind, auch wenn keine für sich genommen eine Genauigkeit ist.

    YFCC_OUT=YFCC100M/summary_images python tools/yfcc_landmark_anchor.py --limit 50
"""
from __future__ import annotations

import argparse
import collections
import csv
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_landmark_anchor import SCHEMA, SYSTEM, prompt_for
from yfcc_landmark_eval import corroborated

from pipeline import landmarks as landmark_mod
from pipeline.clipmodel import ClipEncoder, softmax, unit_vectors
from pipeline.geolocate import GeoSettings, locate
from pipeline.landmarks import NEGATIVE_PROMPTS, PROMPT_TEMPLATE, LandmarkSettings
from pipeline.llmcommon import encode_image_base64
from pipeline.localllm import DEFAULT_VISION_MODEL, LocalBackend

DATA = os.environ.get("YFCC_OUT", os.path.join("YFCC100M", "summary_images"))
MODES = ("ohne-ausweg", "ausweg-neutral", "mit-ausweg", "ohne-clip")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, default=0, help="nur N Bilder je Sammlung")
    ap.add_argument("--model", default=DEFAULT_VISION_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--cities", default="", help="Kommaliste, sonst alle")
    args = ap.parse_args()

    rows = [
        r
        for r in csv.DictReader(open(os.path.join(DATA, "manifest.csv"), encoding="utf-8"))
        if os.path.exists(r["file"])
    ]
    by_city = collections.defaultdict(list)
    for row in rows:
        by_city[row["city"]].append(row)
    wanted = {c.strip() for c in args.cities.split(",") if c.strip()}

    encoder = ClipEncoder()
    backend = LocalBackend(vision_model=args.model)
    backend.require_ready([args.model])

    records: list = []
    totals: dict = {mode: collections.Counter() for mode in MODES}
    totals["pipeline"] = collections.Counter()

    for city in sorted(by_city):
        if wanted and city not in wanted:
            continue
        members = sorted(by_city[city], key=lambda r: r["file"])
        paths = [r["file"] for r in members]
        text_of = {r["file"]: f"{r.get('title', '')} {r.get('tags', '')}" for r in members}
        if not any(t.strip() for t in text_of.values()):
            print(f"{city}: keine Titel/Tags im Datensatz — übersprungen")
            continue

        raw, used = encoder.encode_images(paths, batch_size=64, progress=False, normalize=False)
        unit = unit_vectors(raw)
        geo = locate(encoder, raw, unit, GeoSettings(mode="auto"))
        if not geo.trusted or not geo.candidates:
            print(f"{city}: Ortsbestimmung abgewiesen — übersprungen")
            continue
        names = list(geo.candidates)

        # CLIP-Rangfolge über alle Kandidaten plus Negativprompts. Für die drei
        # Top-3-Bedingungen werden nur die positiven Ränge weitergereicht.
        text = encoder.encode_texts(
            [PROMPT_TEMPLATE.format(name=n) for n in names] + list(NEGATIVE_PROMPTS)
        )
        probability = softmax((unit @ text.T * 100.0).astype(np.float64))
        top3 = [[names[i] for i in np.argsort(-row)[:3] if i < len(names)] for row in probability]

        # Bezugspunkt ohne Sprachmodell: die heutige Pipeline. Seit dem Top-3-Umbau
        # entscheidet dort der Negativprompt-Argmax, nicht mehr eine Margen-Schwelle.
        pipeline_names = [
            entry[0]
            for entry in landmark_mod.identify(encoder, unit, LandmarkSettings(names=names))
        ]

        # Ort und Kandidaten stehen auf der *ganzen* Sammlung — so arbeitet die Pipeline,
        # und die Konzentrationsschranke braucht sie ohnehin. Nur die Sprachmodell-Läufe
        # gehen auf eine Stichprobe, weil vier Bedingungen × alle Bilder zu teuer wären.
        keep = range(len(used))
        if args.limit and args.limit < len(used):
            step = max(1, len(used) // args.limit)
            keep = list(range(0, len(used), step))[: args.limit]
        sample = [used[i] for i in keep]
        sample_top3 = [top3[i] for i in keep]
        sample_pipeline = [pipeline_names[i] for i in keep]

        rng = random.Random(42)
        print(f"\n{city}: {len(sample)} von {len(used)} Bildern · {len(names)} Kandidaten · "
              f"Konzentration {geo.region_share:.0%}")

        def score(label: str, answers) -> None:
            named = [(p, a) for p, a in zip(sample, answers) if a and not a.startswith("<fehler")]
            hits = sum(1 for p, a in named if corroborated(a, text_of.get(p, "")))
            control = sum(
                1
                for p, a in named
                if corroborated(rng.choice([c for c in names if c != a] or [a]), text_of.get(p, ""))
            )
            bucket = totals[label]
            bucket["images"] += len(sample)
            bucket["named"] += len(named)
            bucket["hits"] += hits
            bucket["control"] += control
            quota = hits / len(named) if named else 0.0
            print(f"  {label:<15} benannt {len(named):>3}/{len(sample):<4} "
                  f"bestätigt {hits:>3}  Quote {quota:>4.0%}  Kontrolle {control:>3}")
            for path, answer in zip(sample, answers):
                records.append({
                    "stadt": city,
                    "modus": label,
                    "datei": os.path.basename(path),
                    "antwort": answer,
                    "bestaetigt": int(bool(answer) and corroborated(answer, text_of.get(path, ""))),
                    "titel_tags": text_of.get(path, "")[:200],
                })

        score("pipeline", sample_pipeline)

        for mode in MODES:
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

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                answers = list(pool.map(ask, zip(sample, sample_top3)))
            score(mode, answers)

    print("\n" + "=" * 74)
    print(f"{'Bedingung':<16}{'Bilder':>8}{'benannt':>9}{'bestätigt':>11}"
          f"{'Quote':>8}{'Kontrolle':>11}{'bestätigt/Bild':>16}")
    print("-" * 74)
    for label in ("pipeline",) + MODES:
        b = totals[label]
        if not b["images"]:
            continue
        quota = b["hits"] / b["named"] if b["named"] else 0.0
        ctrl = b["control"] / b["named"] if b["named"] else 0.0
        print(f"{label:<16}{b['images']:>8}{b['named']:>9}{b['hits']:>11}"
              f"{quota:>8.0%}{ctrl:>11.0%}{b['hits'] / b['images']:>16.2f}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["stadt", "modus", "datei", "antwort", "bestaetigt", "titel_tags"],
            )
            writer.writeheader()
            writer.writerows(records)
        print("\ngeschrieben:", args.csv)


if __name__ == "__main__":
    main()
