"""Zwei Verfahren, die Region einer Kollektion zu bestimmen — im direkten Vergleich.

Beide beantworten dieselbe Frage: *wo war diese Reise?* Sie ist die Voraussetzung für
die Wahrzeichenerkennung, denn ``pipeline.landmarks`` braucht eine Kandidatenliste, und
je größer die ist, desto kleiner werden die Margen. Eine Weltliste ist deshalb keine
Option — erst die Region macht die Liste klein genug.

**Verfahren A — Textprompts (grob zu fein).** CLIP vergleicht jedes Bild mit Prompts der
Form „a photo taken in Berlin, Germany“ für die größten Städte der Welt. Das Land dient
als Prior, nicht als Filter: bewertet wird ``P(Stadt) · P(Land der Stadt)``. Ein hartes
Vorfiltern über das Land wäre ein einziger Fehlerpunkt — eine falsche Landentscheidung
macht jede Stadt darunter falsch. Als Prior kann ein starkes Stadtsignal ihn überstimmen,
und der Prior trennt trotzdem die visuell verwechselbaren Fälle (Berlin/Wien/Prag).

**Verfahren B — GeoCLIP.** Sagt Koordinaten statt Namen voraus. Der Bildencoder ist ein
eingefrorenes CLIP ViT-L/14 plus ein MLP (768→768→512); da Stage 2 dasselbe Backbone
ohnehin rechnet, kostet B nur das MLP und ein Skalarprodukt gegen die 100 000
Galeriekoordinaten — der teure Teil ist schon bezahlt. Wichtig: das MLP will die
**unnormierten** CLIP-Features (siehe ``ClipEncoder.encode_images``).

**Gleiche Vorauswahl für beide.** Essensfotos, Innenräume und Porträts tragen kein
Ortssignal. Beide Verfahren sehen dieselbe gefilterte Bildmenge, sonst vergliche man
die Vorauswahl mit.

**Wahrheit.** ``real_data`` ist Paris, ``real_data_exif`` ist Berlin — beides weiß nur
der Nutzer, keiner der Datensätze hat GPS. Bewertet wird deshalb auf Stadtebene über die
ganze Kollektion, nicht pro Bild.

    python experiments/geo_region.py --limit 300
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.clipmodel import ClipEncoder  # noqa: E402
from pipeline.exif import haversine_km  # noqa: E402
from pipeline.geolocate import gallery_probabilities, place_mask  # noqa: E402

#: Ground Truth der beiden Datensätze (Ordner, Stadt, Land, Koordinate).
DATASETS: Tuple[Tuple[str, str, str, float, float], ...] = (
    ("real_data_exif", "Berlin", "Germany", 52.5200, 13.4050),
    ("real_data", "Paris", "France", 48.8566, 2.3522),
)

#: Ab welcher Entfernung eine Vorhersage als „richtige Stadt“ zählt. 25 km ist die in
#: der Geolokalisierungsliteratur übliche Stadtschwelle (Im2GPS).
CITY_THRESHOLD_KM = 25.0

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


# ------------------------------------------------------------------------- Werkzeuge


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.clip(exp.sum(axis=-1, keepdims=True), 1e-12, None)


def list_images(folder: str, limit: int) -> List[str]:
    names = sorted(
        name for name in os.listdir(folder) if name.lower().endswith(IMAGE_SUFFIXES)
    )
    if limit and len(names) > limit:
        # Gleichmäßig über die Kollektion greifen statt die ersten n zu nehmen: die
        # Dateinamen sind chronologisch, die ersten n wären ein einzelner Reisetag.
        step = len(names) / limit
        names = [names[int(i * step)] for i in range(limit)]
    return [os.path.join(folder, name) for name in names]


def embeddings_for(
    folder: str, limit: int, encoder: ClipEncoder
) -> Tuple[np.ndarray, List[str]]:
    """Rohe (unnormierte) CLIP-Embeddings; nichts davon wird abgelegt."""
    paths = list_images(folder, limit)
    started = time.time()
    raw, used = encoder.encode_images(paths, batch_size=16, normalize=False)
    print(
        f"    {len(used)} Bilder kodiert in {time.time() - started:.0f}s "
        f"({(time.time() - started) / max(len(used), 1):.2f}s/Bild)"
    )
    return raw, used


# ------------------------------------------------------------- Verfahren A: Prompts


def load_cities(path: str, top_k: int) -> List[dict]:
    with open(path, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    cities = []
    for row in rows:
        try:
            cities.append(
                {
                    "name": row["name"],
                    "country": row["country"],
                    "lat": float(row["lat"]),
                    "lon": float(row["lon"]),
                    "population": int(row["population"]),
                }
            )
        except (ValueError, KeyError):
            continue
    cities.sort(key=lambda c: -c["population"])
    return cities[:top_k]


def method_prompts(
    encoder: ClipEncoder, unit: np.ndarray, cities: Sequence[dict]
) -> Dict[str, object]:
    """Rangliste der Städte nach ``P(Stadt) · P(Land)``; ohne Prior zum Vergleich."""
    countries = sorted({city["country"] for city in cities if city["country"]})
    country_index = {name: i for i, name in enumerate(countries)}

    city_text = encoder.encode_texts(
        [f"a photo taken in {c['name']}, {c['country']}" for c in cities]
    )
    country_text = encoder.encode_texts(
        [f"a photo taken in {name}" for name in countries]
    )

    city_probability = softmax(unit @ city_text.T * 100.0)
    country_probability = softmax(unit @ country_text.T * 100.0)

    prior = np.array(
        [country_index.get(city["country"], -1) for city in cities], dtype=int
    )
    valid = prior >= 0
    prior_per_city = np.zeros((unit.shape[0], len(cities)), dtype=np.float32)
    prior_per_city[:, valid] = country_probability[:, prior[valid]]

    with_prior = (city_probability * prior_per_city).sum(axis=0)
    without_prior = city_probability.sum(axis=0)
    return {
        "with_prior": with_prior,
        "without_prior": without_prior,
        "countries": countries,
        "country_scores": country_probability.sum(axis=0),
    }


# ------------------------------------------------------------- Verfahren B: GeoCLIP


def method_geoclip(raw: np.ndarray) -> Dict[str, object]:
    """Koordinaten je Bild und über die ganze Sammlung — beides aus ``pipeline.geolocate``."""
    probabilities, gallery = gallery_probabilities(raw)
    return {
        "per_image": gallery[probabilities.argmax(axis=1)],
        "aggregate": gallery[probabilities.sum(axis=0).argmax()],
    }


# --------------------------------------------------------------------------- Ablauf


def nearest_city(lat: float, lon: float, cities: Sequence[dict]) -> Tuple[str, float]:
    best, best_km = None, float("inf")
    for city in cities:
        km = haversine_km((lat, lon), (city["lat"], city["lon"]))
        if km < best_km:
            best, best_km = city, km
    return (f"{best['name']}, {best['country']}" if best else "?"), best_km


def main() -> int:
    parser = argparse.ArgumentParser(description="Verfahren A vs. B zur Ortsbestimmung")
    parser.add_argument("--limit", type=int, default=300, help="Bilder je Datensatz")
    parser.add_argument("--top-cities", type=int, default=1000)
    parser.add_argument("--gazetteer", default="gazetteer/cities.csv")
    args = parser.parse_args()

    if not os.path.exists(args.gazetteer):
        print(f"fehlt: {args.gazetteer} — erst tools/build_gazetteer.py laufen lassen")
        return 1
    cities = load_cities(args.gazetteer, args.top_cities)
    print(f"{len(cities)} Städte als Kandidaten (größte nach Einwohnerzahl)")
    for _, truth, country, _, _ in DATASETS:
        if not any(c["name"] == truth for c in cities):
            print(f"  WARNUNG: {truth} ist nicht unter den Kandidaten!")

    encoder = ClipEncoder(device="cpu")

    for folder, truth, truth_country, truth_lat, truth_lon in DATASETS:
        if not os.path.isdir(folder):
            print(f"\n=== {folder}: nicht vorhanden, übersprungen ===")
            continue
        print(f"\n=== {folder} (Wahrheit: {truth}, {truth_country}) ===", flush=True)
        raw, _ = embeddings_for(folder, args.limit, encoder)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        unit = raw / np.clip(norms, 1e-12, None)
        print(f"    mittlere Feature-Norm: {float(norms.mean()):.1f}")

        mask = place_mask(encoder, unit)
        print(f"    Vorauswahl: {int(mask.sum())} von {len(mask)} Bildern mit Ortssignal")
        if not mask.any():
            print("    keine Bilder übrig")
            continue

        result_a = method_prompts(encoder, unit[mask], cities)
        for label in ("with_prior", "without_prior"):
            scores = result_a[label]  # type: ignore[index]
            order = np.argsort(-scores)[:3]
            top = ", ".join(
                f"{cities[i]['name']} ({scores[i] / scores.sum() * 100:.0f}%)" for i in order
            )
            best = cities[int(order[0])]
            km = haversine_km((best["lat"], best["lon"]), (truth_lat, truth_lon))
            hit = "RICHTIG" if km <= CITY_THRESHOLD_KM else f"falsch ({km:.0f} km)"
            print(f"    A {label:14s}: {top}   -> {hit}")
        country_scores = result_a["country_scores"]  # type: ignore[index]
        country_order = np.argsort(-country_scores)[:3]
        print(
            "    A Länder        : "
            + ", ".join(
                f"{result_a['countries'][i]} ({country_scores[i] / country_scores.sum() * 100:.0f}%)"  # type: ignore[index]
                for i in country_order
            )
        )

        result_b = method_geoclip(raw[mask])
        lat, lon = (float(v) for v in result_b["aggregate"])  # type: ignore[index]
        km = haversine_km((lat, lon), (truth_lat, truth_lon))
        name, name_km = nearest_city(lat, lon, cities)
        hit = "RICHTIG" if km <= CITY_THRESHOLD_KM else f"falsch ({km:.0f} km)"
        print(f"    B Aggregat      : {lat:.4f}, {lon:.4f} = {name} -> {hit}")
        per_image = result_b["per_image"]  # type: ignore[index]
        distances = np.array(
            [haversine_km((float(a), float(b)), (truth_lat, truth_lon)) for a, b in per_image]
        )
        print(
            f"    B pro Bild      : {100 * (distances <= CITY_THRESHOLD_KM).mean():.0f}% "
            f"innerhalb {CITY_THRESHOLD_KM:.0f} km, Median {np.median(distances):.0f} km"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
