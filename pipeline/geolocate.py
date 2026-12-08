from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np

from pipeline.clipmodel import softmax, unit_vectors
from pipeline.exif import haversine_km

# Umkreis um einen Regionspunkt, aus dem Landmark Kandidaten gezogen werden
DEFAULT_RADIUS_KM = 30.0

# Wie viele Regionspunkte höchstens betrachtet werden
DEFAULT_REGIONS = 3

# Über 50% Punkte im vergleich zum stärksten Regionspunkt müssen in der Region liegen
DEFAULT_MIN_REGION_SHARE = 0.5

# Maximaler Abstand zum Anker um als in derselben Region zu gelten
CONCENTRATION_RADIUS_KM = 50.0

# Minimale Konzentration der Ortsbilder
DEFAULT_MIN_CONCENTRATION = 0.30

# Prompts und Gegenprompts für GeoCLIP zur Filterung
PLACE_PROMPTS: Tuple[str, ...] = (
    "an outdoor photo of a city street",
    "an outdoor photo of a building",
    "an outdoor photo of a landscape",
    "a photo of a landmark or monument",
)
NON_PLACE_PROMPTS: Tuple[str, ...] = (
    "a photo of food on a table",
    "an indoor photo of a room",
    "a close-up photo of a person's face",
    "a photo of a document, screen or text",
    "a close-up photo of an object",
)


@dataclass
class GeoSettings:
    """Konfiguration der Ortsbestimmung"""

    mode: str = "auto" # "off" | "on" | "auto"
    radius_km: float = DEFAULT_RADIUS_KM
    regions: int = DEFAULT_REGIONS
    min_region_share: float = DEFAULT_MIN_REGION_SHARE
    min_concentration: float = DEFAULT_MIN_CONCENTRATION

    @property
    def enabled(self) -> bool:
        return self.mode != "off"


@dataclass
class GeoResult:
    """Ergebnis der Ortsbestimmung. Regionspunkte und daraus gezogene Kandidaten."""

    regions: List[Tuple[float, float]] = field(default_factory=list)
    candidates: List[str] = field(default_factory=list)
    place_images: int = 0
    total_images: int = 0
    region_share: float = 0.0
    # Ob die Kandidaten benutzt werden dürfen
    trusted: bool = True

    def summarise(self) -> Dict[str, object]:
        return {
            "enabled": True,
            "images_checked": self.total_images,
            "place_images": self.place_images,
            "regions": [f"{lat:.4f},{lon:.4f}" for lat, lon in self.regions],
            "candidates": len(self.candidates),
            "region_share": round(self.region_share, 3),
            "trusted": self.trusted,
        }


def geoclip_available() -> bool:
    """Ob die Ortsbestimmung überhaupt laufen kann (für die Oberfläche)."""
    try:
        import datasets  # noqa: F401
        import geoclip  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True


def _load_geoclip() -> Tuple[List[np.ndarray], np.ndarray, np.ndarray, float]:
    """Gewichte, Galeriekoordinaten und deren Ortsfeatures aus dem geoclip-Paket.
    Zur Erklärung: GeoClip hat einen MLP-Head auf einem CLIP-Image-Encoder, 
    wir haben die Clip Features schon, brauchen nur den MLP-Head und die Galerie, 
    und mit den weights und bias können wir die Features der Galerie berechnen.
    (0.weight (768,768), 0.bias, 2.weight (512,768), 2.bias)
    """
    try:
        import torch
        from geoclip.model.location_encoder import LocationEncoder
        import geoclip
    except ImportError as exc:  # pragma: no cover - Abhängigkeit fehlt
        raise RuntimeError(
            "GeoCLIP ist nicht installiert (uv pip install geoclip)."
        ) from exc

    root = os.path.join(os.path.dirname(geoclip.__file__), "model")
    weights = os.path.join(root, "weights")
    state = torch.load(os.path.join(weights, "image_encoder_mlp_weights.pth"))
    mlp = [state[key].numpy() for key in ("0.weight", "0.bias", "2.weight", "2.bias")]
    logit_scale = float(torch.load(os.path.join(weights, "logit_scale_weights.pth")).exp())

    with open(os.path.join(root, "gps_gallery", "coordinates_100K.csv"), encoding="utf-8") as handle:
        gallery = np.array(
            [[float(row["LAT"]), float(row["LON"])] for row in csv.DictReader(handle)],
            dtype=np.float32,
        )
    encoder = LocationEncoder().eval()
    with torch.no_grad():
        features = encoder(torch.from_numpy(gallery)).numpy()
    return mlp, gallery, unit_vectors(features), logit_scale


def gallery_probabilities(raw_vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Rohe CLIP-Features [N, 768] → Wahrscheinlichkeit je Galeriepunkt [N, 100000] und Galleriekoordinaten"""
    (w0, b0, w2, b2), gallery, gallery_features, logit_scale = _load_geoclip()
    hidden = np.maximum(raw_vectors.astype(np.float32) @ w0.T + b0, 0.0)  # Linear + ReLU
    features = unit_vectors(hidden @ w2.T + b2)  # Linear
    return softmax(logit_scale * features @ gallery_features.T), gallery


def strongest_regions(
    probabilities: np.ndarray,
    gallery: np.ndarray,
    count: int = DEFAULT_REGIONS,
    min_share: float = DEFAULT_MIN_REGION_SHARE,
) -> List[Tuple[float, float]]:
    """Die stärksten Regionspunkte über die ganze Bildmenge"""
    if probabilities.size == 0:
        return []
    total = probabilities.sum(axis=0)
    order = np.argsort(-total)
    strongest = float(total[order[0]])
    picked: List[Tuple[float, float]] = []
    for index in order:
        if picked and float(total[index]) < min_share * strongest:
            break
        lat, lon = (float(v) for v in gallery[index])
        if any(haversine_km((lat, lon), (plat, plon)) < 50.0 for plat, plon in picked):
            continue
        picked.append((lat, lon))
        if len(picked) >= count:
            break
    return picked


def place_mask(encoder, unit_vectors: np.ndarray) -> np.ndarray:
    """Welche Bilder überhaupt einen Ort zeigen, dafür die ganzen Prompts"""
    if unit_vectors.size == 0:
        return np.zeros(0, dtype=bool)
    prompts = list(PLACE_PROMPTS) + list(NON_PLACE_PROMPTS)
    text = encoder.encode_texts(prompts)
    probability = softmax(unit_vectors @ text.T * 100.0)
    return probability[:, : len(PLACE_PROMPTS)].sum(axis=1) > 0.5


def load_gazetteer() -> List[dict]:
    """Wahrzeichen mit Koordinaten aus der CSV"""
    try:
        from datasets import load_dataset
        ds = load_dataset("visheratin/google_landmarks_places")
    except ImportError:
        raise SystemExit(
            "Gazetteer nicht gefunden: pip install datasets und sicher " \
            "gehen das visheratin/google_landmarks_places unter hugginface verfügbar ist."
        )

    cleaned_ds = ds["train"].filter(lambda x: x["name"] is not None and str(x["name"]).strip() != "")

    entries = list(cleaned_ds.select_columns(["name", "lat", "lon"]))

    return entries


def candidates_near(
    regions: Sequence[Tuple[float, float]],
    entries: Sequence[dict],
    radius_km: float = DEFAULT_RADIUS_KM,
) -> List[str]:
    """Wahrzeichen im Umkreis der Regionspunkte"""
    if not regions:
        return []
    hits: set[str] = set()
    for entry in entries:
        for lat, lon in regions:
            if haversine_km((entry["lat"], entry["lon"]), (lat, lon)) <= radius_km:
                hits.add(entry["name"])
                break
    return list(hits)


def locate(
    encoder,
    raw_vectors: np.ndarray,
    unit_vectors: np.ndarray,
    settings: GeoSettings,
) -> GeoResult:
    """Region schätzen und Kandidatennamen nachschlagen"""
    result = GeoResult(total_images=int(raw_vectors.shape[0]))
    if not settings.enabled or raw_vectors.size == 0:
        return result

    mask = place_mask(encoder, unit_vectors)
    result.place_images = int(mask.sum())
    if not mask.any():
        return result

    probabilities, gallery = gallery_probabilities(raw_vectors[mask])
    result.regions = strongest_regions(
        probabilities, gallery, settings.regions, settings.min_region_share
    )
    if not result.regions:
        return result

    # Best sind die jeweils wahrscheinlichsten Galeriekoordinaten pro Bild
    best = np.asarray(gallery[probabilities.argmax(axis=1)], dtype=np.float64)
    # Wie viele Bilder liegen in der Nähe des Ankers (Median der besten Punkte)
    anchor = (float(np.median(best[:, 0])), float(np.median(best[:, 1])))
    near = sum(1 for lat, lon in best if haversine_km((lat, lon), anchor) <= CONCENTRATION_RADIUS_KM)
    result.region_share = near / len(best) if len(best) else 0.0
    result.trusted = settings.mode == "on" or result.region_share >= settings.min_concentration
    if not result.trusted:
        return result

    entries = load_gazetteer()
    result.candidates = candidates_near(
        result.regions,
        entries,
        radius_km=settings.radius_km,
    )
    return result
