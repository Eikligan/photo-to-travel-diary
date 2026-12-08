from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from pipeline.clipmodel import softmax

# Gegenhypothesen. Ohne sie ist „keines davon“ keine mögliche Antwort (siehe Modul-Doc).
NEGATIVE_PROMPTS: Tuple[str, ...] = (
    "a photo of an ordinary building without any landmark",
    "a photo of an ordinary street scene",
    "a photo of plants, flowers or a greenhouse",
    "a photo of an animal",
    "a close-up photo of a person",
    "a photo of food on a table",
    "a photo of an indoor room",
)

# Wie ein Wahrzeichenname zu einem CLIP-Prompt wird. CLIP ist auf englischen
# Bildunterschriften trainiert, deshalb englisch — der ausgegebene Name bleibt der,
# den der Nutzer angegeben hat.
PROMPT_TEMPLATE = "a photo of {name}"


@dataclass
class LandmarkSettings:
    """Konfiguration der Wahrzeichenerkennung. Ohne ``names`` passiert nichts."""

    names: List[str] = field(default_factory=list)

    @property
    def usable(self) -> bool:
        return bool(self.names)


def load_names(path: str) -> List[str]:
    """Wahrzeichen aus einer Textdatei: ein Name je Zeile, ``#`` ist ein Kommentar."""
    names: List[str] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            cleaned = line.split("#", 1)[0].strip()
            if cleaned:
                names.append(cleaned)
    return names


def settings_from_args(
    landmarks: Optional[Sequence[str]] = None,
    landmarks_file: Optional[str] = None,
) -> LandmarkSettings:
    """Baut die Einstellungen aus CLI-Angaben; Datei und Liste ergänzen einander."""
    names: List[str] = list(landmarks or [])
    if landmarks_file:
        if not os.path.exists(landmarks_file):
            raise SystemExit(f"Wahrzeichenliste nicht gefunden: {landmarks_file}")
        names.extend(load_names(landmarks_file))
    # Reihenfolge erhalten, Duplikate raus — sonst belegt derselbe Name zwei der drei
    # Plätze, die an das Modell gehen.
    unique = list(dict.fromkeys(name for name in names if name.strip()))
    return LandmarkSettings(names=unique)


def identify(
    encoder,
    image_vectors: np.ndarray,
    settings: LandmarkSettings,
) -> List[List[Optional[str]]]:
    """Gibt je Bild bis zu drei Wahrzeichen zurück, aufgefüllt mit ``None``.

    ``image_vectors`` sind die bereits vorhandenen, L2-normalisierten CLIP-Embeddings
    aus Stage 2; es wird kein Bild ein zweites Mal kodiert und kein weiteres Modell
    geladen. Der Rückgabewert hat dieselbe Länge und Reihenfolge wie ``image_vectors``.
    """
    if not settings.usable or image_vectors.size == 0:
        return [[None, None, None] for _ in range(len(image_vectors))] 

    prompts = [PROMPT_TEMPLATE.format(name=name) for name in settings.names]
    prompts.extend(NEGATIVE_PROMPTS)
    text_vectors = encoder.encode_texts(prompts)

    similarity = image_vectors @ text_vectors.T
    # CLIP-übliche Softmax-Temperatur (das Modell wurde mit logit_scale ≈ 100 trainiert).
    # Stabil gerechnet: ``exp(0.35 · 100)`` passt noch in float32, ``exp(1.0 · 100)``
    # nicht mehr — echte CLIP-Ähnlichkeiten liegen bei 0.2–0.35, ein Testvektor mit
    # Ähnlichkeit 1.0 ließ die Berechnung überlaufen und lieferte NaN statt einer
    # Zuordnung. Das Abziehen des Zeilenmaximums ändert das Ergebnis nicht.
    probability = softmax((similarity * 100.0).astype(np.float64))

    positives = len(settings.names)
    results: List[List[Optional[str]]] = []
    for row in probability:
        order = np.argsort(-row)
        best, second, third = [int(order[0]), int(order[1]), int(order[2])]
        if best >= positives:  # ein Negativprompt gewinnt → kein Wahrzeichen
            results.append([None, None, None])
            continue
        if second >= positives:
            results.append([settings.names[best], None, None])
            continue
        if third >= positives:
            results.append([settings.names[best], settings.names[second], None])
            continue
        results.append([settings.names[best], settings.names[second], settings.names[third]])
    return results


def summarise(names: Sequence[List[Optional[str]]]) -> Dict[str, object]:
    """Kennzahlen für die Ausgabe der Pipeline."""
    hits = [name[0] for name in names if name and name[0]]
    per_landmark: Dict[str, int] = {}
    for name in hits:
        per_landmark[name] = per_landmark.get(name, 0) + 1
    return {
        "enabled": True,
        "images_checked": len(names),
        "images_with_landmark": len(hits),
        "per_landmark": dict(sorted(per_landmark.items(), key=lambda kv: -kv[1])),
    }
