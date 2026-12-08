from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from typing import Dict, Sequence

from PIL import Image

# Bildgröße für Captioning: 1024 px lange Kante reicht für Szenenbeschreibungen und
# hält die Bilddaten je Anfrage klein.
MAX_IMAGE_EDGE = 1024
JPEG_QUALITY = 85


class LLMUnavailable(RuntimeError):
    """Kein Modellserver erreichbar oder das gewünschte Modell fehlt."""


@dataclass
class Usage:
    """Kumulierte Token-Nutzung — Messinstrument, kein Nutzerfeature.

    Lokal kostet ein Token nichts. Der Zähler trägt trotzdem die Messungen in
    ``BEFUNDE.md`` G.1 (4348 Input-Tokens einzeln gegen 2153 gebündelt).

    **Kein Feld für Cache-Treffer:** Ollama liefert keins, der Wert wäre strukturell
    immer 0 und könnte nichts belegen — ``BEFUNDE.md`` N.2.
    """

    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def encode_image_base64(path: str, max_edge: int = MAX_IMAGE_EDGE) -> str:
    """Bild verkleinern und als base64-JPEG zurückgeben (ohne Data-URI-Präfix)."""
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_edge, max_edge), Image.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return base64.standard_b64encode(buffer.getvalue()).decode("ascii")


def people_hint(people: Sequence[str]) -> str:
    """Erkannte Personen als strukturierter Zusatz für den Prompt.

    Bewusst als *Faktenzeile* formuliert und nicht als Bitte, die Namen zu verwenden:
    die Zuordnung stammt aus einem Schwellwertvergleich und kann falsch sein. Das
    Modell soll die Namen benutzen dürfen, aber nichts über die Personen erfinden.
    """
    names = [name for name in people if name]
    if not names:
        return ""
    return (
        "Auf diesem Foto wurden folgende bekannte Personen erkannt: "
        + ", ".join(names)
        + ". Du darfst diese Namen verwenden. Beschreibe nur, was die Personen im Bild "
        "tun; erfinde keine Beziehungen, Rollen oder Anlässe."
    )
