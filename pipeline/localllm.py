from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from pipeline.llmcommon import (
    MAX_IMAGE_EDGE,
    LLMUnavailable,
    Usage,
    encode_image_base64,
)

DEFAULT_BASE_URL = "http://localhost:11434"

# Zwei verschiedene Größen, und das mit Absicht — die beiden Stufen haben
# gegensätzliche Anforderungen. Gemessen auf einer RX 7900 XTX (25,8 GB):
#
#   Rolle    | Modell       | je Request | Requests auf real_data | Summe
#   Captions | qwen3.5:9b   |    1,5 s   |          136           | 1,6 min
#   Captions | qwen3.5:27b  |    6,7 s   |          136           | 7,2 min
#   Text     | qwen3.5:9b   |    2,4 s   |           64           | 0,6 min
#   Text     | qwen3.5:27b  |    8,7 s   |           64           | 2,3 min
#
# Stage 2 stellt viele kleine Anfragen, Stage 3 wenige große. Das große Modell kostet
# beim Captioning 5,6 Minuten extra, beim Fließtext nur 1,7 — und genau dort zahlt es
# sich aus: der Anteil der Sätze mit Bildbeschreibungs-Sprache („im Hintergrund“,
# „rechts“, „zu sehen“) fällt von 15 % auf 9 %, und die Texte lesen sich merklich
# flüssiger. Deshalb 9b für die Bilder, 27b für die Erzählung — zusammen ≈ 3,9 min
# statt 2,3 min (beide klein) oder 9,6 min (beide groß).
#
# ``qwen3.5:27b`` kann ebenfalls Bilder; wer die Zeit hat, setzt
# ``--vision-model qwen3.5:27b`` und bekommt auch verlässlichere Motiverkennung.
DEFAULT_VISION_MODEL = "qwen3.5:9b"
DEFAULT_TEXT_MODEL = "qwen3.5:27b"

# Lokale Modelle sind langsamer als eine API; der erste Request eines Modells enthält
# zusätzlich die Ladezeit (mehrere GB in den VRAM).
DEFAULT_TIMEOUT = 600.0

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class LocalLLMError(RuntimeError):
    """Der lokale Server hat nicht oder nicht verwertbar geantwortet."""


def strip_reasoning(text: str) -> str:
    """Entfernt ``<think>``-Blöcke, die Reasoning-Modelle (z.B. Qwen3) mitschicken."""
    return _THINK_BLOCK.sub("", text).strip()


def extract_json(text: str) -> Dict[str, Any]:
    """Erstes JSON-Objekt aus einer Modellantwort holen (auch aus ```json-Blöcken)."""
    candidate = strip_reasoning(text)
    fence = _JSON_FENCE.search(candidate)
    if fence:
        candidate = fence.group(1).strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    while start != -1:
        depth = 0
        for index in range(start, len(candidate)):
            if candidate[index] == "{":
                depth += 1
            elif candidate[index] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(candidate[start : index + 1])
                    except json.JSONDecodeError:
                        break
        start = candidate.find("{", start + 1)
    raise LocalLLMError(f"Antwort enthält kein verwertbares JSON: {candidate[:200]!r}")


@dataclass
class LocalBackend:
    """HTTP-Client für einen lokalen Modellserver — das einzige Modell-Backend."""

    base_url: str = DEFAULT_BASE_URL
    vision_model: str = DEFAULT_VISION_MODEL
    text_model: str = DEFAULT_TEXT_MODEL
    timeout: float = DEFAULT_TIMEOUT
    num_ctx: int = 8192
    keep_alive: str = "10m"
    max_retries: int = 3
    usage: Usage = field(default_factory=Usage)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")

    # -- Verfügbarkeit -----------------------------------------------------
    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=5) as response:
                return 200 <= response.status < 300
        except Exception:  # noqa: BLE001
            return False

    def installed_models(self) -> List[str]:
        """Modellnamen, die der Server bereitstellt (leer, wenn nicht ermittelbar)."""
        try:
            with urllib.request.urlopen(f"{self.base_url}/api/tags", timeout=10) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            return []
        return [entry.get("name", "") for entry in payload.get("models", [])]

    def require_ready(self, models: Sequence[str]) -> None:
        """Verständlicher Fehler statt Timeout, wenn Server oder Modell fehlen."""
        if not self.ping():
            raise LLMUnavailable(
                f"Kein lokaler Modellserver unter {self.base_url} erreichbar.\n"
                "  Starten:  ollama serve\n"
                "  Modelle:  ollama pull "
                + " && ollama pull ".join(dict.fromkeys(models))
                + "\n  Alternativ ohne Modell: --captions offline bzw. --backend offline"
            )
        available = self.installed_models()
        if not available:
            return
        # Ollama listet Tags als "name:tag"; ein Aufruf ohne Tag meint ":latest".
        normalised = {name.split(":")[0] for name in available} | set(available)
        missing = [
            model
            for model in dict.fromkeys(models)
            if model not in normalised and model.split(":")[0] not in normalised
        ]
        if missing:
            raise LLMUnavailable(
                "Modell(e) nicht installiert: "
                + ", ".join(missing)
                + "\n  Nachladen:  "
                + " && ".join(f"ollama pull {model}" for model in missing)
            )

    # -- HTTP --------------------------------------------------------------
    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8")
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            request = urllib.request.Request(
                url, data=data, headers={"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace")[:300]
                if exc.code < 500 or attempt == self.max_retries - 1:
                    raise LocalLLMError(f"{url} → HTTP {exc.code}: {body}") from exc
                last_error = exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt == self.max_retries - 1:
                    raise LocalLLMError(f"{url} nicht erreichbar: {exc}") from exc
                last_error = exc
            time.sleep(min(2**attempt, 8))
        raise LocalLLMError(f"{url}: {last_error}")  # pragma: no cover

    # -- Chat --------------------------------------------------------------
    def chat(
        self,
        system: str,
        prompt: str,
        model: str,
        images: Optional[Sequence[str]] = None,
        schema: Optional[Dict[str, Any]] = None,
        max_tokens: int = 1024,
        temperature: float = 0.6,
    ) -> str:
        """Ein Chat-Request. ``images`` sind base64-JPEGs ohne Data-URI-Präfix."""
        message: Dict[str, Any] = {"role": "user", "content": prompt}
        if images:
            message["images"] = list(images)
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}, message],
            "stream": False,
            "keep_alive": self.keep_alive,
            "think": False,  # Reasoning-Modelle sollen direkt antworten
            "options": {
                "temperature": temperature,
                "num_ctx": self.num_ctx,
                "num_predict": max_tokens,
            },
        }
        if schema:
            payload["format"] = schema
        response = self._post("/api/chat", payload)
        self.usage.requests += 1
        self.usage.input_tokens += int(response.get("prompt_eval_count") or 0)
        self.usage.output_tokens += int(response.get("eval_count") or 0)
        return strip_reasoning(str(response.get("message", {}).get("content", "")))

    # -- Öffentliche API: structured() für JSON, text() für Fließtext ------
    def structured(
        self,
        system: str,
        prompt: str,
        schema: Dict[str, Any],
        images: Optional[Sequence[str]] = None,
        model: Optional[str] = None,
        max_tokens: int = 600,
    ) -> Dict[str, Any]:
        raw = self.chat(
            system=system,
            prompt=prompt,
            model=model or (self.vision_model if images else self.text_model),
            images=images,
            schema=schema,
            max_tokens=max_tokens,
            temperature=0.2,
        )
        return extract_json(raw)

    def text(
        self,
        system: str,
        prompt: str,
        max_tokens: int = 2000,
        model: Optional[str] = None,
    ) -> str:
        return self.chat(
            system=system,
            prompt=prompt,
            model=model or self.text_model,
            max_tokens=max_tokens,
            temperature=0.7,
        ).strip()


# -- Captioning ------------------------------------------------------------

CAPTION_SYSTEM = (
    "Du beschreibst einzelne Fotos aus einer Reisefotosammlung für eine automatisierte "
    "Weiterverarbeitung. Beschreibe ausschließlich, was tatsächlich im Bild sichtbar ist. "
    "Keine Spekulation über Orte, Namen oder Anlässe. Keine Wertungen, keine Floskeln. "
    # Die Captions sind Rohstoff für ein Reisetagebuch (siehe stage3.NARRATIVE_SYSTEM).
    # Ein Objektinventar („gepflasterter Platz, Säulenbau, blauer Himmel“) lässt sich
    # nicht in eine Erzählung verwandeln — die nachfolgende Stufe kann nur aufzählen,
    # was sie bekommt. Deshalb: Ort und Geschehen zuerst, Ausstattung nur, wenn sie den
    # Ort ausmacht.
    "Nenne zuerst den Ort und was dort geschieht, dann erst Einzelheiten. "
    "Keine Angaben zur Bildkomposition (links, rechts, im Vordergrund, im Hintergrund) "
    "und keine belanglosen Materialien oder Oberflächen. "
    "Antworte ausschließlich mit dem geforderten JSON-Objekt."
)

# Das Schema geht als Ollama-`format` bzw. OpenAI-`response_format` an den Server und
# zwingt das Modell in die gewünschte Struktur (Grammar-basiertes Decoding).
CAPTION_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "caption": {"type": "string"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "scene": {
            "type": "string",
            "enum": ["stadt", "natur", "innenraum", "menschen", "essen", "verkehr", "sonstiges"],
        },
    },
    "required": ["caption", "tags", "scene"],
}

CAPTION_PROMPT = (
    # „Was für ein Ort“, nicht „wo“: die Frage nach dem *Ort* verleitet das Modell dazu,
    # einen Namen zu raten. Gemessen kam dabei „Auf dem Alexanderplatz in Berlin steht
    # eine Gruppe von Menschen vor dem Brandenburger Tor“ heraus — zwei Orte, die
    # kilometerweit auseinanderliegen, in einem Satz.
    "Was für ein Ort ist das, und was passiert dort? Antworte in ein bis zwei nüchternen "
    "deutschen Sätzen. "
    'Antworte als JSON mit den Feldern "caption" (Beschreibung), "tags" '
    '(3-6 Stichworte: Motiv, Szene, Tageszeit) und "scene" (eine der Kategorien '
    "stadt, natur, innenraum, menschen, essen, verkehr, sonstiges)."
)


def caption_image(
    backend: LocalBackend,
    path: str,
    hint: str = "",
    max_edge: int = MAX_IMAGE_EDGE,
    style_sample: str = "",
    people: Sequence[str] = (),
) -> Dict[str, Any]:
    """Caption + Tags für ein Bild vom lokalen Vision-Modell."""
    from pipeline.llmcommon import people_hint

    system = CAPTION_SYSTEM
    persons = people_hint(people)
    prompt = CAPTION_PROMPT
    if hint:
        prompt += f"\nKontext (nur Metadaten, nicht zwingend im Bild sichtbar): {hint}"
    if persons:
        prompt += f"\n{persons}"
    payload = backend.structured(
        system=system,
        prompt=prompt,
        schema=CAPTION_SCHEMA,
        images=[encode_image_base64(path, max_edge=max_edge)],
        model=backend.vision_model,
        max_tokens=400,
    )
    payload.setdefault("caption", "")
    payload.setdefault("tags", [])
    payload.setdefault("scene", "sonstiges")
    return payload


def resolve_base_url(base_url: Optional[str]) -> str:
    """CLI-Wert, ``OLLAMA_HOST`` oder Default."""
    if base_url:
        return base_url
    env = os.environ.get("OLLAMA_HOST")
    if env:
        return env if env.startswith("http") else f"http://{env}"
    return DEFAULT_BASE_URL
