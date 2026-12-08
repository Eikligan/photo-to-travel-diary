#!/usr/bin/env python3
"""Tests für ``pipeline/localllm.py`` gegen einen Fake-Server — kein echtes Modell nötig.

Startet einen kleinen HTTP-Server, der Ollama imitiert,
und prüft: Aufbau der Requests (Modell, Bilder, JSON-Schema), Antwort-Parsing inklusive
``<think>``-Blöcken und ```json-Fences, Fehlermeldung bei totem Server.

    python tests/test_local_llm.py
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import localllm

FAILURES: List[str] = []
REQUESTS: List[Dict[str, Any]] = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok   {message}")
    else:
        print(f"  FAIL {message}")
        FAILURES.append(message)


class _Handler(BaseHTTPRequestHandler):
    """Antwortet wie ein Ollama-Server."""

    reply_content = json.dumps({"caption": "Ein Brunnen auf einem Platz.", "tags": ["platz"], "scene": "stadt"})

    def log_message(self, *args: Any) -> None:  # Testausgabe ruhig halten
        return

    def _send(self, payload: Dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - von BaseHTTPRequestHandler vorgegeben
        if self.path == "/api/tags":
            self._send(
                {
                    "models": [
                        {"name": localllm.DEFAULT_VISION_MODEL},
                        {"name": localllm.DEFAULT_TEXT_MODEL},
                    ]
                }
            )
        else:
            self._send({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        REQUESTS.append({"path": self.path, "payload": payload})
        if self.path == "/api/chat":
            self._send(
                {
                    "message": {"role": "assistant", "content": self.reply_content},
                    "prompt_eval_count": 512,
                    "eval_count": 64,
                    "done": True,
                }
            )
        else:
            self._send({"error": "not found"}, status=404)


def start_server() -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def find_sample_image() -> Optional[str]:
    for directory in ("Data", "Data_testset", "filtered_stage1", "out/filtered_stage1"):
        if os.path.isdir(directory):
            for name in sorted(os.listdir(directory)):
                if name.lower().endswith((".jpg", ".jpeg")):
                    return os.path.join(directory, name)
    return None


# -- Tests -----------------------------------------------------------------


def test_response_parsing() -> None:
    print("Antwort-Parsing")
    check(
        localllm.strip_reasoning("<think>hmm, mal überlegen</think>\nAntwort") == "Antwort",
        "<think>-Blöcke werden entfernt",
    )
    check(
        localllm.extract_json('```json\n{"a": 1}\n```')["a"] == 1,
        "JSON in einem Code-Fence wird gelesen",
    )
    check(
        localllm.extract_json('Klar! {"caption": "x", "tags": []} — bitte sehr')["caption"] == "x",
        "JSON zwischen Fließtext wird gelesen",
    )
    try:
        localllm.extract_json("kein json hier")
        check(False, "unbrauchbare Antwort wirft LocalLLMError")
    except localllm.LocalLLMError:
        check(True, "unbrauchbare Antwort wirft LocalLLMError")


def test_ollama_request(base_url: str, sample_image: Optional[str]) -> None:
    print("Ollama-Protokoll")
    REQUESTS.clear()
    backend = localllm.LocalBackend(base_url=base_url)
    check(backend.ping(), "Server wird erkannt")
    check(
        localllm.DEFAULT_VISION_MODEL in backend.installed_models(),
        "installierte Modelle werden gelistet",
    )
    backend.require_ready([localllm.DEFAULT_VISION_MODEL, localllm.DEFAULT_TEXT_MODEL])
    check(True, "require_ready akzeptiert vorhandene Modelle")

    text = backend.text(system="sys", prompt="Schreib was", max_tokens=1234)
    payload = REQUESTS[-1]["payload"]
    check(REQUESTS[-1]["path"] == "/api/chat", "nutzt /api/chat")
    check(
        payload["model"] == localllm.DEFAULT_TEXT_MODEL,
        f"Textmodell ist {localllm.DEFAULT_TEXT_MODEL}",
    )
    check(payload["stream"] is False, "kein Streaming (eine Antwort pro Request)")
    check(payload["think"] is False, "Reasoning-Ausgabe ist abgeschaltet")
    check(payload["options"]["num_predict"] == 1234, "max_tokens wird durchgereicht")
    check(text.startswith("{"), "Antworttext wird zurückgegeben")

    if not sample_image:
        print("  skip Bild-Request (kein Beispielbild gefunden)")
        return
    payload_dict = localllm.caption_image(backend, sample_image)
    check(payload_dict["scene"] == "stadt", "Caption-JSON wird geparst")
    sent = REQUESTS[-1]["payload"]
    check(sent["model"] == localllm.DEFAULT_VISION_MODEL, "Bild geht an das Vision-Modell")
    check(len(sent["messages"][1]["images"]) == 1, "Bild liegt im images-Feld")
    check(len(sent["messages"][1]["images"][0]) > 500, "Bild ist base64-kodiert")
    check(sent["format"]["required"] == ["caption", "tags", "scene"], "JSON-Schema wird erzwungen")


def test_no_cache_and_usage(base_url: str) -> None:
    print("Kein Cache & Usage")
    REQUESTS.clear()
    backend = localllm.LocalBackend(base_url=base_url)
    for _ in range(2):
        backend.text(system="s", prompt="p")
    # Jeder Aufruf geht an den Server: Antworten werden nicht abgelegt, weil sie
    # Beschreibungen der Fotos enthalten und den Lauf nicht überleben dürfen.
    check(len(REQUESTS) == 2, "identischer Aufruf fragt erneut an, statt zu cachen")
    check(backend.usage.input_tokens == 1024, "prompt_eval_count wird als Input gezählt")
    check(backend.usage.output_tokens == 128, "eval_count wird als Output gezählt")


def test_server_down() -> None:
    print("Server nicht erreichbar")
    backend = localllm.LocalBackend(base_url="http://127.0.0.1:1")
    check(not backend.ping(), "toter Server wird erkannt")
    try:
        backend.require_ready([localllm.DEFAULT_TEXT_MODEL])
        check(False, "require_ready meldet den fehlenden Server")
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        check("ollama serve" in message, "Fehlermeldung nennt den Startbefehl")
        check("offline" in message, "Fehlermeldung nennt den Weg ohne Modell")


def test_missing_model(base_url: str) -> None:
    print("Modell fehlt")
    backend = localllm.LocalBackend(base_url=base_url)
    try:
        backend.require_ready(["gibtsnicht:70b"])
        check(False, "fehlendes Modell wird gemeldet")
    except Exception as exc:  # noqa: BLE001
        check("ollama pull gibtsnicht:70b" in str(exc), "Fehlermeldung nennt den pull-Befehl")


def main() -> None:
    server = start_server()
    host, port = server.server_address[0], server.server_address[1]
    base_url = f"http://{host}:{port}"
    sample_image = find_sample_image()
    try:
        test_response_parsing()
        test_ollama_request(base_url, sample_image)
        test_no_cache_and_usage(base_url)
        test_server_down()
        test_missing_model(base_url)
    finally:
        server.shutdown()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} Test(s) fehlgeschlagen:")
        for failure in FAILURES:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("Alle Tests bestanden.")


if __name__ == "__main__":
    main()
