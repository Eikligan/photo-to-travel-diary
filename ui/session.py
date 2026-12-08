"""Flüchtiger Arbeitsbereich der Oberfläche — nach dem Beenden bleibt nichts zurück.

Alles, was überhaupt eine Datei braucht (hochgeladene Bilder, Zwischenergebnisse eines
Laufs), liegt in einem Verzeichnis, das beim Start entsteht und beim Beenden gelöscht
wird.

**Personen und Stilprobe brauchen gar keine Datei.** Referenz-Embeddings leben in
``pipeline.faces.People`` im Arbeitsspeicher, die Stilprobe in ``st.session_state``.
Damit gilt nicht „biometrische Daten überleben das Programmende nicht", sondern
„biometrische Daten werden nie geschrieben" — prüfbar statt zugesichert.

Warum ein Modul und keine ``st.session_state``-Variable: Streamlit führt das Skript bei
jeder Interaktion neu aus, importierte Module bleiben aber in ``sys.modules``. Das
Verzeichnis überlebt damit die Reruns einer Sitzung, nicht den Neustart des Servers —
genau die gewünschte Lebensdauer.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from typing import Optional

_ROOT: Optional[str] = None


def root() -> str:
    """Das Session-Verzeichnis; wird beim ersten Aufruf angelegt."""
    global _ROOT
    if _ROOT is None or not os.path.isdir(_ROOT):
        _ROOT = tempfile.mkdtemp(prefix="reisetagebuch-")
        atexit.register(cleanup)
    return _ROOT


def path(*parts: str) -> str:
    """Pfad innerhalb des Session-Verzeichnisses (Elternordner werden angelegt)."""
    target = os.path.join(root(), *parts)
    os.makedirs(os.path.dirname(target) if os.path.splitext(target)[1] else target, exist_ok=True)
    return target


def cleanup() -> None:
    """Löscht das Session-Verzeichnis — registriert über ``atexit``.

    Fehler werden geschluckt: beim Beenden des Prozesses ist ein nicht löschbares
    Temporärverzeichnis kein Grund für einen Stacktrace. Das Betriebssystem räumt
    ``/tmp`` ohnehin auf.
    """
    global _ROOT
    if _ROOT and os.path.isdir(_ROOT):
        shutil.rmtree(_ROOT, ignore_errors=True)
    _ROOT = None


def describe() -> str:
    """Kurzer Hinweis für die Oberfläche."""
    return (
        "Nichts wird dauerhaft gespeichert: Bilder, Personen und Stilprobe liegen in "
        "einem temporären Ordner, der beim Beenden des Programms gelöscht wird."
    )
