from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional, Tuple

from tqdm import tqdm


@dataclass
class ProgressState:
    """Thread-sicherer Fortschritt: je Schritt ein Zähler, dazu ein Meldungsprotokoll."""

    steps: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    messages: List[str] = field(default_factory=list)
    current: str = ""
    done: bool = False
    error: Optional[str] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def update(self, step: str, completed: int, total: int) -> None:
        with self._lock:
            self.steps[step] = (completed, total)
            self.current = step

    def log(self, message: str) -> None:
        with self._lock:
            self.messages.append(message)

    def snapshot(self) -> Tuple[Dict[str, Tuple[int, int]], List[str], str]:
        with self._lock:
            return dict(self.steps), list(self.messages), self.current

    def fraction(self, step: str) -> float:
        with self._lock:
            completed, total = self.steps.get(step, (0, 0))
        return completed / total if total else 0.0


_active: Optional[ProgressState] = None


@contextmanager
def report_to(state: ProgressState) -> Generator[ProgressState, None, None]:
    """Innerhalb dieses Blocks melden alle ``progress_bar``-Schleifen an ``state``.

    Bewusst *nicht* thread-lokal: der Aufrufer startet die Pipeline in einem eigenen
    Thread, die Zähler entstehen aber in dessen Unter-Threads. Ein thread-lokaler
    Zustand wäre dort nicht sichtbar. Es läuft ohnehin immer nur ein Pipelinelauf.
    """
    global _active
    previous = _active
    _active = state
    try:
        yield state
    finally:
        _active = previous


def log(message: str) -> None:
    """Freitextmeldung an die Oberfläche (und immer auch ins Terminal)."""
    if _active is not None:
        _active.log(message)
    tqdm.write(message)


class _ReportingBar(tqdm):
    """``tqdm``, das jede Aktualisierung zusätzlich in den aktiven ``ProgressState`` schreibt."""

    def update(self, n: float = 1) -> Optional[bool]:  # type: ignore[override]
        result = super().update(n)
        state = _active
        if state is not None:
            state.update(str(self.desc or "Verarbeitung"), int(self.n), int(self.total or 0))
        return result

    def close(self) -> None:
        state = _active
        if state is not None and self.total:
            state.update(str(self.desc or "Verarbeitung"), int(self.total), int(self.total))
        super().close()


def progress_bar(*args: object, **kwargs: object) -> tqdm:
    """Ersatz für ``tqdm(...)`` in der Pipeline — identisches Verhalten plus Meldung."""
    return _ReportingBar(*args, **kwargs)  # type: ignore[arg-type]
