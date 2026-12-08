"""Pipelinelauf für die Oberfläche: im Hintergrund-Thread, mit auslesbarem Fortschritt.

Warum ein Thread: die Pipeline läuft je nach Sammlung Minuten bis Stunden. Ein
synchroner Aufruf würde Streamlits Skriptlauf so lange blockieren, dass die Seite
weder Fortschritt zeigen noch abbrechen könnte. Der Lauf wandert deshalb in einen
Thread, meldet seinen Stand über ``pipeline.progress.ProgressState`` und die
Oberfläche pollt diesen Zustand in ihrem eigenen Takt.

Die Verarbeitungslogik selbst liegt vollständig in ``pipeline/`` — dieses Modul ruft
nur ``filter_images``/``run_stage2``/``run_stage3`` in genau der Reihenfolge auf, in
der es auch ``run_pipeline.py`` tut.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from pipeline.faces import FaceSettings
from pipeline.geolocate import GeoSettings
from pipeline.landmarks import LandmarkSettings
from pipeline.progress import ProgressState, log, report_to
from pipeline.stage1 import filter_images
from pipeline.stage2 import run_stage2
from pipeline.stage3 import run_stage3

# Die Schritte in der Reihenfolge des Laufs. Die Schlüssel sind die ``desc`` der
# Fortschrittsbalken in der Pipeline — so muss hier nichts doppelt gepflegt werden.
STEP_LABELS: Dict[str, str] = {
    "Stage 1": "Filtern & Duplikate",
    "CLIP embed": "Bildmerkmale (CLIP)",
    "Gesichter": "Gesichtserkennung",
    "Captioning": "Bildbeschreibungen",
    "Narrativ": "Tagebuchtext",
}


@dataclass
class RunConfig:
    """Alles, was ein Lauf braucht — 1:1 die Optionen der CLI."""

    input_dir: str
    workdir: str = "out"
    backend: str = "offline"  # local | offline
    dedup_strategy: str = "auto"
    per_event: int = 5
    ratio: float = 0.15
    max_total: Optional[int] = None
    title: str = "Reisetagebuch"
    words_per_day: int = 180
    device: str = "auto"
    workers: int = min(8, (os.cpu_count() or 4))
    vision_model: Optional[str] = None
    text_model: Optional[str] = None
    llm_url: Optional[str] = None
    style_sample: str = ""
    faces: Optional[FaceSettings] = None
    landmarks: Optional[LandmarkSettings] = None
    geo: Optional[GeoSettings] = None

    # abgeleitete Pfade
    @property
    def filtered_dir(self) -> str:
        return os.path.join(self.workdir, "filtered_stage1")

    @property
    def report_path(self) -> str:
        return os.path.join(self.workdir, "stage1_report.csv")

    @property
    def selected_dir(self) -> str:
        return os.path.join(self.workdir, "selected_stage2")

    @property
    def selection_json(self) -> str:
        return os.path.join(self.workdir, "stage2_selection.json")

    @property
    def diary_md(self) -> str:
        return os.path.join(self.workdir, "diary.md")

    @property
    def diary_html(self) -> str:
        return os.path.join(self.workdir, "diary.html")


@dataclass
class RunResult:
    """Ergebnis eines Laufs, so wie die Oberfläche es anzeigt."""

    stage1: Dict[str, object] = field(default_factory=dict)
    selection: Dict[str, object] = field(default_factory=dict)
    narrative: Dict[str, object] = field(default_factory=dict)
    seconds: float = 0.0


class PipelineJob:
    """Ein Lauf. ``start()`` kehrt sofort zurück, der Rest passiert im Thread."""

    def __init__(self, config: RunConfig) -> None:
        self.config = config
        self.state = ProgressState()
        self.result: Optional[RunResult] = None
        self._thread: Optional[threading.Thread] = None

    # -- Steuerung ---------------------------------------------------------
    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("Dieser Lauf wurde bereits gestartet.")
        self._thread = threading.Thread(target=self._run, name="pipeline", daemon=True)
        self._thread.start()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- Ablauf ------------------------------------------------------------
    def _run(self) -> None:
        started = time.perf_counter()
        config = self.config
        result = RunResult()
        with report_to(self.state):
            try:
                os.makedirs(config.workdir, exist_ok=True)

                stage1 = filter_images(
                    input_dir=config.input_dir,
                    output_dir=config.filtered_dir,
                    report_path=config.report_path,
                    workers=config.workers,
                    dedup_strategy=config.dedup_strategy,
                )
                result.stage1 = {
                    "kept": len(stage1.kept),
                    "total": sum(stage1.counts.values()),
                    "counts": stage1.counts,
                    "strategy": stage1.strategy,
                    "phash_threshold": stage1.phash_threshold,
                    "coverage": stage1.coverage.as_dict(),
                }
                log(
                    f"Stage 1: {len(stage1.kept)} von {sum(stage1.counts.values())} Bildern "
                    f"behalten (Suche: {stage1.strategy})"
                )

                result.selection = run_stage2(
                    input_dir=config.filtered_dir,
                    output_json=config.selection_json,
                    output_dir=config.selected_dir,
                    stage1_report=(
                        config.report_path if os.path.exists(config.report_path) else None
                    ),
                    per_event=config.per_event,
                    ratio=config.ratio,
                    max_total=config.max_total,
                    caption_backend=config.backend,
                    model=config.vision_model,
                    llm_url=config.llm_url,
                    device=config.device,
                    style_sample=config.style_sample,
                    faces=config.faces,
                    landmarks=config.landmarks,
                    geo=config.geo,
                )
                log(
                    f"Stage 2: {result.selection['selected_count']} Bilder aus "
                    f"{result.selection['event_count']} Etappen ausgewählt"
                )
                marks = result.selection.get("landmarks") or {}
                if marks.get("enabled"):
                    named = ", ".join(marks.get("per_landmark", {})) or "keine"
                    log(
                        f"Wahrzeichen: {marks['images_with_landmark']} von "
                        f"{marks['images_checked']} Bildern benannt ({named})"
                    )

                result.narrative = run_stage3(
                    selection_path=config.selection_json,
                    output_markdown=config.diary_md,
                    output_html=config.diary_html,
                    backend=config.backend,
                    model=config.text_model,
                    llm_url=config.llm_url,
                    title=config.title,
                    words_per_day=config.words_per_day,
                    image_dir=config.selected_dir,
                    style_sample=config.style_sample,
                )
                log(f"Fertig: {config.diary_md}")
            except Exception as exc:  # noqa: BLE001 - der Fehler gehört in die Oberfläche
                self.state.error = f"{type(exc).__name__}: {exc}"
                self.state.log(traceback.format_exc(limit=3))
            finally:
                result.seconds = time.perf_counter() - started
                self.result = result
                self.state.done = True


def planned_steps(config: RunConfig) -> List[str]:
    """Welche Schritte dieser Lauf durchläuft — für die Anzeige der Balken."""
    steps: List[str] = ["Stage 1", "CLIP embed"]
    if config.faces is not None and config.faces.usable:
        steps.append("Gesichter")
    if config.backend == "local":
        steps.extend(["Captioning", "Narrativ"])
    return steps
