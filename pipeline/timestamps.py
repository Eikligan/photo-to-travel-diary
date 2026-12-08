from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from pipeline.exif import read_exif_datetime

# Herkunft, absteigend nach Verlässlichkeit sortiert.
SOURCE_EXIF = "exif"
SOURCE_FILENAME = "filename"
SOURCE_FILENAME_RECEIVED = "filename_received"
SOURCE_NONE = "none"

#: Quellen, die eine *Aufnahme*zeit bezeichnen und damit die Chronologie tragen dürfen.
#:
#: **Die Datei-mtime gehört hier nicht hinein.** Sie ist bei geteilten Bildern die
#: Schreibzeit des Downloads, hat aber Sekundenauflösung — eine Achse daraus sieht
#: gesund aus, ``assess_axis`` schöpft keinen Verdacht, und die Etappen folgen der
#: Schreibreihenfolge des Messengers. Siehe ``BEFUNDE.md`` P.7.
CAPTURE_SOURCES = frozenset({SOURCE_EXIF, SOURCE_FILENAME})

#: Quellen, die ein *Empfangs*datum bezeichnen: brauchbar als obere Schranke für den
#: Aufnahmezeitpunkt, unbrauchbar als Aufnahmezeitpunkt selbst.
RECEIPT_SOURCES = frozenset({SOURCE_FILENAME_RECEIVED})

# Genauigkeit des Signals in Sekunden — "second" heißt exakt, "day" heißt: der Tag
# stimmt (vermutlich), die Uhrzeit ist geraten. Stage 2 nutzt das, um zu entscheiden,
# ob ein Zeitstempel fein genug für eine Etappengrenze ist.
PRECISION_SECOND = "second"
PRECISION_DAY = "day"


@dataclass(frozen=True)
class TimeSignal:
    """Zeitstempel plus die Frage, wie sehr man ihm glauben darf."""

    value: Optional[float]  # Unix-Timestamp, ``None`` = kein Signal
    source: str = SOURCE_NONE
    precision: str = PRECISION_SECOND

    @property
    def known(self) -> bool:
        return self.value is not None

    @property
    def reliable(self) -> bool:
        """Nur EXIF ist als *Aufnahme*zeit belastbar."""
        return self.source == SOURCE_EXIF

    @property
    def is_capture(self) -> bool:
        """Bezeichnet dieses Signal einen *Aufnahme*zeitpunkt?

        Die für die Pipeline entscheidende Frage. Nur solche Signale dürfen die
        Chronologie begründen; ein Empfangsdatum (:data:`RECEIPT_SOURCES`) beschreibt
        einen anderen Vorgang und wird von Stage 2 zu ``undatiert`` herabgestuft.
        """
        return self.known and self.source in CAPTURE_SOURCES

    @property
    def is_receipt(self) -> bool:
        """Empfangs-/Downloaddatum — taugt nur als obere Schranke der Aufnahmezeit."""
        return self.known and self.source in RECEIPT_SOURCES

    def day(self) -> str:
        """Der Tag des Signals als ``YYYY-MM-DD`` — leer, wenn es kein Signal gibt."""
        if self.value is None:
            return ""
        return datetime.fromtimestamp(self.value).strftime("%Y-%m-%d")

    def as_dict(self) -> Dict[str, object]:
        return {
            "timestamp": self.value,
            "time_source": self.source,
            "time_precision": self.precision,
        }


NO_SIGNAL = TimeSignal(value=None, source=SOURCE_NONE)


# -- Dateinamensmuster -----------------------------------------------------
#
# Reihenfolge = Priorität. Muster mit Uhrzeit stehen vor reinen Datumsmustern.
# Jedes Muster liefert die Gruppen y/m/d und optional H/M/S sowie die Angabe, *welchen
# Vorgang* das Datum bezeichnet: die Aufnahme (Kamera-Apps benennen ihre Dateien nach
# dem Auslösen) oder den Empfang (Messenger benennen sie nach dem Download).

_FILENAME_PATTERNS: List[tuple] = [
    # Google Pixel:      PXL_20240817_143512345.jpg
    (re.compile(r"PXL_(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})_(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"), PRECISION_SECOND, SOURCE_FILENAME),
    # Android-Kamera:    IMG_20240817_143512.jpg / VID_20240817_143512.mp4
    (re.compile(r"(?:IMG|VID|MVIMG|PANO)[_-](?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[_-](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})"), PRECISION_SECOND, SOURCE_FILENAME),
    # Screenshots:       Screenshot_20240817-143512.png
    (re.compile(r"(?:Screenshot|Bildschirmfoto)[_-](?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})[-_](?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})", re.IGNORECASE), PRECISION_SECOND, SOURCE_FILENAME),
    # Signal:            signal-2024-08-17-14-35-12-123.jpg — Empfangszeitpunkt,
    # allerdings sekundengenau (Signal benennt nach dem Eingang der Nachricht).
    (re.compile(r"signal-(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})-(?P<H>\d{2})-(?P<M>\d{2})-(?P<S>\d{2})", re.IGNORECASE), PRECISION_SECOND, SOURCE_FILENAME_RECEIVED),
    # Generisch mit Uhrzeit: 2024-08-17 14.35.12 / 20240817_143512
    (re.compile(r"(?P<y>\d{4})[-_.]?(?P<m>\d{2})[-_.]?(?P<d>\d{2})[ _T-](?P<H>\d{2})[-_.:]?(?P<M>\d{2})[-_.:]?(?P<S>\d{2})"), PRECISION_SECOND, SOURCE_FILENAME),
    # WhatsApp:          IMG-20240817-WA0031.jpg — nur der Tag, und zwar der Empfangstag.
    (re.compile(r"(?:IMG|VID|AUD|PTT|STK)-(?P<y>\d{4})(?P<m>\d{2})(?P<d>\d{2})-WA\d+", re.IGNORECASE), PRECISION_DAY, SOURCE_FILENAME_RECEIVED),
    # Threema/Telegram-Exporte und ähnliche: photo_2024-08-17_14-35-12 wird oben
    # gefangen; hier bleibt der reine Datumsfall.
    (re.compile(r"(?<!\d)(?P<y>20\d{2})[-_.]?(?P<m>\d{2})[-_.]?(?P<d>\d{2})(?!\d)"), PRECISION_DAY, SOURCE_FILENAME),
]

# Ein Datum außerhalb dieses Fensters ist mit Sicherheit ein Fehlgriff des Regex
# (z.B. eine Auflösung "20481080" im Dateinamen), kein Aufnahmedatum.
_MIN_YEAR = 1995
_MAX_YEAR = 2100


#: Ein Aufnahmedatum in der Zukunft ist unmöglich. Die Toleranz fängt Zeitzonen- und
#: Uhrenabweichungen ab, ohne offensichtlich defekte Metadaten durchzulassen.
_FUTURE_TOLERANCE_SECONDS = 36 * 3600.0 # 36 Stunden, damit die Pipeline nicht an der Zeitzone scheitert


def is_plausible(moment: datetime, now: Optional[datetime] = None) -> bool:
    """Kann dieser Zeitpunkt eine Aufnahmezeit sein?

    Verworfen wird, was in der Zukunft liegt (falsch gestellte Kamerauhr, defektes
    EXIF) oder außerhalb des Fensters, in dem es Digitalfotos gibt. Ein verworfenes
    Signal ist kein Fehler, sondern führt zum nächsten Glied der Fallback-Kette.
    """
    if not _MIN_YEAR <= moment.year <= _MAX_YEAR:
        return False
    reference = now or datetime.now()
    return moment.timestamp() <= reference.timestamp() + _FUTURE_TOLERANCE_SECONDS


def parse_filename_datetime(name: str) -> Optional[tuple]:
    """``(datetime, precision, source)`` aus einem Dateinamen — oder ``None``.

    Bei Mustern ohne Uhrzeit wird 12:00 angenommen (Tagesmitte, damit ein geratener
    Wert nicht an einen Tagesrand rutscht) und ``precision="day"`` gemeldet. ``source``
    sagt, ob der Name die Aufnahme oder den Empfang datiert.
    """
    stem = os.path.basename(name)
    for pattern, precision, source in _FILENAME_PATTERNS:
        match = pattern.search(stem)
        if not match:
            continue
        groups = match.groupdict()
        try:
            year, month, day = int(groups["y"]), int(groups["m"]), int(groups["d"])
            if not _MIN_YEAR <= year <= _MAX_YEAR:
                continue
            if precision == PRECISION_DAY:
                moment = datetime(year, month, day, 12, 0, 0)
            else:
                moment = datetime(
                    year, month, day, int(groups["H"]), int(groups["M"]), int(groups["S"])
                )
        except (ValueError, TypeError):
            continue  # unplausible Zahlen (Monat 13, Tag 32, …) — nächstes Muster
        return moment, precision, source
    return None


def extract_time_signal(path: str) -> TimeSignal:
    """Fallback-Kette EXIF → Dateiname → kein Signal.

    Unplausible Zeitpunkte (Zukunft) werden übersprungen, statt sie weiterzureichen:
    ein Bild mit kaputtem EXIF soll auf seinen Dateinamen zurückfallen dürfen.

    Kein viertes Glied über die Datei-``mtime`` — siehe :data:`CAPTURE_SOURCES`.
    """
    moment = read_exif_datetime(path)
    if moment is not None and is_plausible(moment):
        return TimeSignal(moment.timestamp(), SOURCE_EXIF, PRECISION_SECOND)

    parsed = parse_filename_datetime(path)
    if parsed is not None:
        moment, precision, source = parsed
        if moment is not None and is_plausible(moment):
            return TimeSignal(moment.timestamp(), source, precision)

    return NO_SIGNAL


@dataclass
class TimeCoverage:
    """Wie gut ist die Sammlung überhaupt mit Zeitstempeln versorgt?

    Stage 1 und Stage 2 entscheiden anhand dieser Zahlen, ob zeitbasierte Verfahren
    (Zeitfenster-Dedup, Etappen über Zeitlücken) zulässig sind oder ob auf die
    semantischen Verfahren umgeschaltet werden muss.
    """

    total: int = 0
    by_source: Dict[str, int] = field(default_factory=dict)

    @property
    def exif(self) -> int:
        return self.by_source.get(SOURCE_EXIF, 0)

    @property
    def known(self) -> int:
        return self.total - self.by_source.get(SOURCE_NONE, 0)

    @property
    def capture(self) -> int:
        """Bilder mit einem Signal, das wirklich die Aufnahme datiert."""
        return sum(self.by_source.get(source, 0) for source in CAPTURE_SOURCES)

    @property
    def received(self) -> int:
        """Bilder, bei denen nur der Empfangszeitpunkt bekannt ist."""
        return sum(self.by_source.get(source, 0) for source in RECEIPT_SOURCES)

    @property
    def exif_ratio(self) -> float:
        return self.exif / self.total if self.total else 0.0

    @property
    def capture_ratio(self) -> float:
        return self.capture / self.total if self.total else 0.0

    @property
    def known_ratio(self) -> float:
        return self.known / self.total if self.total else 0.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "total": self.total,
            "by_source": dict(sorted(self.by_source.items())),
            "exif_ratio": round(self.exif_ratio, 4),
            "capture_ratio": round(self.capture_ratio, 4),
            "known_ratio": round(self.known_ratio, 4),
        }

    def describe(self) -> str:
        parts = [f"{count}× {source}" for source, count in sorted(self.by_source.items())]
        return f"{self.total} Bilder: " + ", ".join(parts)


def summarise(signals: Sequence[TimeSignal]) -> TimeCoverage:
    coverage = TimeCoverage(total=len(signals))
    for signal in signals:
        coverage.by_source[signal.source] = coverage.by_source.get(signal.source, 0) + 1
    return coverage


# Ab diesem Anteil echter EXIF-Zeitstempel gelten zeitbasierte Verfahren als tragfähig.
# Bewusst hoch: eine Minderheit ohne Zeit lässt sich über die semantische Zuordnung
# nachtragen, eine Mehrheit ohne Zeit macht jede Zeitachse zur Fiktion.
RELIABLE_TIME_RATIO = 1.0

MIN_CAPTURE_RATIO = 0.5


def time_is_reliable(coverage: TimeCoverage, min_ratio: float = RELIABLE_TIME_RATIO) -> bool:
    """Trägt die Sammlung eine Zeitachse? Nur EXIF zählt als echtes Aufnahmedatum."""
    return coverage.total > 0 and coverage.exif_ratio >= min_ratio

def time_is_usable(coverage: TimeCoverage, min_coverage_ratio: float = MIN_CAPTURE_RATIO) -> bool:
    """Trägt die Sammlung eine Zeitachse, die Kapitel nicht negativ beeinflusst? """
    return coverage.total > 0 and coverage.capture_ratio >= min_coverage_ratio


def sample_coverage(paths: Sequence[str], sample: int = 200) -> TimeCoverage:
    """Zeitabdeckung an einer gleichmäßigen Stichprobe schätzen.

    Für Oberflächen, die *vor* dem Lauf warnen wollen. Gleichmäßig über die sortierte
    Dateiliste gezogen, damit ein EXIF-Block am Anfang nicht verzerrt. Die maßgebliche
    Zahl bleibt die vollständige Auszählung in Stage 1.
    """
    if not paths:
        return TimeCoverage(total=0)
    if len(paths) > sample:
        step = len(paths) / sample
        paths = [paths[int(index * step)] for index in range(sample)]
    return summarise([extract_time_signal(path) for path in paths])


# -- Diagnose der Zeitachse als Ganzes -------------------------------------
#
# Die Klassifikation je Bild reicht nicht: auch echtes EXIF kann defekt sein. Der
# auffälligste Fall ist eine Sammlung, deren Zeitstempel *alle denselben Wert* tragen —
# hunderte Bilder, die angeblich in derselben Sekunde entstanden sind. Eine solche
# Achse hat keine Auflösung: sie kann keine zwei Etappen trennen und datiert die Reise
# trotzdem mit voller Bestimmtheit. Besser, sie gar nicht erst zu benutzen.

#: Ab so vielen Bildern auf exakt demselben Zeitstempel ist das kein Serienbild mehr,
#: sondern ein Metadatenfehler (eine Kamera schafft ~20 Bilder je Sekunde).
IMPLAUSIBLE_IDENTICAL = 30


@dataclass(frozen=True)
class TimeAxis:
    """Urteil über die Zeitachse einer Sammlung."""

    usable: bool
    reason: str
    capture_count: int = 0
    receipt_count: int = 0
    distinct_values: int = 0
    distinct_days: int = 0

    @property
    def single_day(self) -> bool:
        """Alle Aufnahmezeiten liegen auf einem Tag — auffällig, aber möglich."""
        return self.distinct_days == 1 and self.capture_count > 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "usable": self.usable,
            "reason": self.reason,
            "capture_count": self.capture_count,
            "receipt_count": self.receipt_count,
            "distinct_values": self.distinct_values,
            "distinct_days": self.distinct_days,
        }

    def describe(self) -> str:
        if self.usable:
            text = (
                f"{self.capture_count} Aufnahmezeiten an {self.distinct_days} Tag(en)"
            )
            return text + " — Zeitachse nutzbar."
        return {
            "no_capture_time": (
                "Kein einziges Bild trägt eine Aufnahmezeit — die vorhandenen Daten "
                "sind Empfangs-/Downloaddaten."
            ),
            "no_resolution": (
                f"Alle {self.capture_count} Zeitstempel sind identisch — die Zeitachse "
                "hat keine Auflösung und ist mit hoher Wahrscheinlichkeit defekt."
            ),
            "low_coverage": (
                f"Nur {self.capture_count} Bilder tragen eine Aufnahmezeit — zu wenige "
                "für eine Tagesgliederung. Die vorhandenen wurden deshalb nicht "
                "verwendet."
            ),
        }.get(self.reason, "Zeitachse nicht nutzbar.")


def assess_axis(
    signals: Sequence[TimeSignal], implausible_identical: int = IMPLAUSIBLE_IDENTICAL
) -> TimeAxis:
    """Prüft, ob die Aufnahmezeiten einer Sammlung eine tragfähige Chronologie ergeben.

    Nicht geprüft wird, ob die Daten *richtig* sind — das ist von außen nicht
    entscheidbar. Geprüft wird, ob sie überhaupt Information tragen.
    """
    capture = [signal for signal in signals if signal.is_capture]
    receipts = sum(1 for signal in signals if signal.is_receipt)
    if not capture:
        return TimeAxis(False, "no_capture_time", 0, receipts, 0, 0)

    values = {signal.value for signal in capture}
    days = {signal.day() for signal in capture}

    if len(capture) < MIN_CAPTURE_RATIO * len(signals):
        return TimeAxis(False, "low_coverage", len(capture), receipts, len(values), len(days))

    axis = TimeAxis(True, "ok", len(capture), receipts, len(values), len(days))

    counts: Dict[float, int] = {}
    for signal in capture:
        if signal.value is not None:
            counts[signal.value] = counts.get(signal.value, 0) + 1
    max_count = max(counts.values(), default=0)

    if max_count >= implausible_identical and max_count*2 > len(capture): # mehr als die Hälfte der Bilder auf derselben Sekunde und über dem Schwellenwert implausible_identical
        return TimeAxis(
            False, "no_resolution", len(capture), receipts, len(values), len(days)
        )
    return axis
