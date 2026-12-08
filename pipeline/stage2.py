from __future__ import annotations

import json
import math
import os
import sys
import time
from functools import wraps
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

from pipeline.progress import progress_bar

from pipeline import exif
from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.cluster import (
    DEFAULT_CHAPTER_DISTANCE,
    DEFAULT_SCENE_DISTANCE,
    DEFAULT_SEQUENCE_WEIGHT,
    agglomerative_average,
    centroid,
    cluster_embeddings,
    group_indices,
    sequence_aware_distance,
    unit_vector,
)
from pipeline.stage1 import (
    collect_time_signals,
    iter_images,
    prepare_output_dir,
    read_report_sharpness,
    read_report_time_signals,
)
from pipeline.timestamps import (
    NO_SIGNAL,
    PRECISION_DAY,
    SOURCE_NONE,
    MIN_CAPTURE_RATIO,
    TimeSignal,
    assess_axis,
    summarise,
    time_is_usable,
)

if TYPE_CHECKING:  # nur für die Typannotation — faces.py lädt sonst insightface
    from pipeline.faces import FaceSettings
    from pipeline.landmarks import LandmarkSettings
    from pipeline.geolocate import GeoSettings

# CLIP-Prompts (englisch, so wurde das Modell trainiert) mit deutschem Label für die
# Offline-Captions. Bewusst grob gehalten: das ist ein deterministischer Baseline-Pfad,
# kein Ersatz für ein Vision-Modell.
SUBJECT_VOCAB: List[Tuple[str, str]] = [
    ("a photo of a church or cathedral", "Kirche"),
    ("a photo of a castle or palace", "Schloss"),
    ("a photo of a historic monument or statue", "Denkmal"),
    ("a photo of an old town street with houses", "Altstadtgasse"),
    ("a photo of a city skyline", "Stadtpanorama"),
    ("a photo of a bridge", "Brücke"),
    ("a photo of a harbour with boats", "Hafen"),
    ("a photo of a beach and the sea", "Strand"),
    ("a photo of mountains", "Berge"),
    ("a photo of a forest or trees", "Wald"),
    ("a photo of a lake or river", "Gewässer"),
    ("a photo of a park or garden with flowers", "Park"),
    ("a photo of a desert or dry landscape", "Trockenlandschaft"),
    ("a photo of snow and ice", "Schneelandschaft"),
    ("a photo of a museum or gallery interior", "Museum"),
    ("a photo of a church interior with columns", "Innenraum einer Kirche"),
    ("a photo of a market or shops", "Markt"),
    ("a photo of a restaurant table with food", "Essen"),
    ("a photo of people posing for the camera", "Gruppenfoto"),
    ("a close-up portrait of a person", "Porträt"),
    ("a photo of an animal", "Tier"),
    ("a photo of a car or a road", "Straße"),
    ("a photo of a train or a train station", "Bahnhof"),
    ("a photo of an airplane or an airport", "Flughafen"),
    ("a photo of a hotel room or apartment interior", "Unterkunft"),
    ("a photo of a fountain or a square", "Platz mit Brunnen"),
    ("a photo of ruins or an archaeological site", "Ruinen"),
    ("a photo of a sunset or sunrise sky", "Sonnenuntergang"),
    ("a photo of a night scene with lights", "Nachtaufnahme"),
    ("a photo of a document, sign or text", "Schild oder Text"),
]

SETTING_VOCAB: List[Tuple[str, str]] = [
    ("an outdoor photo taken outside", "draußen"),
    ("an indoor photo taken inside a building", "drinnen"),
]

LIGHT_VOCAB: List[Tuple[str, str]] = [
    ("a photo taken in bright daylight", "Tageslicht"),
    ("a photo taken at night in the dark", "Nacht"),
    ("a photo taken at sunset in warm light", "Abendlicht"),
]


@dataclass
class Timings:
    seconds: Dict[str, float] = field(default_factory=dict)

    def time_decorator(self, function) -> Callable:
        @wraps(function)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = function(*args, **kwargs)
            elapsed = time.perf_counter() - start

            name = function.__name__.lstrip("_")
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed
            return result
        return wrapper

    def reset(self) -> None:
        self.seconds.clear()


timings = Timings()


@dataclass
class ImageRecord:
    path: str
    file: str
    timestamp: Optional[float] = None
    iso: str = ""
    day: str = ""
    time_source: str = SOURCE_NONE
    time_precision: str = ""
    #: Tag, an dem die Datei *empfangen* wurde (Messenger-Dateiname). Obere Schranke
    #: für die Aufnahme, ausdrücklich kein Aufnahmedatum — siehe ``apply_time_policy``.
    received: str = ""
    #: Aufnahmezeit, die als unbrauchbar verworfen wurde (defekte Zeitachse). Steht nur
    #: zur Nachvollziehbarkeit im Report und geht nicht in die Erzählung ein.
    discarded_time: str = ""
    sharpness: float = 0.0
    centrality: float = 0.0
    quality: float = 0.0
    score: float = 0.0
    selected: bool = False
    caption: str = ""
    tags: List[str] = field(default_factory=list)
    scene: str = ""
    people: List[str] = field(default_factory=list)
    #: Von CLIP zugeordnetes Wahrzeichen (siehe ``pipeline.landmarks``); leer, wenn
    #: die Zuordnung zu unsicher war oder die Erkennung aus ist.
    landmark: List[str] = field(default_factory=list)

    @property
    def dated(self) -> bool:
        return self.timestamp is not None

    def set_time(self, timestamp: Optional[float], source: str, precision: str = "") -> None:
        """Zeit setzen und die abgeleiteten Felder (ISO, Tag) mitziehen."""
        self.timestamp = timestamp
        self.time_source = source
        self.time_precision = precision
        if timestamp is None:
            self.iso, self.day = "", ""
        else:
            moment = datetime.fromtimestamp(timestamp)
            self.iso = moment.isoformat(timespec="seconds")
            self.day = moment.strftime("%Y-%m-%d")

    def demote_to_undated(self, keep_as: str) -> None:
        """Das Zeitsignal aus der Chronologie nehmen, ohne es wegzuwerfen.

        ``keep_as="received"`` für Empfangsdaten (bleiben als obere Schranke erhalten),
        ``keep_as="discarded"`` für verworfene, unbrauchbare Aufnahmezeiten. Die
        Herkunft (``time_source``) bleibt stehen — im Report soll ablesbar sein,
        *warum* ein Bild undatiert ist.
        """
        if self.timestamp is None:
            return
        moment = datetime.fromtimestamp(self.timestamp)
        if keep_as == "received":
            self.received = moment.strftime("%Y-%m-%d")
        else:
            self.discarded_time = moment.isoformat(timespec="seconds")
        source = self.time_source
        self.set_time(None, source, self.time_precision)

    def to_json(self) -> Dict[str, object]:
        data = asdict(self)
        data.pop("selected", None)
        return data


@dataclass
class Event:
    event_id: int
    day: str
    images: List[ImageRecord] = field(default_factory=list)
    #: Woher die Gruppierung stammt: ``time`` (Zeitlücke/GPS) oder ``scene``
    #: (CLIP-Cluster, weil kein Zeitsignal vorlag).
    origin: str = "time"
    #: Kapitel, dem eine undatierte Etappe angehört (0 = keins). Übernimmt die
    #: Gliederungsrolle des Tages, wenn es keine Zeitachse gibt.
    chapter: int = 0

    @property
    def undated(self) -> bool:
        """Kein Bild dieser Etappe hat ein Zeitsignal — sie hat keinen Platz im Kalender."""
        return not any(img.dated for img in self.images)

    def _stamps(self) -> List[float]:
        return [img.timestamp for img in self.images if img.timestamp is not None]

    @property
    def start(self) -> Optional[float]:
        stamps = self._stamps()
        return min(stamps) if stamps else None

    @property
    def end(self) -> Optional[float]:
        stamps = self._stamps()
        return max(stamps) if stamps else None

    def selected(self) -> List[ImageRecord]:
        return [img for img in self.images if img.selected]

    @property
    def received_range(self) -> List[str]:
        """``[frühester, spätester]`` Empfangstag der Bilder — ``[]``, wenn unbekannt.

        Für eine undatierte Etappe ist das die einzige belastbare Zeitaussage: die
        Aufnahmen liegen *spätestens* an diesem Tag.
        """
        days = sorted({img.received for img in self.images if img.received})
        return [days[0], days[-1]] if days else []

    def to_json(self) -> Dict[str, object]:
        start, end = self.start, self.end
        return {
            "event_id": self.event_id,
            "day": self.day,
            "origin": self.origin,
            "chapter": self.chapter,
            "undated": self.undated,
            "received_range": self.received_range,
            "start": datetime.fromtimestamp(start).isoformat(timespec="seconds") if start else "",
            "end": datetime.fromtimestamp(end).isoformat(timespec="seconds") if end else "",
            "image_count": len(self.images),
            "selected": [img.to_json() for img in self.selected()],
        }


# -- Schritt 1: Events -----------------------------------------------------


def build_records(
    paths: Sequence[str],
    sharpness_by_file: Dict[str, float],
    signals_by_file: Dict[str, TimeSignal],
) -> List[ImageRecord]:
    """Pfade, Zeitsignale und Schärfe zu ``ImageRecord``s zusammensetzen.

    Liest **nichts** selbst von der Platte: die Zeitsignale bestimmt der Aufrufer.
    Sonst gäbe es zwei Stellen, an denen eine Zeitachse entstehen kann, und der
    Aufrufstelle sähe man nicht an, welche gilt. Ein Dateiname ohne Eintrag in
    ``signals_by_file`` bekommt ``NO_SIGNAL`` — nicht heimlich nachgelesen.
    """
    records: List[ImageRecord] = []
    for path in paths:
        name = os.path.basename(path)
        signal = signals_by_file.get(name, NO_SIGNAL)
        record = ImageRecord(
            path=path,
            file=name,
            sharpness=sharpness_by_file.get(name, 0.0),
        )
        record.set_time(signal.value, signal.source, signal.precision)
        records.append(record)
    # Bilder ohne Zeitsignal ans Ende, dort nach Dateiname — sie bekommen ihre
    # Ordnung erst über das semantische Clustering.
    records.sort(key=lambda r: (r.timestamp is None, r.timestamp or 0.0, r.file))
    return records


def apply_time_policy(records: Sequence[ImageRecord]) -> Dict[str, object]:
    """Entscheidet, welche Zeitsignale die Chronologie tragen dürfen.

    Regel: **die Erzählung wird nur auf Aufnahmezeiten gebaut.** Zwei Sorten fallen
    heraus — Empfangsdaten (bleiben als ``received`` obere Schranke) und Zeitachsen ohne
    Auflösung (``timestamps.assess_axis``). Der Rest geht in ``cluster_events_hybrid``.

    **Es gibt bewusst keinen Schalter, der Empfangsdaten doch gelten lässt.** Sie tragen
    nur ein Datum, keine Uhrzeit — alle Bilder eines Tages lägen auf demselben
    Zeitstempel, und die Etappenbildung braucht Abstände *innerhalb* des Tages.
    ``BEFUNDE.md`` P.7.
    """
    def signals() -> List[TimeSignal]:
        """Die Zeitsignale in ihrem aktuellen Stand."""
        return [
            TimeSignal(record.timestamp, record.time_source, record.time_precision)
            for record in records
        ]

    axis_before = assess_axis(signals())

    demoted_received = 0
    for record in records:
        if TimeSignal(record.timestamp, record.time_source, record.time_precision).is_receipt:
            record.demote_to_undated("received")
            demoted_received += 1

    # Erst nach dem Herausnehmen der Empfangsdaten lässt sich beurteilen, ob die
    # *verbliebene* Achse trägt.
    axis = assess_axis(signals())

    discarded = 0
    if not axis.usable and axis.reason in ("no_resolution", "low_coverage"):
        for record in records:
            if record.timestamp is not None:
                record.demote_to_undated("discarded")
                discarded += 1

    received_days = sorted({r.received for r in records if r.received})
    return {
        "axis": axis.as_dict(),
        "axis_before_policy": axis_before.as_dict(),
        "usable": axis.usable,
        "note": axis.describe(),
        "demoted_received": demoted_received,
        "discarded_unusable": discarded,
        # Spanne der Empfangsdaten: die einzige belastbare Aussage über den Zeitraum,
        # wenn keine Aufnahmezeit vorliegt („aufgenommen spätestens am …“).
        "received_days": received_days[:1] + received_days[-1:] if received_days else [],
        "single_day_warning": axis.usable and axis.single_day and axis.capture_count > 1,
    }


def cluster_events(records: Sequence[ImageRecord], gap_minutes: float = 90.0) -> List[Event]:
    """Zeitlich zusammenhängende Aufnahmen zu Events gruppieren.

    Erwartet ausschließlich Records **mit** Zeitstempel; Bilder ohne Zeitsignal
    behandelt ``cluster_events_hybrid``.
    """
    events: List[Event] = []
    gap_seconds = gap_minutes * 60.0
    for record in records:
        if record.timestamp is None:
            continue
        start_new = True
        if events:
            previous = events[-1].images[-1]
            same_day = previous.day == record.day
            if record.timestamp is None:
                raise ValueError(f"Record {record.path} has no timestamp")
            close_in_time = record.timestamp - previous.timestamp <= gap_seconds
            start_new = not (same_day and close_in_time)
        if start_new:
            events.append(Event(event_id=len(events) + 1, day=record.day, origin="time"))
        events[-1].images.append(record)
    return events


# Kosinus-Distanz, bis zu der eine undatierte Szenengruppe noch einer datierten Etappe
# zugeschlagen wird. Bewusst großzügiger als ``DEFAULT_SCENE_DISTANCE``: verglichen
# werden hier zwei *Zentroide*, und der Zentroid einer inhaltlich breiten Etappe liegt
# naturgemäß weiter von allem entfernt als ein einzelnes Bild.
DEFAULT_ASSIGN_DISTANCE = 0.20


@timings.time_decorator
def cluster_events_hybrid(
    records: Sequence[ImageRecord],
    embeddings: Dict[str, np.ndarray],
    gap_minutes: float = 90.0,
    scene_distance: float = DEFAULT_SCENE_DISTANCE,
    assign_distance: float = DEFAULT_ASSIGN_DISTANCE,
) -> List[Event]:
    """Etappen aus Zeit **und** Bildinhalt — je nachdem, was die Sammlung hergibt.

    Drei Fälle, die sich aus den Daten ergeben:

    1. **alles datiert** — Etappen aus Zeitlücken.
    2. **nichts datiert** — Etappen vollständig aus den CLIP-Clustern, erklärtermaßen
       *ungeordnet*.
    3. **gemischt** (Regelfall) — die datierten Bilder bilden das Gerüst, undatierte
       Szenengruppen werden ihrer ähnlichsten Etappe zugeschlagen (``assign_distance``);
       passt keine, bleiben sie eine eigene undatierte Etappe.

    Ein zugeschlagenes Bild erbt die **Median**-Zeit seiner Etappe, markiert als
    ``time_source="inferred"``. Die Markierung geht bis in den Prompt von Stage 3 —
    aus einer Schätzung darf nirgends unbemerkt eine Tatsache werden.
    """
    dated = [record for record in records if record.dated]
    undated = [record for record in records if not record.dated]

    events = cluster_events(dated, gap_minutes=gap_minutes)
    if not undated:
        return events

    # --- undatierte Bilder semantisch gruppieren --------------------------
    usable = [record for record in undated if record.path in embeddings]
    orphans = [record for record in undated if record.path not in embeddings]

    groups: List[List[ImageRecord]] = []
    if usable:
        matrix = np.stack([embeddings[record.path] for record in usable])
        labels = cluster_embeddings(matrix, threshold=scene_distance)
        groups = [[usable[i] for i in indices] for indices in group_indices(labels)]
    if orphans:
        # Ohne Embedding gibt es kein Signal — sie bleiben als eine Restgruppe zusammen.
        groups.append(orphans)

    event_centroids: List[Optional[np.ndarray]] = []
    for event in events:
        vectors = [embeddings[img.path] for img in event.images if img.path in embeddings]
        if vectors:
            event_centroids.append(unit_vector(np.mean(vectors, axis=0)))
        else:
            event_centroids.append(None)

    extra: List[Event] = []
    for group in groups:
        vectors = [embeddings[record.path] for record in group if record.path in embeddings]
        target: Optional[int] = None
        if vectors and events:
            centre = unit_vector(np.mean(vectors, axis=0))
            best_distance = assign_distance
            for index, event_centre in enumerate(event_centroids):
                if event_centre is None:
                    continue
                distance = 1.0 - float(np.dot(centre, event_centre))
                if distance <= best_distance:
                    best_distance, target = distance, index

        if target is None:
            extra.append(Event(event_id=0, day="", origin="scene", images=list(group)))
            continue

        event = events[target]
        stamps = sorted(img.timestamp for img in event.images if img.timestamp is not None)
        inferred = stamps[len(stamps) // 2] if stamps else None
        for record in group:
            record.set_time(inferred, "inferred", PRECISION_DAY)
            record.day = event.day  # der Tag der Etappe, nicht der aus dem Zeitstempel
            event.images.append(record)

    # Innerhalb einer Etappe bleiben echte Zeitstempel vorn; zugeschlagene Bilder
    # folgen in Dateinamensreihenfolge.
    for event in events:
        event.images.sort(
            key=lambda r: (r.time_source == "inferred", r.timestamp or 0.0, r.file)
        )

    events.extend(extra)
    for number, event in enumerate(events, start=1):
        event.event_id = number
    return events


#: Kapitel unter dieser Bildzahl werden an ihren Nachbarn angehängt (siehe
#: ``_merge_tiny_chapters``). 1 schaltet das Zusammenfassen ab.
DEFAULT_MIN_CHAPTER_IMAGES = 4

#: Mindestzahl Bilder je *Tagebuchabschnitt* — Tag bei datierten Sammlungen, sonst
#: Kapitel. Untergrenze, kein Ziel: ein Abschnitt mit mehr Material bekommt weiterhin
#: mehr.
#:
#: Vorher war dieser Boden fest 1. Beim Kürzen auf ``max_total`` schützte die globale
#: Bremse je Abschnitt genau ein Bild und verteilte den Rest nach globalem Score — ein
#: Kapitel, dessen Bilder durchweg schwach punkten, bestand im Tagebuch damit aus einem
#: einzigen Foto (gemessen auf ``real_data``: 2 der 5 Kapitel, bei 10 bzw. 13
#: vorhandenen Fotos). Das ist auch für den Text die schlechteste Ausgangslage:
#: ``stage3._chapter_length`` verlangt dann „einen bis zwei Sätze“ zu einer einzigen
#: Bildbeschreibung.
#:
#: Der Boden gilt nur, soweit der Abschnitt überhaupt so viele Bilder hat.
DEFAULT_MIN_PER_SECTION = 5

#: Anteil der Sammlung, der höchstens captioniert wird, wenn ``max_total`` nicht
#: gesetzt ist — die globale Bremse, die vorher fehlte.
#:
#: Ohne sie ergibt sich die Zahl der Vision-Requests allein aus der Zahl der Etappen,
#: und die hängt an ``scene_distance``. Auf ``real_data`` zerfielen 905 Bilder in 473
#: Etappen (304 davon aus einem einzigen Bild), so dass 493 Bilder — 54 % der Sammlung —
#: an das Modell gingen und die teuerste Stufe 12 der 16 Minuten Laufzeit ausmachte.
#: Die Auswahl, das Herzstück von Stage 2, lief dabei für 96 % der Etappen ins Leere:
#: bei einem Kandidaten gibt es nichts auszuwählen.
#:
#: 15 % ist die Größenordnung, die ein lesbares Tagebuch trägt (bei 905 Bildern rund
#: 136 statt 493). ``--max-total`` sticht den Wert, ``--max-total 0`` schaltet die
#: Bremse ab.
DEFAULT_MAX_TOTAL_RATIO = 0.15

#: Untergrenze der Bremse — bei kleinen Sammlungen soll der Anteil nicht dazu führen,
#: dass fast nichts übrig bleibt.
DEFAULT_MAX_TOTAL_FLOOR = 30


def _filename_ranks(events: Sequence[Event]) -> Dict[str, int]:
    """Rang jedes Dateinamens in der sortierten Gesamtliste — die Teilungsreihenfolge.

    Bewusst der *Rang* und nicht die Zahl aus dem Namen: er funktioniert für jedes
    Schema, das monoton mit dem Empfang wächst, nicht nur für ``…-WA0031``.

    **Nur eine Quelle für diese Ordnung.** ``_order_chapters_by_sequence`` und
    ``_sequence_positions`` müssen dieselbe erzeugen — sonst sortiert die eine Stelle
    die Kapitel anders als die andere die Etappen darin, und das Tagebuch springt.
    """
    return {
        name: index
        for index, name in enumerate(
            sorted({img.file for event in events for img in event.images})
        )
    }


def _sequence_positions(events: Sequence[Event]) -> List[float]:
    """Position jeder Etappe in der Teilungsreihenfolge (Median über ihre Bilder)."""
    ranks = _filename_ranks(events)
    return [
        float(np.median([ranks[img.file] for img in event.images])) if event.images else 0.0
        for event in events
    ]


@timings.time_decorator
def assign_chapters(
    events: Sequence[Event],
    embeddings: Dict[str, np.ndarray],
    chapter_distance: float = DEFAULT_CHAPTER_DISTANCE,
    sequence_weight: float = DEFAULT_SEQUENCE_WEIGHT,
    min_chapter_images: int = DEFAULT_MIN_CHAPTER_IMAGES,
) -> int:
    """Fasst undatierte Etappen zu Kapiteln zusammen; liefert deren Anzahl.

    Zweiter Clustering-Durchgang über die *Etappenzentroide* mit gröberer Schwelle: die
    feinen Szenencluster sind als Etappen richtig, als Gliederung einer Sammlung zu
    klein. Die Distanz mischt Bildähnlichkeit mit der Teilungsreihenfolge
    (``cluster.sequence_aware_distance``) — reine Ähnlichkeit mischte Aufnahmen über die
    halbe Sammlung in dasselbe Kapitel.

    **Kapitel werden nicht nach Größe zerlegt.** Eine Zwangsteilung kappt den Gewinn der
    kalibrierten Schwelle weg (F1 0,463 gegen 0,973, ``BEFUNDE.md`` N.5); gegen zu lange
    Texte wirkt ``stage3._chapter_length``.

    Datierte Etappen bleiben unberührt — sie haben mit dem Tag bereits eine Klammer.
    """
    undated = [event for event in events if event.undated]
    if not undated:
        return 0

    vectors: List[np.ndarray] = []
    usable: List[Event] = []
    for event in undated:
        known = [embeddings[img.path] for img in event.images if img.path in embeddings]
        if not known:
            continue
        matrix = np.stack(known)
        centre = centroid(matrix, range(len(known)))
        if centre is not None:
            vectors.append(centre)
            usable.append(event)

    if not vectors:
        for event in undated:
            event.chapter = 1
        return 1

    matrix = np.stack(vectors)
    positions = _sequence_positions(usable)
    labels = agglomerative_average(
        sequence_aware_distance(matrix, positions, weight=sequence_weight),
        chapter_distance,
    )
    labels = _merge_tiny_chapters(labels, positions, usable, min_chapter_images)
    for event, label in zip(usable, labels):
        event.chapter = int(label) + 1
    count = int(labels.max()) + 1
    # Etappen ohne Embedding bekommen ein eigenes, letztes Kapitel.
    leftover = [event for event in undated if event.chapter == 0]
    if leftover:
        count += 1
        for event in leftover:
            event.chapter = count

    _order_chapters_by_sequence(undated, count)
    return count


def _merge_tiny_chapters(
    labels: np.ndarray,
    positions: Sequence[float],
    events: Sequence[Event],
    min_images: int,
) -> np.ndarray:
    """Hängt zu kleine Kapitel an ihren Nachbarn in der Teilungsreihenfolge an.

    Ein Kapitel aus einem einzigen Foto zwingt das Modell zum Erfinden. Solche Splitter
    entstehen zwangsläufig bei einer Schwelle, die fein genug ist, um große Kapitel zu
    trennen.

    Angehängt wird an das *in der Reihenfolge* nächste Kapitel, **nicht** an das
    inhaltlich ähnlichste: ein Einzelbild, das inhaltlich zu einem entfernten Kapitel
    passt, ist genau der Fall, den die Reihenfolge-Distanz auseinandergehalten hat.
    """
    if min_images <= 1:
        return labels
    result = labels.copy()
    sizes: Dict[int, int] = {}
    spots: Dict[int, List[float]] = {}
    for index, label in enumerate(result):
        key = int(label)
        sizes[key] = sizes.get(key, 0) + len(events[index].images)
        spots.setdefault(key, []).append(positions[index])
    big = [key for key, size in sizes.items() if size >= min_images]
    if not big:
        return labels
    centres = {key: float(np.median(spots[key])) for key in sizes}
    remap = {
        key: min(big, key=lambda other: abs(centres[other] - centres[key]))
        for key, size in sizes.items()
        if size < min_images
    }
    if not remap:
        return labels
    for index, label in enumerate(result):
        result[index] = remap.get(int(label), int(label))
    # Labels wieder lückenlos machen, damit ``labels.max() + 1`` die Kapitelzahl bleibt.
    order = {old: new for new, old in enumerate(sorted({int(x) for x in result}))}
    return np.array([order[int(x)] for x in result], dtype=np.int64)


def sort_undated_events(events: List[Event]) -> None:
    """Bringt undatierte Etappen in Dateinamensreihenfolge — innerhalb ihres Kapitels.

    Kapitel (``_order_chapters_by_sequence``) und Bilder innerhalb einer Etappe sind
    bereits geordnet; dazwischen standen die Etappen in der Reihenfolge des Clusterings.
    Auf ``real_data`` war das in 11 von 64 Kapiteln sichtbar durcheinander.

    Der Dateiname ist **kein Aufnahmedatum**, nur eine Reihenfolge — die Ausgabe weist
    ihn als „Reihenfolge des Teilens“ aus. Datierte Etappen bleiben unangetastet.
    """
    if not any(event.undated for event in events):
        return
    dated = [event for event in events if not event.undated]
    undated = [event for event in events if event.undated]
    def first_shown(event: Event) -> str:
        # Maßgeblich ist das erste *ausgewählte* Bild: das ist es, was im Tagebuch
        # steht. Vor der Auswahl (oder wenn eine Etappe nichts beisteuert) zählt das
        # kleinste Bild der Etappe.
        chosen = [img.file for img in event.images if img.selected]
        return min(chosen or [img.file for img in event.images], default="")

    undated.sort(key=lambda event: (event.chapter, first_shown(event)))
    events[:] = dated + undated
    for number, event in enumerate(events, start=1):
        event.event_id = number


def _order_chapters_by_sequence(undated: Sequence[Event], count: int) -> None:
    """Nummeriert die Kapitel in der Reihenfolge, in der die Bilder geteilt wurden.

    Der Zähler im Dateinamen (``…-WA0001``, ``…-WA0002``) ist streng monoton mit dem
    Empfang — die einzige Ordnungsinformation, die ein Messenger-Export enthält.

    Ausdrücklich **kein** Datum: daraus folgt kein Aufnahmetag und kein Abstand zwischen
    zwei Bildern. Genutzt nur zum Sortieren der Kapitel.
    """
    position = _filename_ranks(undated)
    medians: Dict[int, float] = {}
    for chapter in range(1, count + 1):
        spots = [
            position[img.file]
            for event in undated
            if event.chapter == chapter
            for img in event.images
        ]
        medians[chapter] = float(np.median(spots)) if spots else float("inf")

    renumber = {
        old: new
        for new, old in enumerate(sorted(medians, key=lambda c: (medians[c], c)), start=1)
    }
    for event in undated:
        event.chapter = renumber.get(event.chapter, event.chapter)


# -- Schritt 2: Auswahl ----------------------------------------------------


def _scale_to_unit_range(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return np.full_like(values, 0.5)
    return (values - low) / (high - low)


@timings.time_decorator
def select_representatives(
    event: Event,
    embeddings: Dict[str, np.ndarray],
    per_event: int = 3,
    ratio: float = 0.15,
    min_per_event: int = 1,
    quality_weight: float = 0.35,
    diversity_weight: float = 0.5,
) -> None:
    """Markiert die Repräsentanten eines Events (greedy MMR über Zentralität + Qualität)."""
    images = [img for img in event.images if img.path in embeddings]
    if not images:
        for img in event.images[:min_per_event]:
            img.selected = True
        return

    matrix = np.stack([embeddings[img.path] for img in images])
    centroid = unit_vector(matrix.mean(axis=0))
    centrality = matrix @ centroid
    quality = _scale_to_unit_range(np.log1p(np.array([max(0.0, img.sharpness) for img in images])))
    relevance = (1.0 - quality_weight) * _scale_to_unit_range(centrality) + quality_weight * quality

    for img, cen, qual, rel in zip(images, centrality, quality, relevance):
        img.centrality = float(cen)
        img.quality = float(qual)
        img.score = float(rel)

    budget = max(min_per_event, min(per_event, int(math.ceil(len(images) * ratio))))
    budget = min(budget, len(images))

    similarity = matrix @ matrix.T
    chosen: List[int] = []
    remaining = set(range(len(images)))
    while len(chosen) < budget and remaining:
        best_idx, best_value = None, -math.inf
        for idx in remaining:
            penalty = max((similarity[idx][c] for c in chosen), default=0.0)
            value = relevance[idx] - diversity_weight * penalty
            if value > best_value:
                best_idx, best_value = idx, value
        assert best_idx is not None
        chosen.append(best_idx)
        remaining.discard(best_idx)

    for idx in chosen:
        images[idx].selected = True


#: Ab dieser Sammlungsgröße wird bei fehlender Zeitachse *nachgefragt* statt nur
#: gewarnt. Unterhalb davon ist die Gliederung überschaubar genug, dass ein Blick in
#: die Ausgabe schneller geht als eine Rückfrage.
UNDATED_CONFIRM_THRESHOLD = 200


def undated_warning(image_count: int) -> str:
    """Der Text, der eine Sammlung ohne Aufnahmezeiten begleitet.

    Steht hier und nicht in den CLIs, damit Konsole, UI und Tagebuchkopf dieselbe
    Aussage machen. Die Zahlen stammen aus der Ablation (``BEFUNDE.md`` K.3/K.6) und
    sind bewusst genannt: „könnte falsch sein“ ohne Größenordnung hilft niemandem.
    """
    return (
        f"[warnung] {image_count} Bilder ohne verwertbare Aufnahmezeit.\n"
        "  Das Tagebuch wird NICHT nach Tagen gegliedert. Die Kapitel entstehen aus\n"
        "  Bildinhalt und Teilungsreihenfolge, sie sind eine Vermutung und müssen dem\n"
        "  tatsächlichen Ausflug nicht entsprechen: ein Kapitel kann Bilder mehrerer\n"
        "  Tage zusammenfassen oder einen Tag zerlegen.\n"
        "  Empfohlen ist eine Sammlung mit EXIF-Aufnahmezeiten."
    )


def confirm_on_tty() -> bool:
    """Rückfrage, aber nur an einem echten Terminal.

    Für ``run_stage2(confirm=…)``. Ohne TTY (Skript, Hintergrund-Thread, Test) gibt es
    keine Rückfrage, sondern ein Ja — sonst hinge der Lauf an einer Eingabe, die niemand
    sieht. Die Warnung hat ``run_stage2`` bereits gedruckt, deshalb kein Argument.
    """
    if not sys.stdin.isatty():
        return True
    try:
        answer = input("  Trotzdem fortfahren? [j/N] ").strip().lower()
    except EOFError:
        return True
    return answer in {"j", "ja", "y", "yes"}


def _section_floor(events: Sequence[Event], min_per_section: int) -> List[ImageRecord]:
    """Die Bilder, die je Tagebuchabschnitt auf jeden Fall stehen bleiben.

    Abschnitt ist der Tag, ohne Zeitachse das Kapitel — nicht die Etappe.

    Aufgefüllt wird **reihum über die Etappen**, nicht nach Score: ``score`` ist
    innerhalb einer Etappe normiert, die globalen Top-3 stammen sonst aus derselben
    Etappe und zeigen dieselbe Szene aus drei Winkeln — genau das, was MMR innerhalb
    der Etappe schon vermeidet.
    """
    if min_per_section <= 1:
        return [img for event in events for img in event.selected()]

    sections: Dict[object, List[Event]] = {}
    for event in events:
        sections.setdefault(event.day or ("chapter", event.chapter), []).append(event)

    def by_score(images: Iterable[ImageRecord]) -> List[ImageRecord]:
        return sorted(images, key=lambda i: i.score, reverse=True)

    floor: List[ImageRecord] = []
    for members in sections.values():
        chosen = by_score(img for event in members for img in event.selected())
        available = sum(len(event.images) for event in members)
        target = min(min_per_section, available)
        if len(chosen) >= target:
            floor.extend(chosen[:target])
            continue

        picked = list(chosen)
        pools = [by_score(img for img in event.images if not img.selected) for event in members]
        while len(picked) < target and any(pools):
            for pool in pools:
                if len(picked) >= target:
                    break
                if pool:
                    picked.append(pool.pop(0))
        floor.extend(picked)
    return floor


# -- Schritt 3: Captions ---------------------------------------------------


def caption_offline(
    encoder: ClipEncoder,
    records: Sequence[ImageRecord],
    embeddings: Dict[str, np.ndarray],
) -> None:
    """Deterministische Captions per CLIP-Zero-Shot gegen ein festes Vokabular."""
    if not records:
        return
    vocabularies = [SUBJECT_VOCAB, SETTING_VOCAB, LIGHT_VOCAB]
    text_matrices = [
        encoder.encode_texts([prompt for prompt, _ in vocab]) for vocab in vocabularies
    ]

    for record in records:
        vector = embeddings.get(record.path)
        if vector is None:
            record.caption = "Foto ohne auswertbaren Bildinhalt"
            record.scene = "sonstiges"
            continue
        subject_scores = text_matrices[0] @ vector
        order = np.argsort(-subject_scores)[:3]
        subjects = [SUBJECT_VOCAB[i][1] for i in order]
        setting = SETTING_VOCAB[int(np.argmax(text_matrices[1] @ vector))][1]
        light = LIGHT_VOCAB[int(np.argmax(text_matrices[2] @ vector))][1]
        record.caption = f"{subjects[0]} ({setting}, {light})"
        # Das erkannte Wahrzeichen gehört in den sichtbaren Text, sonst ist es im
        # Offline-Pfad umsonst bestimmt worden: der Modellpfad schmuggelt es über den
        # Prompt-Hinweis in die Caption, hier gibt es keinen Prompt. Angehängt statt
        # eingebaut, weil jede Einbettung („Denkmal bei X“) für einen Teil der Fälle
        # grammatisch danebenläge.
        valid_landmarks = [name for name in (record.landmark or []) if name]
        if valid_landmarks:
            record.caption += f" — mögliche Orte: {', '.join(valid_landmarks)}"
        record.tags = subjects + [setting, light]
        record.scene = subjects[0]


def caption_with_model(
    records: Sequence[ImageRecord],
    backend: object,
    caption_fn,
    workers: int = 4,
    progress: bool = True,
    style_sample: str = "",
) -> Dict[str, int]:
    """Captions per Vision-Modell: ein Request pro Bild, parallel, mit Inhalts-Cache.

    ``backend``/``caption_fn`` kommen aus ``pipeline.localllm`` — dem einzigen
    Modell-Backend. Die Trennung bleibt, weil sie den Aufruf testbar hält.
    """
    bar = progress_bar(total=len(records), desc="Captioning", unit="img", disable=not progress)

    def run(record: ImageRecord) -> None:
        hint = ""
        # Das Wahrzeichen kommt aus einem Schwellwertvergleich mit Marge und geht als
        # Kandidat in den Prompt — ausdrücklich mit Ausweg („oder keines dieser Orte“),
        # weil der Vergleich keine kalibrierte Wahrscheinlichkeit liefert. Ob das
        # gegenüber einem Namen aus dem Vision-Modell besser abschneidet, ist nicht
        # gemessen.
        valid_landmarks = [name for name in (record.landmark or []) if name]
        if valid_landmarks:
            hint = f"{hint}; " if hint else ""
            hint += f"Mögliche Orte/Wahrzeichen: {', '.join(valid_landmarks)} oder keines dieser Orte"
        try:
            payload = caption_fn(
                backend,
                record.path,
                hint=hint,
                style_sample=style_sample,
                people=record.people,
            )
            record.caption = str(payload.get("caption", "")).strip()
            record.tags = [str(t) for t in payload.get("tags", [])][:6]
            record.scene = str(payload.get("scene", ""))
        except Exception as exc:  # noqa: BLE001 - ein Bild darf den Lauf nicht abbrechen
            record.caption = ""
            record.tags = ["ohne_caption"]
            record.scene = "sonstiges"
            tqdm.write(f"[caption] übersprungen ({record.file}): {exc}")
        finally:
            bar.update(1)

    try:
        if workers <= 1:
            for record in records:
                run(record)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run, records))
    finally:
        bar.close()
    return backend.usage.as_dict()  # type: ignore[attr-defined]


# -- Orchestrierung --------------------------------------------------------


@timings.time_decorator
def _detect_faces(
    selected: Sequence[ImageRecord], faces: Optional["FaceSettings"], progress: bool
) -> Dict[str, object]:
    """Gesichter nur auf den ausgewählten Bildern — wie beim Captioning sieht das teure
    Modell nur den Bruchteil der Sammlung, der es ins Tagebuch schafft."""
    if faces is None or not faces.usable:
        return {"enabled": False}
    from pipeline import faces as facemod

    results = facemod.analyse_images(
        [record.path for record in selected], faces, progress=progress
    )
    for record in selected:
        found = results.get(record.path)
        if found:
            record.people = found.names
    return {
        "enabled": True,
        "threshold": faces.resolved_threshold(),
        "images_analysed": len(results),
        "faces_detected": sum(item.faces for item in results.values()),
        "images_with_known_people": sum(1 for record in selected if record.people),
        "per_person": {
            name: sum(1 for record in selected if name in record.people)
            for name in sorted({n for record in selected for n in record.people})
        },
    }


@timings.time_decorator
def _name_landmarks(
    encoder: ClipEncoder,
    selected: Sequence[ImageRecord],
    embeddings: Dict[str, np.ndarray],
    raw_embeddings: Dict[str, np.ndarray],
    landmarks: Optional["LandmarkSettings"],
    geo: Optional["GeoSettings"],
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Wahrzeichen benennen — (Ort-Kennzahlen, Wahrzeichen-Kennzahlen).

    Läuft auf den vorhandenen CLIP-Embeddings: kein zweites Modell, kein zweiter
    Durchlauf über die Bilder. Das Ergebnis geht als Fakt in den Caption-Prompt.
    Ohne Kandidatenliste bestimmt ``geo`` sie aus den Bildern; benannt wird trotzdem
    erst unten mit Marge (siehe ``pipeline.landmarks``).
    """
    geo_summary: Dict[str, object] = {"enabled": False}
    landmark_summary: Dict[str, object] = {"enabled": False}
    if not selected:
        return geo_summary, landmark_summary

    if geo is not None and geo.enabled:
        from pipeline import geolocate as geo_mod

        known = [record for record in selected if record.path in raw_embeddings]
        if known:
            result = geo_mod.locate(
                encoder,
                np.stack([raw_embeddings[record.path] for record in known]),
                np.stack([embeddings[record.path] for record in known]),
                geo,
            )
            geo_summary = result.summarise()
            print(
                f"[ort] {result.place_images} von {result.total_images} Bildern "
                f"mit Ortssignal, Region {geo_summary['regions']}, "
                f"{len(result.candidates)} Kandidaten "
                f"(Konzentration {result.region_share:.0%})"
            )
            if not result.trusted:
                print(
                    "[ort] Die Bilder verteilen sich über zu viele Gegenden — die "
                    "Sammlung zeigt keine einzelne Region. Es werden keine Ortsnamen "
                    "vergeben; mit --geo on lässt sich das erzwingen."
                )
            # Eine Kopie mit den abgeleiteten Namen statt das übergebene Objekt zu
            # verändern: sonst trüge ein zweiter Lauf mit denselben Settings still die
            # Kandidaten des ersten — also die Wahrzeichen der falschen Stadt.
            if result.candidates and not (landmarks and landmarks.names):
                from pipeline.landmarks import LandmarkSettings

                landmarks = replace(
                    landmarks or LandmarkSettings(), names=list(result.candidates)
                )

    if landmarks is None or not landmarks.usable:
        return geo_summary, landmark_summary

    from pipeline import landmarks as landmark_mod

    known = [record for record in selected if record.path in embeddings]
    if not known:
        return geo_summary, landmark_summary
    matrix = np.stack([embeddings[record.path] for record in known])
    found = landmark_mod.identify(encoder, matrix, landmarks)
    for record, names in zip(known, found):
        record.landmark = [name for name in names if name]
    landmark_summary = landmark_mod.summarise(found)
    print(
        f"[wahrzeichen] {landmark_summary['images_with_landmark']} von "
        f"{landmark_summary['images_checked']} Bildern zugeordnet "
        f"{landmark_summary['per_landmark']}"
    )
    return geo_summary, landmark_summary


@timings.time_decorator
def _write_captions(
    selected: Sequence[ImageRecord],
    encoder: ClipEncoder,
    embeddings: Dict[str, np.ndarray],
    *,
    caption_backend: str,
    model: Optional[str],
    llm_url: Optional[str],
    caption_workers: int,
    progress: bool,
    style_sample: str,
) -> Tuple[Optional[str], Dict[str, int]]:
    """Captions erzeugen — (verwendetes Modell, Token-Verbrauch)."""
    if caption_backend != "local":
        caption_offline(encoder, selected, embeddings)
        return None, {}

    from pipeline import localllm

    backend = localllm.LocalBackend(
        base_url=localllm.resolve_base_url(llm_url),
        vision_model=model or localllm.DEFAULT_VISION_MODEL,
    )
    backend.require_ready([backend.vision_model])
    usage = caption_with_model(
        selected,
        backend,
        localllm.caption_image,
        workers=caption_workers,
        progress=progress,
        style_sample=style_sample,
    )
    return backend.vision_model, usage


def _copy_selected(selected: Sequence[ImageRecord], output_dir: Optional[str]) -> None:
    """Ausgewählte Bilder in den Ausgabeordner legen.

    Wie in Stage 1 wird vorher aufgeräumt, sonst wächst der Ordner über mehrere
    Datensätze hinweg und die Galerie zeigt Fremdbilder.
    """
    if not output_dir:
        return
    stale = prepare_output_dir(output_dir)
    if stale:
        print(f"[stage2] {stale} Bild(er) aus einem früheren Lauf entfernt ({output_dir})")
    for record in selected:
        target = os.path.join(output_dir, record.file)
        if os.path.abspath(target) != os.path.abspath(record.path):
            with open(record.path, "rb") as src, open(target, "wb") as dst:
                dst.write(src.read())


def run_stage2(
    input_dir: str,
    output_json: str,
    output_dir: Optional[str] = None,
    stage1_report: Optional[str] = None,
    event_gap_minutes: float = 90.0,
    scene_distance: float = DEFAULT_SCENE_DISTANCE,
    assign_distance: float = DEFAULT_ASSIGN_DISTANCE,
    chapter_distance: float = DEFAULT_CHAPTER_DISTANCE,
    sequence_weight: float = DEFAULT_SEQUENCE_WEIGHT,
    min_chapter_images: int = DEFAULT_MIN_CHAPTER_IMAGES,
    per_event: int = 3,
    ratio: float = 0.15,
    min_per_event: int = 1,
    min_per_section: int = DEFAULT_MIN_PER_SECTION,
    quality_weight: float = 0.35,
    diversity_weight: float = 0.5,
    max_total: Optional[int] = None,
    caption_backend: str = "local",
    model: Optional[str] = None,
    llm_url: Optional[str] = None,
    caption_workers: int = 4,
    device: str = "auto",
    batch_size: int = 32,
    progress: bool = True,
    #: Rückfrage bei fehlender Zeitachse. ``None`` = nur warnen (Default, damit
    #: Skripte und Tests nicht hängen); die CLIs setzen hier eine TTY-Abfrage ein.
    confirm: Optional[Callable[[], bool]] = None,
    style_sample: str = "",
    faces: Optional["FaceSettings"] = None,
    landmarks: Optional["LandmarkSettings"] = None,
    geo: Optional["GeoSettings"] = None,
) -> Dict[str, object]:
    timings.reset()
    start_timer = time.perf_counter()

    paths = iter_images(input_dir)
    if not paths:
        raise SystemExit(f"Keine Bilder in {input_dir!r} gefunden.")

    sharpness = read_report_sharpness(stage1_report) if stage1_report else {}
    signals = read_report_time_signals(stage1_report) if stage1_report else {}
    if not signals:
        # Kein Report (oder einer ohne Zeitspalten): die Achse hier einmal bestimmen.
        # Der Regelweg ist der Report — dann arbeiten Stage 1 und Stage 2 garantiert auf
        # derselben Achse, und Stage 1 hat seine Dedup-Strategie ja bereits darauf
        # gegründet. Dieser Zweig ist der Ausweg für einen Stage-2-Lauf ohne Stage 1.
        signals = dict(zip((os.path.basename(p) for p in paths), collect_time_signals(paths)))
    records = build_records(paths, sharpness, signals)
    # Erst zählen, was in den Dateien stand, dann entscheiden, was davon die Chronologie
    # tragen darf. Die Reihenfolge ist wichtig: ``coverage`` soll den Befund der
    # Sammlung beschreiben, nicht das Ergebnis der eigenen Politik.
    coverage = summarise([TimeSignal(r.timestamp, r.time_source, r.time_precision) for r in records])
    time_policy = apply_time_policy(records)
    if not time_policy["usable"]:
        # Ohne tragfähige Zeitachse gibt es nur noch einen Weg — ob die Zeitstempel
        # dafür herabgestuft wurden oder von vornherein fehlten, ändert daran nichts.
        print(f"[zeit] {time_policy['note']} Etappen entstehen aus dem Bildinhalt.")
        warning = undated_warning(len(records))
        print(warning)
        # Die Rückfrage steht *vor* dem Kodieren: wer abbricht, soll nicht erst die
        # teuerste Stufe bezahlen. Ob überhaupt gefragt wird, entscheidet der Aufrufer —
        # eine Bibliothek darf nicht von sich aus ``input()`` aufrufen.
        if confirm is not None and len(records) >= UNDATED_CONFIRM_THRESHOLD:
            if not confirm():
                raise SystemExit("Abgebrochen: Sammlung ohne verwertbare Aufnahmezeiten.")

    # Die Embeddings werden vor dem Clustering gebraucht: ohne Zeitsignal ist der
    # Bildinhalt das einzige Gruppierungssignal (siehe ``cluster_events_hybrid``).
    # Eigene Zeitnahme, weil hier mehr passiert als es aussieht: ``pick_device("auto")``
    # ruft ``torch.cuda.is_available()``, und der erste CUDA-Aufruf im Prozess baut den
    # Treiberkontext auf. Ohne diese Zeile landet das als unerklärter Rest in ``total``.
    start_device = time.perf_counter()
    encoder = ClipEncoder(device=device)
    timings.seconds["init_device"] = time.perf_counter() - start_device

    ensure_loaded = timings.time_decorator(encoder._ensure_loaded)
    ensure_loaded()
    ordered_paths = [record.path for record in records]

    encode_images = timings.time_decorator(encoder.encode_images)

    # Unnormiert kodieren: die Ortsbestimmung braucht die rohen Features (GeoCLIPs MLP
    # wurde darauf trainiert), alles andere rechnet mit Kosinus. Die Normierung ist eine
    # Division und kostet nichts, deshalb bleibt der rohe Stand im Speicher stehen — auf
    # der Platte landet er nicht.
    matrix, used_paths = encode_images(
        ordered_paths, batch_size=batch_size, progress=progress, normalize=False
    )
    embeddings = dict(zip(used_paths, unit_vectors(matrix)))
    raw_embeddings = dict(zip(used_paths, matrix))

    events = cluster_events_hybrid(
        records,
        embeddings,
        gap_minutes=event_gap_minutes,
        scene_distance=scene_distance,
        assign_distance=assign_distance,
    )
    chapter_count = assign_chapters(
        events,
        embeddings,
        chapter_distance=chapter_distance,
        sequence_weight=sequence_weight,
        min_chapter_images=min_chapter_images,
    )

    for event in events:
        select_representatives(
            event,
            embeddings,
            per_event=per_event,
            ratio=ratio,
            min_per_event=min_per_event,
            quality_weight=quality_weight,
            diversity_weight=diversity_weight,
        )

    # Nach der Auswahl sortieren: maßgeblich ist die Reihenfolge der Bilder, die im
    # Tagebuch landen — die Kapitelzuordnung ist die äußere Ordnung, der Dateiname die
    # innere.
    sort_undated_events(events)

    selected_before_cap = [img for event in events for img in event.selected()]
    selected = selected_before_cap
    if max_total is None:
        max_total = max(
            DEFAULT_MAX_TOTAL_FLOOR, int(math.ceil(len(records) * DEFAULT_MAX_TOTAL_RATIO))
        )
    elif max_total <= 0:  # ausdrücklich abgeschaltet
        max_total = None
    if max_total is not None and len(selected) > max_total:
        # Global kürzen: die schwächsten Repräsentanten fallen weg, jede *Gruppe*
        # behält aber mindestens ein Bild, damit kein Abschnitt aus dem Tagebuch
        # verschwindet.
        #
        # Gruppe ist der Tag bzw. — ohne Zeitachse — das Kapitel, nicht die Etappe.
        # Die Etappe war hier die falsche Einheit: auf ``real_data`` zerfielen 905
        # Bilder in 473 Etappen, die Untergrenze schützte damit 473 Bilder und
        # ``--max-total`` konnte selbst bei kleinen Werten nichts mehr kürzen. Ein
        # Abschnitt des Tagebuchs entsteht pro Tag/Kapitel, nicht pro Etappe.
        floor = _section_floor(events, min_per_section)
        keep = {id(img) for img in floor}
        rest = sorted(
            (img for img in selected if id(img) not in keep), key=lambda i: i.score, reverse=True
        )
        allowed = {id(img) for img in rest[: max(0, max_total - len(keep))]} | keep
        for img in selected:
            if id(img) not in allowed:
                img.selected = False
        for img in floor:  # der Boden darf Bilder *hinzunehmen*, nicht nur schützen
            img.selected = True
        if len(keep) > max_total:
            print(
                f"[auswahl] Untergrenze je Abschnitt ({min_per_section}) verlangt "
                f"{len(keep)} Bilder und sticht --max-total {max_total}."
            )
        selected = [img for event in events for img in event.selected()]

    geo_summary, landmark_summary = _name_landmarks(
        encoder, selected, embeddings, raw_embeddings, landmarks, geo
    )

    face_summary = _detect_faces(selected, faces, progress)

    caption_model, usage = _write_captions(
        selected,
        encoder,
        embeddings,
        caption_backend=caption_backend,
        model=model,
        llm_url=llm_url,
        caption_workers=caption_workers,
        progress=progress,
        style_sample=style_sample,
    )
    _copy_selected(selected, output_dir)

    timings.seconds["total"] = time.perf_counter() - start_timer

    payload: Dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "timings": {name: round(value, 3) for name, value in timings.seconds.items()},
        "input_dir": os.path.abspath(input_dir),
        "image_count": len(records),
        "event_count": len(events),
        "selected_count": len(selected),
        "caption_backend": caption_backend,
        "model": caption_model,
        # Wie belastbar ist die Zeitachse dieser Sammlung? Stage 3 und die UI zeigen
        # das an, statt eine erfundene Chronologie als Tatsache zu verkaufen.
        "time_coverage": coverage.as_dict(),
        "time_policy": time_policy,
        "faces": face_summary,
        "style_sample_used": bool(style_sample),
        "undated_event_count": sum(1 for event in events if event.undated),
        "chapter_count": chapter_count,
        "landmarks": landmark_summary,
        "geo": geo_summary,
        "inferred_time_count": sum(
            1 for record in records if record.time_source == "inferred"
        ),
        "params": {
            "event_gap_minutes": event_gap_minutes,
            "scene_distance": scene_distance,
            "assign_distance": assign_distance,
            "chapter_distance": chapter_distance,
            "sequence_weight": sequence_weight,
            "min_chapter_images": min_chapter_images,
            "per_event": per_event,
            "ratio": ratio,
            "min_per_event": min_per_event,
            "quality_weight": quality_weight,
            "diversity_weight": diversity_weight,
            "max_total": max_total,
            "min_per_section": min_per_section,
        },
        "usage": usage,
        "days": sorted({event.day for event in events if event.day}),
        "events": [event.to_json() for event in events],
    }

    parent = os.path.dirname(os.path.abspath(output_json))
    os.makedirs(parent, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return payload
