from __future__ import annotations

import csv
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import imagehash
from PIL import Image

from pipeline.progress import progress_bar

from pipeline.hashindex import HashStore, choose_strategy
from pipeline.timestamps import (
    NO_SIGNAL,
    SOURCE_NONE,
    TimeCoverage,
    TimeSignal,
    extract_time_signal,
    summarise,
    time_is_reliable,
)

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

DEDUP_STRATEGIES = ("auto", "time-window", "pairwise")

# --- pHash-Schwelle: warum 6 und nicht 30 --------------------------------------
#
# Der wichtigste Fallstrick beim Umstieg von der Zeitfenster-Suche auf einen globalen
# Vergleich: Vergleicht man nur die Handvoll Bilder aus demselben Fünf-Minuten-Fenster,
# fällt eine großzügige Schwelle nicht auf — es gibt kaum unähnliche Kandidaten. Vergleicht man
# jedes Bild mit jedem, ist sie fatal: zwei zufällige 64-Bit-pHashes liegen im Mittel
# 32 Bit auseinander, eine Schwelle von 30 erklärt also fast jedes Paar zum Duplikat.
# Gemessen auf ``Data_testset`` (1622 Bilder, Ground Truth = gleiche Quelldatei,
# vollständiger paarweiser Vergleich, ``tools/eval_dedup.py``):
#
#   Schwelle |  Recall | Precision | falsch verschmolzene *Szenen*
#         2  |   0.66  |   0.93    |     3
#         6  |   0.72  |   0.74    |     4
#         8  |   0.77  |   0.65    |     8
#        12  |   0.90  |   0.26    |   243
#        30  |   1.00  |   0.0001  |  1.3 Mio.  ← alter Default, global unbrauchbar
#
# Die verbleibenden „Falschtreffer“ bei 6 sind fast ausschließlich verschiedene
# Aufnahmen *derselben* Szene — in dieser Anwendung erwünschte Zusammenfassungen.
# Szenenübergreifende Verwechslungen treten laut Tabelle schon bei kleinen Schwellen
# auf (3 Szenen bei 2, 4 bei 6), bleiben bis 8 aber einstellig und eskalieren erst
# ab 12 (243 Szenen).
#
# --- Korrektur nach dem ersten Lauf über eine echte Sammlung mit EXIF -----------
#
# Die Begründung für die großzügige Zeitfenster-Schwelle („innerhalb weniger Minuten
# gibt es keine unähnlichen Kandidaten“) stimmt auf dem synthetischen Testdatensatz,
# weil dessen Duplikate byteweise Kopien derselben Quelldatei sind. Auf einer echten
# Reise stimmt sie nicht: in fünf Minuten entstehen sehr wohl verschiedene Motive — man
# fotografiert eine Fassade, dreht sich um und fotografiert den Platz. Gemessen auf
# ``real_data_exif`` (246 Fotos, 100 % EXIF, Strategie ``time-window``):
#
#   Schwelle | behalten von 246
#        30  |      34            ← alter Zeitfenster-Default: 86 % verworfen
#        20  |     111
#        12  |     167
#         8  |     183
#         6  |     190            ← Default
#         4  |     196
#
# Bei 30 blieb von drei Reisetagen ein Tagebuch aus acht Bildern übrig. Die Schwelle
# ist deshalb **nicht mehr strategieabhängig**: 6 ist durch die Ground-Truth-Messung
# oben gedeckt (F1 0,73, nur 4 falsch verschmolzene Szenen von 1622 Bildern) und
# verhält sich in beiden Suchräumen vernünftig. Ein explizit gesetzter
# ``--phash-threshold`` sticht den Default weiterhin.
PHASH_THRESHOLD = 6


REPORT_FIELDNAMES = [
    "path",
    "status",
    "reason",
    "sharpness",
    "brightness",
    "timestamp",
    "time_source",
    "time_precision",
    "phash",
    "duplicate_of",
]


@dataclass
class ImageInfo:
    """Vollständiger, selbstgenügsamer Datensatz pro Bild (einmalig von Platte gelesen)."""

    path: str
    #: pHash aller vier 90°-Drehungen — invariant gegenüber Vierteldrehungen.
    #: Gegen beliebige Winkel ist DCT-pHash nicht robust (Zauner 2010, Tab. 6.9:
    #: bei 5° rund 21 Bit Distanz, weit jenseits der Schwelle von 6).
    phashes: List[imagehash.ImageHash]
    sharpness: float
    brightness: float
    time: TimeSignal = NO_SIGNAL

    @property
    def timestamp(self) -> Optional[float]:
        """Aufnahmezeit als Unix-Timestamp — ``None``, wenn es kein Zeitsignal gibt."""
        return self.time.value


@dataclass
class Stage1Result:
    kept: List[ImageInfo] = field(default_factory=list)
    rows: List[Dict[str, str]] = field(default_factory=list)
    coverage: TimeCoverage = field(default_factory=TimeCoverage)
    strategy: str = "auto"
    phash_threshold: int = PHASH_THRESHOLD

    @property
    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for row in self.rows:
            out[row["status"]] = out.get(row["status"], 0) + 1
        return out


def iter_images(root: str) -> List[str]:
    """Alle unterstützten Bilder unterhalb von ``root`` — sortiert für Reproduzierbarkeit."""
    paths: List[str] = []
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in SUPPORTED_EXTS:
                paths.append(os.path.join(dirpath, name))
    return sorted(paths)


def compute_hashes(pil_img: Image.Image) -> List[imagehash.ImageHash]:
    """pHash für alle vier 90°-Rotationen (invariant gegenüber Vierteldrehungen)."""
    return [
        imagehash.phash(pil_img if angle == 0 else pil_img.rotate(angle, expand=False), hash_size=8)
        for angle in (0, 90, 180, 270)
    ]


def load_metrics(path: str, time: TimeSignal = NO_SIGNAL) -> Optional[ImageInfo]:
    """Schärfe, Helligkeit und Hashes eines Bildes. ``None`` bei Lesefehler.

    Das Zeitsignal wird nicht hier bestimmt, sondern vorab für die gesamte Sammlung
    (``collect_time_signals``) — die Wahl der Dedup-Strategie hängt davon ab und muss
    feststehen, bevor das erste Bild dekodiert wird.
    """
    try:
        image_bgr = cv2.imread(path)
        if image_bgr is None:
            return None
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        pil_img = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        return ImageInfo(
            path=path,
            phashes=compute_hashes(pil_img),
            sharpness=sharpness,
            brightness=brightness,
            time=time,
        )
    except Exception:  # noqa: BLE001 - defekte Dateien landen als status=error im Report
        return None


def collect_time_signals(paths: Sequence[str], workers: int = 8) -> List[TimeSignal]:
    """Zeitsignal je Bild — billig, weil nur der EXIF-Header und der Dateiname gelesen werden."""
    if workers <= 1 or len(paths) < 32:
        return [extract_time_signal(path) for path in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(extract_time_signal, paths))


def is_brightness_ok(value: float, min_brightness: float, max_brightness: float) -> bool:
    return min_brightness <= value <= max_brightness


def select_best_by_sharpness(
    existing: ImageInfo, candidate: ImageInfo
) -> Tuple[ImageInfo, ImageInfo]:
    """(Gewinner, Verlierer) — das schärfere Bild gewinnt, bei Gleichstand das bestehende."""
    if candidate.sharpness > existing.sharpness:
        return candidate, existing
    return existing, candidate


def _iter_metrics(
    paths: Sequence[str],
    signals: Sequence[TimeSignal],
    workers: int,
    progress: bool,
) -> Iterable[Tuple[str, Optional[ImageInfo]]]:
    """Metriken parallel berechnen, aber in Eingabereihenfolge ausliefern."""
    bar = progress_bar(total=len(paths), desc="Stage 1", unit="img", disable=not progress)
    jobs = list(zip(paths, signals))
    try:
        if workers <= 1:
            for path, signal in jobs:
                yield path, load_metrics(path, signal)
                bar.update(1)
            return
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # executor.map bewahrt die Reihenfolge der Eingabe -> deterministische Entscheidungen
            for (path, _), info in zip(
                jobs,
                pool.map(lambda job: load_metrics(job[0], job[1]), jobs),
            ):
                yield path, info
                bar.update(1)
    finally:
        bar.close()


class _TimeBucketIndex:
    """Index über Zeit-Buckets: liefert alle behaltenen Bilder im relevanten Zeitfenster.

    **Gilt nur bei verlässlichen Aufnahmezeiten:** dann überschreiten Duplikate keine
    Fenstergrenze, und eigener Bucket plus beide Nachbarn genügen. Bilder ohne
    Zeitsignal haben hier keinen Platz — für sie greift der Hash-Index.
    """

    def __init__(self, window_seconds: float) -> None:
        self.window_seconds = window_seconds
        self._buckets: Dict[int, List[int]] = {}

    def add(self, timestamp: float, index: int) -> None:
        self._buckets.setdefault(self._key(timestamp), []).append(index)

    def candidates(self, timestamp: float) -> List[int]:
        key = self._key(timestamp)
        out: List[int] = []
        for offset in (-1, 0, 1):
            out.extend(self._buckets.get(key + offset, ()))
        return out

    def _key(self, timestamp: float) -> int:
        return int(timestamp // self.window_seconds)


def _row(info: ImageInfo, status: str, reason: str) -> Dict[str, str]:
    return {
        "path": info.path,
        "status": status,
        "reason": reason,
        "sharpness": f"{info.sharpness:.2f}",
        "brightness": f"{info.brightness:.2f}",
        "timestamp": "" if info.timestamp is None else f"{info.timestamp:.0f}",
        "time_source": info.time.source,
        "time_precision": info.time.precision if info.timestamp is not None else "",
        "phash": str(info.phashes[0]),
    }


def filter_images(
    input_dir: str,
    output_dir: Optional[str],
    min_sharpness: float = 10.0,
    min_brightness: float = 30.0,
    max_brightness: float = 225.0,
    phash_threshold: Optional[int] = None,
    report_path: Optional[str] = None,
    time_window_minutes: float = 5.0,
    workers: int = 8,
    progress: bool = True,
    dedup_strategy: str = "auto",
) -> Stage1Result:
    """Führt Stage 1 aus. Kopiert Überlebende nach ``output_dir`` (falls gesetzt)."""
    if dedup_strategy not in DEDUP_STRATEGIES:
        raise ValueError(f"Unbekannte dedup_strategy {dedup_strategy!r}, erlaubt: {DEDUP_STRATEGIES}")
    if output_dir:
        # Vor dem Schreiben aufräumen, sonst überleben die Bilder eines früheren Laufs
        # mit anderem Eingabeordner und Stage 2 liest beide Sammlungen ein.
        stale = prepare_output_dir(output_dir)
        if stale:
            print(f"[stage1] {stale} Bild(er) aus einem früheren Lauf entfernt ({output_dir})")

    image_paths = iter_images(input_dir)

    # --- Zeitsignale zuerst: davon hängt ab, welche Kandidatensuche zulässig ist ---
    signals = collect_time_signals(image_paths, workers=workers)
    coverage = summarise(signals)
    strategy = dedup_strategy
    if strategy == "auto":
        strategy = choose_strategy(time_is_reliable(coverage))
    if phash_threshold is None:
        phash_threshold = PHASH_THRESHOLD

    result = Stage1Result(coverage=coverage, strategy=strategy, phash_threshold=phash_threshold)
    kept = result.kept
    rows = result.rows
    row_index_by_path: Dict[str, int] = {}
    duplicate_of: Dict[str, str] = {}

    time_window_seconds = max(0.0, time_window_minutes * 60.0)
    use_time_window = strategy == "time-window" and time_window_seconds > 0
    time_index = _TimeBucketIndex(time_window_seconds) if use_time_window else None
    # Der Hash-Index steht in allen zeitunabhängigen Strategien bereit — und auch bei
    # ``time-window``, weil Bilder ohne Zeitsignal dort keinen Bucket haben.
    store = HashStore(capacity=max(256, len(image_paths) // 4))

    for path, info in _iter_metrics(image_paths, signals, workers, progress):
        if info is None:
            rows.append({"path": path, "status": "error", "reason": "unreadable"})
            row_index_by_path[path] = len(rows) - 1
            continue

        if info.sharpness < min_sharpness:
            rows.append(_row(info, "rejected", "blurry"))
            row_index_by_path[path] = len(rows) - 1
            continue

        if not is_brightness_ok(info.brightness, min_brightness, max_brightness):
            rows.append(_row(info, "rejected", "brightness_out_of_range"))
            row_index_by_path[path] = len(rows) - 1
            continue

        phashes = info.phashes

        # --- Kandidatenauswahl -------------------------------------------------
        # Ein Bild ohne Zeitsignal fällt immer auf den Hash-Index zurück, weil es in
        # keinen Zeit-Bucket gehört (siehe Modul-Docstring).
        windowed = use_time_window and info.timestamp is not None
        if windowed:
            assert time_index is not None and info.timestamp is not None
            candidate_indices: Sequence[int] = time_index.candidates(info.timestamp)
        else:
            # Deckt ``pairwise`` ab und den Sonderfall, der die zeitunabhängige Suche
            # überhaupt erst nötig macht: ein Bild ohne Zeitsignal hat in keinem
            # Zeit-Bucket einen Platz und muss gegen alle Behaltenen geprüft werden.
            candidate_indices = range(len(kept))

        candidate_indices = list(candidate_indices)

        # --- Distanzen ---------------------------------------------------------
        distances: Sequence[int] = (
            [int(value) for value in store.distances(phashes, candidate_indices)]
            if candidate_indices
            else []
        )

        matched_index: Optional[int] = None
        for idx, distance in zip(candidate_indices, distances):
            kept_info = kept[idx]
            if (
                windowed
                and kept_info.timestamp is not None and info.timestamp is not None
                and abs(info.timestamp - kept_info.timestamp) > time_window_seconds
            ):
                continue
            if distance <= phash_threshold:
                matched_index = idx
                break

        # --- Entscheidung ------------------------------------------------------
        if matched_index is None:
            kept.append(info)
            new_index = len(kept) - 1
            if time_index is not None and info.timestamp is not None:
                time_index.add(info.timestamp, new_index)
            store.add(phashes)
            rows.append(_row(info, "kept", "unique"))
            row_index_by_path[path] = len(rows) - 1
            continue

        best, dropped = select_best_by_sharpness(kept[matched_index], info)
        if best.path != kept[matched_index].path:
            # Neues Bild ist schärfer: es ersetzt das bisher behaltene. Der bereits
            # geschriebene Report-Eintrag des Verlierers wird nachträglich korrigiert.
            replaced_path = kept[matched_index].path
            kept[matched_index] = best
            duplicate_of[replaced_path] = best.path
            duplicate_of[dropped.path] = best.path
            # Die Indizes müssen dem Tausch folgen.
            store.replace(matched_index, best.phashes)

            replaced_row_index = row_index_by_path.get(replaced_path)
            if replaced_row_index is not None:
                replaced_row = _row(dropped, "rejected", "duplicate_replaced")
                replaced_row["duplicate_of"] = best.path
                rows[replaced_row_index] = replaced_row

            rows.append(_row(info, "kept", "kept_replacement"))
            row_index_by_path[path] = len(rows) - 1
            continue

        duplicate_of[info.path] = kept[matched_index].path
        row = _row(info, "rejected", "duplicate")
        row["duplicate_of"] = duplicate_of[info.path]
        rows.append(row)
        row_index_by_path[path] = len(rows) - 1

    if output_dir:
        copy_survivors(kept, output_dir)
    if report_path:
        write_report(rows, report_path)
    return result


def prepare_output_dir(output_dir: str) -> int:
    """Legt das Ausgabeverzeichnis an und entfernt Bilder aus einem früheren Lauf.

    Ohne das Aufräumen sammeln sich in einem wiederverwendeten Arbeitsverzeichnis die
    Bilder mehrerer Sammlungen an — die Stufen kopieren nur hinein, und die nächste
    liest alles, was sie vorfindet (beobachtet: 905 alte neben 34 neuen Bildern).

    Entfernt werden nur Dateien mit Bildendung direkt im Verzeichnis; Unterordner und
    Fremddateien (Reports, JSON) bleiben. Liefert die Zahl der gelöschten Dateien.
    """
    os.makedirs(output_dir, exist_ok=True)
    removed = 0
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if not os.path.isfile(path):
            continue
        if os.path.splitext(name)[1].lower() not in SUPPORTED_EXTS:
            continue
        try:
            os.remove(path)
            removed += 1
        except OSError:  # z.B. fehlende Rechte — kein Grund, den Lauf abzubrechen
            pass
    return removed


def copy_survivors(kept: Sequence[ImageInfo], output_dir: str) -> int:
    """Kopiert die behaltenen Bilder byteweise (kein Re-Encoding, EXIF bleibt erhalten)."""
    os.makedirs(output_dir, exist_ok=True)
    copied = 0
    for info in kept:
        target = os.path.join(output_dir, os.path.basename(info.path))
        if os.path.abspath(info.path) == os.path.abspath(target):
            continue
        with open(info.path, "rb") as src, open(target, "wb") as dst:
            dst.write(src.read())
        copied += 1
    return copied


def write_report(rows: Sequence[Dict[str, str]], report_path: str) -> None:
    parent = os.path.dirname(os.path.abspath(report_path))
    os.makedirs(parent, exist_ok=True)
    with open(report_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read_report_time_signals(report_path: str) -> Dict[str, TimeSignal]:
    """Dateiname → Zeitsignal aus einem Stage-1-Report.

    Damit muss Stage 2 EXIF und Dateinamen nicht ein zweites Mal auswerten und arbeitet
    garantiert mit derselben Zeitachse wie Stage 1. Ältere Reports ohne die Spalte
    ``time_source`` liefern nichts zurück — dann bestimmt Stage 2 die Signale selbst.
    """
    out: Dict[str, TimeSignal] = {}
    if not os.path.exists(report_path):
        return out
    with open(report_path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "time_source" not in reader.fieldnames:
            return out
        for row in reader:
            source = (row.get("time_source") or "").strip()
            if not source:
                continue
            raw = (row.get("timestamp") or "").strip()
            if source == SOURCE_NONE or not raw:
                out[os.path.basename(row["path"])] = NO_SIGNAL
                continue
            try:
                value = float(raw)
            except ValueError:
                continue
            out[os.path.basename(row["path"])] = TimeSignal(
                value=value,
                source=source,
                precision=(row.get("time_precision") or "second").strip() or "second",
            )
    return out


def read_report_sharpness(report_path: str) -> Dict[str, float]:
    """Dateiname → Schärfe aus einem Stage-1-Report (von Stage 2 als Qualitätssignal genutzt)."""
    out: Dict[str, float] = {}
    if not os.path.exists(report_path):
        return out
    with open(report_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                out[os.path.basename(row["path"])] = float(row.get("sharpness") or 0.0)
            except (TypeError, ValueError):
                continue
    return out
