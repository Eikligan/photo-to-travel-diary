#!/usr/bin/env python3
"""Tests der Erweiterungen: Zeitsignale, Duplikatsuche, Clustering, Store, Stil, Gesichter.

    python tests/test_extensions.py                 # nutzt Data/ für die Bildfixtures
    python tests/test_extensions.py --data Data_testset

Wie ``tests/test_pipeline.py`` ohne pytest lauffähig. Getestet wird, was ohne
Modellgewichte und ohne Netzwerk geht — der CLIP- und der LLM-Pfad bleiben außen vor,
die Gesichtserkennung wird gegen einen eingesetzten Attrappen-Encoder geprüft (das echte
Modell lädt 300 MB Gewichte und gehört nicht in einen Smoke-Test).
"""

from __future__ import annotations

import argparse
import inspect
import os
import shutil
import warnings
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from pipeline import cluster, exif, faces, hashindex, stage1, stage2, stage3, style, timestamps

FAILURES: list = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok   {message}")
    else:
        print(f"  FAIL {message}")
        FAILURES.append(message)


# -- Zeitsignale -----------------------------------------------------------


def test_timestamps(workdir: str, source_dir: str) -> None:
    print("Zeitsignale")
    cases = {
        "IMG-20240817-WA0031.jpg": (
            datetime(2024, 8, 17, 12, 0),
            timestamps.PRECISION_DAY,
            timestamps.SOURCE_FILENAME_RECEIVED,
        ),
        "PXL_20240817_143512345.jpg": (
            datetime(2024, 8, 17, 14, 35, 12),
            timestamps.PRECISION_SECOND,
            timestamps.SOURCE_FILENAME,
        ),
        "IMG_20240817_143512.jpg": (
            datetime(2024, 8, 17, 14, 35, 12),
            timestamps.PRECISION_SECOND,
            timestamps.SOURCE_FILENAME,
        ),
        "signal-2024-08-17-14-35-12-99.jpg": (
            datetime(2024, 8, 17, 14, 35, 12),
            timestamps.PRECISION_SECOND,
            timestamps.SOURCE_FILENAME_RECEIVED,
        ),
        "Screenshot_20240817-143512.png": (
            datetime(2024, 8, 17, 14, 35, 12),
            timestamps.PRECISION_SECOND,
            timestamps.SOURCE_FILENAME,
        ),
    }
    for name, (expected, precision, source) in cases.items():
        parsed = timestamps.parse_filename_datetime(name)
        check(
            parsed is not None
            and parsed[0] == expected
            and parsed[1] == precision
            and parsed[2] == source,
            f"Dateiname {name} → {expected:%Y-%m-%d %H:%M} ({precision}, {source})",
        )
    for name in ("DSC_0123.JPG", "urlaub.jpg", "aufloesung_20481080.jpg"):
        check(
            timestamps.parse_filename_datetime(name) is None,
            f"kein Datum aus {name} (keine Falschtreffer)",
        )

    # Fallback-Kette an echten Dateien
    source = sorted(
        os.path.join(source_dir, n)
        for n in os.listdir(source_dir)
        if n.lower().endswith((".jpg", ".jpeg"))
    )[0]

    with_exif = os.path.join(workdir, "mit_exif.jpg")
    exif.write_jpeg_with_exif(source, with_exif, exif.build_exif_bytes(datetime(2021, 6, 5, 8, 30)))
    signal = timestamps.extract_time_signal(with_exif)
    check(signal.source == timestamps.SOURCE_EXIF and signal.reliable, "EXIF gewinnt in der Kette")

    named = os.path.join(workdir, "IMG-20220314-WA0002.jpg")
    with Image.open(source) as image:  # neu speichern = EXIF weg (wie beim Messenger)
        image.convert("RGB").save(named, quality=85)
    signal = timestamps.extract_time_signal(named)
    check(
        signal.source == timestamps.SOURCE_FILENAME_RECEIVED
        and signal.precision == timestamps.PRECISION_DAY
        and not signal.reliable
        and not signal.is_capture
        and signal.is_receipt,
        "WhatsApp-Name liefert ein Empfangs-, kein Aufnahmedatum",
    )

    camera = os.path.join(workdir, "PXL_20220314_101530123.jpg")
    with Image.open(source) as image:
        image.convert("RGB").save(camera, quality=85)
    signal = timestamps.extract_time_signal(camera)
    check(
        signal.source == timestamps.SOURCE_FILENAME and signal.is_capture,
        "Kamera-Dateiname zählt dagegen als Aufnahmezeit",
    )

    plain = os.path.join(workdir, "ohne_alles.jpg")
    with Image.open(source) as image:
        image.convert("RGB").save(plain, quality=85)
    check(
        timestamps.extract_time_signal(plain).value is None,
        "ohne EXIF und ohne Muster gibt es kein Zeitsignal",
    )
    check(
        not hasattr(timestamps, "SOURCE_MTIME")
        and list(inspect.signature(timestamps.extract_time_signal).parameters) == ["path"],
        "die Datei-mtime ist keine Zeitquelle mehr — auch nicht freischaltbar",
    )

    coverage = timestamps.summarise(
        [timestamps.TimeSignal(1.0, timestamps.SOURCE_EXIF)] * 7
        + [timestamps.NO_SIGNAL] * 3
    )
    check(coverage.exif_ratio == 0.7 and timestamps.time_is_reliable(coverage), "70 % EXIF gilt als tragfähig")
    coverage = timestamps.summarise(
        [timestamps.TimeSignal(1.0, timestamps.SOURCE_FILENAME)] * 10
    )
    check(
        not timestamps.time_is_reliable(coverage),
        "nur Dateinamen-Daten gelten nicht als tragfähige Zeitachse",
    )

    # Ein Aufnahmedatum in der Zukunft ist unmöglich und darf nicht durchrutschen.
    future = datetime.now().replace(year=datetime.now().year + 2)
    check(
        not timestamps.is_plausible(future) and timestamps.is_plausible(datetime(2021, 6, 5)),
        "Zeitpunkte in der Zukunft gelten als unplausibel",
    )

    # -- Diagnose der Zeitachse ------------------------------------------
    receipts = [
        timestamps.TimeSignal(1.0, timestamps.SOURCE_FILENAME_RECEIVED, timestamps.PRECISION_DAY)
    ] * 50
    axis = timestamps.assess_axis(receipts)
    check(
        not axis.usable and axis.reason == "no_capture_time" and axis.receipt_count == 50,
        "Sammlung nur mit Empfangsdaten hat keine nutzbare Zeitachse",
    )

    identical = [timestamps.TimeSignal(1.0, timestamps.SOURCE_EXIF)] * 50
    axis = timestamps.assess_axis(identical)
    check(
        not axis.usable and axis.reason == "no_resolution",
        "50 identische EXIF-Zeitstempel gelten als defekte Zeitachse",
    )

    burst = [timestamps.TimeSignal(1.0, timestamps.SOURCE_EXIF)] * 5
    check(
        timestamps.assess_axis(burst).usable,
        "eine kleine Serie mit gleichem Zeitstempel bleibt zulässig",
    )

    spread = [timestamps.TimeSignal(float(i * 90000), timestamps.SOURCE_EXIF) for i in range(20)]
    axis = timestamps.assess_axis(spread)
    check(
        axis.usable and axis.distinct_days > 1,
        "echte, gestreute Aufnahmezeiten ergeben eine nutzbare Achse",
    )


# -- Hash-Index ------------------------------------------------------------


def test_hashindex() -> None:
    print("Hash-Index (HashStore)")

    # HashStore gegen die skalare Referenz
    import imagehash

    def fake(seed: int):
        state = np.random.default_rng(seed)
        return [imagehash.ImageHash(state.random((8, 8)) > 0.5) for _ in range(4)]

    store_ = hashindex.HashStore(capacity=2)
    entries = [fake(i) for i in range(50)]
    for entry in entries:
        store_.add(entry)
    probe = fake(99)
    vectorised = store_.distances(probe)
    reference = [
        min(
            (a - b)
            for a in probe
            for b in entry
        )
        for entry in entries
    ]
    check(list(vectorised) == reference, "HashStore-Distanzen == skalare Referenz (inkl. Rotationen)")
    check(len(store_) == 50 and store_.matrix.shape == (50, 4), "HashStore wächst korrekt")

    check(
        hashindex.choose_strategy(True) == "time-window"
        and hashindex.choose_strategy(False) == "pairwise",
        "Strategiewahl folgt allein dem Zeitsignal",
    )


# -- Stage 1 mit den neuen Strategien --------------------------------------


def make_messenger_fixture(source_dir: str, workdir: str, count: int = 24) -> str:
    """Bilder ohne EXIF, Dateiname im WhatsApp-Schema; jedes Motiv doppelt."""
    fixture = os.path.join(workdir, "messenger")
    os.makedirs(fixture, exist_ok=True)
    sources = sorted(
        os.path.join(source_dir, n)
        for n in os.listdir(source_dir)
        if n.lower().endswith((".jpg", ".jpeg"))
    )[: count // 2]
    index = 0
    for source in sources:
        for copy in range(2):  # dasselbe Motiv zweimal = Duplikatpaar
            with Image.open(source) as image:
                image.convert("RGB").save(
                    os.path.join(fixture, f"IMG-20240817-WA{index:04d}.jpg"),
                    quality=90 - copy * 5,
                )
            index += 1
    return fixture


def test_stage1_strategies(source_dir: str, workdir: str) -> None:
    print("Stage 1 – Duplikatsuche ohne Zeitstempel")
    fixture = make_messenger_fixture(source_dir, workdir)
    total = len(stage1.iter_images(fixture))

    result = stage1.filter_images(fixture, None, dedup_strategy="auto", progress=False)
    check(
        result.coverage.by_source.get("filename_received") == total
        and result.coverage.exif == 0
        and result.coverage.capture == 0,
        "Messenger-Bilder liefern nur ein Empfangsdatum, keine Aufnahmezeit",
    )
    check(
        result.strategy == "pairwise",
        f"auto verweigert die Zeitfenster-Suche (gewählt: {result.strategy})",
    )
    check(
        result.phash_threshold == stage1.PHASH_THRESHOLD,
        f"globale Suche nutzt die strengere Schwelle ({result.phash_threshold})",
    )
    check(len(result.kept) < total, f"Duplikate werden gefunden ({total} → {len(result.kept)})")

    pairwise = stage1.filter_images(fixture, None, dedup_strategy="pairwise", progress=False)
    check(
        stage1.DEDUP_STRATEGIES == ("auto", "time-window", "pairwise"),
        "bktree ist als Strategie entfernt",
    )
    try:
        stage1.filter_images(fixture, None, dedup_strategy="bktree", progress=False)
        check(False, "unbekannte Strategie wird abgewiesen")
    except ValueError:
        check(True, "unbekannte Strategie wird abgewiesen")

    explicit = stage1.filter_images(
        fixture, None, dedup_strategy="pairwise", phash_threshold=0, progress=False
    )
    check(len(explicit.kept) >= len(pairwise.kept), "explizite Schwelle sticht den Default")

    report = os.path.join(workdir, "messenger_report.csv")
    stage1.filter_images(fixture, None, report_path=report, progress=False)
    signals = stage1.read_report_time_signals(report)
    check(
        len(signals) == total
        and all(s.source == "filename_received" for s in signals.values())
        and not any(s.is_capture for s in signals.values()),
        "Report trägt die Herkunft der Zeitstempel und ist wieder einlesbar",
    )


# -- Clustering ------------------------------------------------------------


def test_cluster() -> None:
    print("Semantisches Clustering")
    rng = np.random.default_rng(11)

    # Drei klar getrennte Gruppen im Einheitskreis
    centres = np.eye(3, 16, dtype=np.float32)
    vectors, truth = [], []
    for label, centre in enumerate(centres):
        for _ in range(12):
            vector = centre + rng.normal(0, 0.02, 16).astype(np.float32)
            vectors.append(vector / np.linalg.norm(vector))
            truth.append(label)
    matrix = np.stack(vectors)
    labels = cluster.cluster_embeddings(matrix, threshold=0.3)
    groups = {frozenset(np.where(labels == l)[0].tolist()) for l in set(labels.tolist())}
    expected = {frozenset(range(0, 12)), frozenset(range(12, 24)), frozenset(range(24, 36))}
    check(groups == expected, "drei getrennte Gruppen werden exakt wiedergefunden")

    check(len(set(cluster.cluster_embeddings(matrix, threshold=1.5).tolist())) == 1,
          "große Schwelle verschmilzt alles zu einem Cluster")
    check(len(set(cluster.cluster_embeddings(matrix, threshold=0.0).tolist())) == 36,
          "Schwelle 0 lässt jedes Bild für sich")
    check(cluster.cluster_embeddings(np.zeros((0, 8), dtype=np.float32)).size == 0,
          "leere Eingabe ist kein Sonderfall")

    # Gegen die naive Definition von Average Linkage
    def reference(distances: np.ndarray, threshold: float):
        clusters = [[i] for i in range(distances.shape[0])]
        while len(clusters) > 1:
            best = None
            for a in range(len(clusters)):
                for b in range(a + 1, len(clusters)):
                    value = float(np.mean([distances[i][j] for i in clusters[a] for j in clusters[b]]))
                    if best is None or value < best[0]:
                        best = (value, a, b)
            if best is None or best[0] > threshold:
                break
            clusters[best[1]] = clusters[best[1]] + clusters.pop(best[2])
        return {frozenset(group) for group in clusters}

    for trial in range(6):
        size = int(rng.integers(3, 18))
        sample = rng.normal(size=(size, 5)).astype(np.float32)
        sample /= np.linalg.norm(sample, axis=1, keepdims=True)
        distances = cluster.cosine_distance_matrix(sample)
        for threshold in (0.2, 0.6, 1.0):
            labels = cluster.agglomerative_average(distances, threshold)
            mine = {frozenset(np.where(labels == l)[0].tolist()) for l in set(labels.tolist())}
            if mine != reference(distances, threshold):
                check(False, f"Average Linkage == Referenz (n={size}, thr={threshold})")
                return
    check(True, "Average Linkage stimmt mit der naiven Referenzimplementierung überein")

    # Blockweg für große Sammlungen darf nicht abstürzen und muss plausibel gruppieren
    big = np.repeat(centres, 40, axis=0).astype(np.float32) + rng.normal(0, 0.02, (120, 16)).astype(np.float32)
    big /= np.linalg.norm(big, axis=1, keepdims=True)
    blocked = cluster.cluster_embeddings(big, threshold=0.3, max_direct=50)
    check(len(set(blocked.tolist())) == 3, "blockweises Clustering findet dieselben drei Gruppen")


# -- Hybrid-Etappen --------------------------------------------------------


def test_hybrid_events() -> None:
    print("Stage 2 – Hybrid-Etappen")
    base = datetime(2024, 5, 1, 9, 0).timestamp()

    def record(name: str, offset: float = None, source: str = "exif") -> stage2.ImageRecord:
        item = stage2.ImageRecord(path=f"/x/{name}", file=name)
        item.set_time(None if offset is None else base + offset, source if offset is not None else "none")
        return item

    # ``cluster_events_hybrid`` verändert die Records (es setzt geschätzte Zeiten).
    # Jeder Teiltest baut sich seine Records deshalb frisch.
    embeddings = {
        **{f"/x/a{i}.jpg": np.array([1.0, 0.0, 0.0], dtype=np.float32) for i in range(4)},
        **{f"/x/b{i}.jpg": np.array([0.0, 1.0, 0.0], dtype=np.float32) for i in range(3)},
        **{f"/x/c{i}.jpg": np.array([0.0, 1.0, 0.0], dtype=np.float32) for i in range(3)},
        "/x/z.jpg": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    }

    def fresh():
        return (
            [record(f"a{i}.jpg", i * 60) for i in range(4)],           # Etappe 1
            [record(f"b{i}.jpg", 6 * 3600 + i * 60) for i in range(3)],  # Etappe 2
            [record(f"c{i}.jpg") for i in range(3)],                    # ohne Zeit, wie Etappe 2
            [record("z.jpg")],                                          # ohne Zeit, inhaltlich fremd
        )

    dated, late, undated, _ = fresh()
    events = stage2.cluster_events_hybrid(dated + late + undated, embeddings)
    check(len(events) == 2, f"zwei Etappen aus Zeit + Zuordnung (tatsächlich {len(events)})")
    assigned = [img for event in events for img in event.images if img.time_source == "inferred"]
    check(len(assigned) == 3, "die undatierten Bilder werden inhaltlich zugeordnet")
    check(all(img.day == events[1].day for img in assigned), "sie erben den Tag ihrer Etappe")
    check(all(not event.undated for event in events), "keine Etappe bleibt ohne Datum")

    # Passt nichts, entsteht eine eigene, undatierte Etappe
    dated, _, _, fremd = fresh()
    events = stage2.cluster_events_hybrid(dated + fremd, embeddings)
    check(
        any(event.undated for event in events),
        "inhaltlich unpassende Bilder bleiben undatiert statt falsch einsortiert",
    )

    # Ganz ohne Zeitsignal: alles kommt aus dem Bildinhalt
    _, _, undated, fremd = fresh()
    events = stage2.cluster_events_hybrid(undated + fremd, embeddings)
    check(
        events and all(event.undated and event.origin == "scene" for event in events),
        "ohne jedes Zeitsignal entstehen ausschließlich Szenen-Etappen",
    )
    check(
        len(events) == 2,
        f"die beiden Motivgruppen bleiben getrennt (tatsächlich {len(events)})",
    )

    # Stage 3 muss undatierte Etappen tragen
    payload = {
        "image_count": 4,
        "selected_count": 1,
        "event_count": len(events),
        "events": [e.to_json() for e in events],
        "time_coverage": {"total": 4, "by_source": {"none": 4}, "exif_ratio": 0.0},
        "inferred_time_count": 0,
    }
    check(len(stage3.undated_events(payload)) == len(events), "Stage 3 erkennt undatierte Etappen")
    check(stage3.group_days(payload) == [], "undatierte Etappen landen nicht im Kalender")
    note = stage3.time_note(payload)
    check("ohne Datum" in note, f"Stage 3 weist die fehlende Zeitachse aus: {note!r}")

    mixed = {
        "time_coverage": {"total": 10, "by_source": {"exif": 4, "none": 6}},
        "inferred_time_count": 4,
    }
    note = stage3.time_note(mixed)
    check(
        "2 bleiben ohne Datum" in note,
        f"zugeordnete Bilder werden nicht doppelt gezählt: {note!r}",
    )


def test_time_policy() -> None:
    """Der gemeldete Fehler: eine WhatsApp-Sammlung wird zu *einem* Tag — dem heutigen.

    Alle Dateien heißen ``IMG-<heute>-WA####.jpg``, tragen also denselben Empfangstag
    und (nach dem Parsen) denselben Zeitstempel. Vor der Trennung von Empfangs- und
    Aufnahmedatum entstand daraus eine einzige Etappe an einem erfundenen Reisetag.
    """
    print("Stage 2 – Zeitpolitik (Messenger-Sammlung)")
    day = datetime.now().strftime("%Y%m%d")
    names = [f"IMG-{day}-WA{i:04d}.jpg" for i in range(60)]

    def build() -> list:
        records = []
        for name in names:
            item = stage2.ImageRecord(path=f"/x/{name}", file=name)
            signal = timestamps.extract_time_signal(f"/x/{name}")
            item.set_time(signal.value, signal.source, signal.precision)
            records.append(item)
        return records

    records = build()
    check(
        all(r.time_source == timestamps.SOURCE_FILENAME_RECEIVED for r in records),
        "die Sammlung wird als Empfangsdatum erkannt",
    )

    report = stage2.apply_time_policy(records)
    check(
        not report["usable"] and report["demoted_received"] == 60,
        "ohne Aufnahmezeit wird die gesamte Sammlung zu undatiert herabgestuft",
    )
    check(
        all(r.timestamp is None and r.day == "" for r in records),
        "kein Bild trägt danach ein erfundenes Datum",
    )
    check(
        all(r.received == datetime.now().strftime("%Y-%m-%d") for r in records),
        "das Empfangsdatum bleibt als obere Schranke erhalten",
    )

    # Es gibt keinen Schalter, der Empfangsdaten doch als Aufnahmezeit gelten lässt:
    # ``apply_time_policy`` nimmt nur die Records entgegen.
    check(
        list(inspect.signature(stage2.apply_time_policy).parameters) == ["records"],
        "apply_time_policy hat keinen Schalter für Empfangsdaten",
    )

    # Defekte Aufnahmezeiten (alle identisch) werden ebenfalls verworfen.
    broken = []
    for index in range(60):
        item = stage2.ImageRecord(path=f"/y/{index}.jpg", file=f"{index}.jpg")
        item.set_time(1700000000.0, timestamps.SOURCE_EXIF, timestamps.PRECISION_SECOND)
        broken.append(item)
    report = stage2.apply_time_policy(broken)
    check(
        report["discarded_unusable"] == 60 and not report["usable"],
        "60 identische EXIF-Zeitstempel werden als defekt verworfen",
    )
    check(
        all(r.discarded_time and r.timestamp is None for r in broken),
        "die verworfene Zeit bleibt zur Nachvollziehbarkeit im Record",
    )

    # Eine echte Zeitachse bleibt unangetastet.
    good = []
    for index in range(10):
        item = stage2.ImageRecord(path=f"/z/{index}.jpg", file=f"{index}.jpg")
        item.set_time(1700000000.0 + index * 90000, timestamps.SOURCE_EXIF, "second")
        good.append(item)
    report = stage2.apply_time_policy(good)
    check(
        report["usable"] and all(r.timestamp is not None for r in good),
        "eine belastbare Zeitachse wird nicht angefasst",
    )


def test_landmarks() -> None:
    """Wahrzeichenerkennung: die drei besten Kandidaten je Bild, oder gar keiner."""
    import numpy as np

    from pipeline import landmarks as lm

    print("Wahrzeichen")

    class FakeEncoder:
        """Jeder Prompt auf einer eigenen Achse — sonst sind Prompts ununterscheidbar."""

        def encode_texts(self, prompts):
            size = len(prompts)
            vectors = np.zeros((size, size), dtype=np.float32)
            for index in range(size):
                vectors[index, index] = 1.0
            return vectors

    settings = lm.settings_from_args(landmarks=["A", "B"])
    width = 2 + len(lm.NEGATIVE_PROMPTS)

    def image(*dims: int):
        vector = np.zeros((1, width), dtype=np.float32)
        for dim in dims:
            vector[0, dim] = 1.0 / max(1.0, len(dims) ** 0.5)
        return vector

    encoder = FakeEncoder()
    check(
        lm.identify(encoder, image(0), settings) == [["A", "B", None]],
        "die Kandidaten kommen in der Reihenfolge ihrer Ähnlichkeit",
    )
    check(
        lm.identify(encoder, image(1), settings) == [["B", "A", None]],
        "ein anderes Bild dreht die Reihenfolge um",
    )
    check(
        lm.identify(encoder, image(2), settings) == [[None, None, None]],
        "Negativprompt gewinnt → kein Wahrzeichen",
    )
    check(
        lm.identify(encoder, image(0), lm.settings_from_args()) == [[None, None, None]],
        "ohne Kandidatenliste passiert nichts",
    )
    check(
        lm.settings_from_args(landmarks=["A", "A", "B"]).names == ["A", "B"],
        "Duplikate entfallen — sonst belegte ein Name zwei der drei Plätze",
    )
    # Regression: exp(1.0 * 100) sprengt float32 — die Zuordnung darf nicht NaN werden.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        check(
            lm.identify(encoder, image(0), settings)[0][0] == "A",
            "kein Überlauf bei Ähnlichkeit 1.0",
        )

    # Der Rangvergleich ist verdünnungsunabhängig: Softmax ist monoton, also ändert die
    # Zahl der Kandidaten die Reihenfolge nicht — nur die Wahrscheinlichkeiten. Genau
    # deshalb kommt die Auswahl ohne Obergrenze für die Kandidatenliste aus, während die
    # alte Wahrscheinlichkeitsschwelle (0.55) eine gebraucht hätte.
    def diluted(count: int):
        names = [f"L{index}" for index in range(count)]
        many = lm.settings_from_args(landmarks=names)
        vector = np.full((1, count + len(lm.NEGATIVE_PROMPTS)), 0.25, dtype=np.float32)
        vector[0, 0] = 0.30  # ein knapper Vorsprung, wie bei echten CLIP-Ähnlichkeiten
        return lm.identify(encoder, vector, many)[0][0], float(
            np.exp(30.0) / (np.exp(30.0) + (count + len(lm.NEGATIVE_PROMPTS) - 1) * np.exp(25.0))
        )

    winner_few, probability_few = diluted(2)
    winner_many, probability_many = diluted(200)
    check(
        winner_few == "L0" and winner_many == "L0",
        f"derselbe Sieger bei 2 wie bei 200 Kandidaten ({winner_many})",
    )
    check(
        probability_few > 0.55 > probability_many,
        f"obwohl seine Wahrscheinlichkeit von {probability_few:.2f} auf "
        f"{probability_many:.2f} fällt — unter die alte Schwelle 0.55",
    )

    summary = lm.summarise([["A", "B", None], [None, None, None], ["A", None, None]])
    check(summary["images_with_landmark"] == 2, "Zusammenfassung zählt nur Treffer")
    check(summary["per_landmark"] == {"A": 2}, "und zählt je Wahrzeichen den besten Rang")


def test_chapter_not_split_by_size() -> None:
    """Ein zusammenhängender Ort bleibt *ein* Kapitel, auch wenn er groß ist.

    Regression: eine Größengrenze (``--max-chapter-images``, Default 40) zerlegte jedes
    größere Kapitel rekursiv. Auf ``real_data`` machte das aus 375 Museumsfotos
    rechnerisch mindestens zehn Museumskapitel — und deckelte damit, was ein Kapitel
    überhaupt sein kann: ein Reisetag mit 180 Fotos war unmöglich. Der Mechanismus ist
    entfernt (BEFUNDE.md N.5, P.4).
    """
    print("Stage 2 – Kapitel werden nicht nach Größe zerlegt")
    embeddings = {}
    records = []
    base = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    for index in range(120):
        name = f"IMG-20240817-WA{index:04d}.jpg"
        path = f"/x/{name}"
        # Ein Ort, leicht variierende Aufnahmen: durchweg sehr ähnlich, aber nicht
        # identisch — so sieht ein Museumsbesuch im Einbettungsraum aus.
        jitter = np.array([0.0, 0.02 * (index % 5), 0.02 * (index % 3)], dtype=np.float32)
        vector = base + jitter
        embeddings[path] = (vector / np.linalg.norm(vector)).astype(np.float32)
        item = stage2.ImageRecord(path=path, file=name)
        item.received = "2024-08-17"
        records.append(item)

    events = stage2.cluster_events_hybrid(records, embeddings)
    count = stage2.assign_chapters(events, embeddings)
    check(count == 1, f"120 Fotos desselben Ortes bleiben ein Kapitel (tatsächlich {count})")
    sizes = {}
    for event in events:
        sizes[event.chapter] = sizes.get(event.chapter, 0) + len(event.images)
    check(
        max(sizes.values()) == 120,
        f"das Kapitel darf größer als die alte Grenze von 40 werden ({max(sizes.values())})",
    )


def test_section_floor() -> None:
    """Jeder Tagebuchabschnitt behält eine Mindestzahl Bilder.

    Regression: die globale Bremse (``max_total``) schützte je Abschnitt genau *ein*
    Bild und verteilte den Rest nach globalem Score. Ein Kapitel mit durchweg schwach
    punktenden Bildern bestand im Tagebuch damit aus einem einzigen Foto — auf
    ``real_data`` traf das 2 der 5 Kapitel bei 10 bzw. 13 vorhandenen Fotos.
    """
    print("Stage 2 – Untergrenze je Abschnitt")

    def make_event(chapter: int, count: int, score: float) -> stage2.Event:
        event = stage2.Event(event_id=chapter * 100, day="", origin="scene")
        event.chapter = chapter
        for index in range(count):
            item = stage2.ImageRecord(path=f"/x/k{chapter}_{index}.jpg", file=f"k{chapter}_{index}.jpg")
            item.score = score - index * 0.01
            item.selected = index == 0  # wie nach der Auswahl je Etappe
            event.images.append(item)
        return event

    # Kapitel 1 punktet stark, Kapitel 2 schwach — genau die Lage, in der die globale
    # Bremse Kapitel 2 auf sein einziges Pflichtbild zusammenstrich.
    events = [make_event(1, 8, score=0.9), make_event(2, 10, score=0.2)]
    floor = stage2._section_floor(events, min_per_section=3)
    per_chapter: dict = {}
    for img in floor:
        key = img.file.split("_")[0]
        per_chapter[key] = per_chapter.get(key, 0) + 1
    check(per_chapter.get("k1") == 3, f"starkes Kapitel bekommt 3 Bilder ({per_chapter.get('k1')})")
    check(per_chapter.get("k2") == 3, f"schwaches Kapitel auch ({per_chapter.get('k2')})")

    # Ein Abschnitt mit weniger Bildern als der Boden verlangt gibt her, was er hat.
    small = [make_event(3, 2, score=0.5)]
    check(len(stage2._section_floor(small, min_per_section=3)) == 2, "2 vorhandene Fotos → 2 im Boden")

    # min_per_section=1 ist der alte Stand und darf nichts hinzunehmen.
    events2 = [make_event(1, 8, score=0.9), make_event(2, 10, score=0.2)]
    old = stage2._section_floor(events2, min_per_section=1)
    check(len(old) == 2, f"mit 1 bleibt es bei je einem Bild ({len(old)})")


def test_undated_warning() -> None:
    """Eine Sammlung ohne Aufnahmezeiten muss das sagen, bevor sie gliedert."""
    print("Stage 2 – Warnung ohne Zeitachse")
    text = stage2.undated_warning(905)
    check("905" in text, "die Warnung nennt die Bildzahl")
    for phrase in ("NICHT nach Tagen", "Vermutung", "EXIF"):
        check(phrase in text, f"die Warnung nennt {phrase!r}")

    # Die Rückfrage ist optional und darf ohne Aufrufer nichts tun: Bibliotheken
    # dürfen nicht von sich aus auf eine Eingabe warten.
    import inspect

    signature = inspect.signature(stage2.run_stage2)
    check(
        signature.parameters["confirm"].default is None,
        "run_stage2 fragt ohne ausdrücklichen Aufrufer nicht nach",
    )
    check(
        stage2.UNDATED_CONFIRM_THRESHOLD > 0,
        f"unterhalb {stage2.UNDATED_CONFIRM_THRESHOLD} Bildern wird nur gewarnt",
    )

    # Stichprobe der Zeitabdeckung — die Grundlage der Warnung in der Oberfläche.
    coverage = timestamps.sample_coverage([])
    check(coverage.total == 0, "leere Sammlung ergibt eine leere Abdeckung")


def test_chapters() -> None:
    """Ohne Zeitachse übernehmen Kapitel die Gliederungsrolle des Tages."""
    print("Stage 2/3 – Kapitel")
    embeddings = {}
    records = []
    # Drei klar getrennte Motivgruppen, verteilt über die Sendereihenfolge.
    for group, vector in enumerate(
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    ):
        for index in range(4):
            name = f"IMG-20240817-WA{group * 4 + index:04d}.jpg"
            path = f"/x/{name}"
            embeddings[path] = vector.astype(np.float32)
            item = stage2.ImageRecord(path=path, file=name)
            item.received = "2024-08-17"
            records.append(item)

    events = stage2.cluster_events_hybrid(records, embeddings)
    count = stage2.assign_chapters(events, embeddings)
    check(count == 3, f"drei Motivgruppen ergeben drei Kapitel (tatsächlich {count})")
    check(
        all(event.chapter > 0 for event in events),
        "jede undatierte Etappe bekommt ein Kapitel",
    )

    payload = {"events": [event.to_json() for event in events]}
    chapters = stage3.group_chapters(stage3.undated_events(payload))
    check(len(chapters) == 3, "Stage 3 gruppiert die Etappen nach Kapitel")
    check(
        [c.number for c in chapters] == [1, 2, 3],
        "Kapitel erscheinen in der Reihenfolge, in der geteilt wurde",
    )
    check(
        all("2024-08-17" in c.received_note() for c in chapters),
        "das Empfangsdatum wird als Schranke ausgewiesen, nicht als Aufnahmedatum",
    )

    selection = {
        "image_count": 12,
        "time_coverage": {
            "total": 12,
            "by_source": {"filename_received": 12},
            "exif_ratio": 0.0,
        },
        "time_policy": {
            "usable": False,
            "axis": {"reason": "no_capture_time"},
            "demoted_received": 12,
            "received_days": ["2024-08-17", "2024-08-17"],
        },
    }
    note = stage3.time_note(selection)
    check(
        "Empfangsdaten" in note and "keines der 12" in note,
        f"Stage 3 benennt die fehlende Aufnahmezeit: {note!r}",
    )
    markdown = stage3.render_markdown(selection, [], {}, chapters=chapters)
    check(
        "Kapitel 1" in markdown and "entsprechen keinen Reisetagen" in markdown,
        "das Markdown warnt davor, Kapitel als Tage zu lesen",
    )
    check(
        datetime.now().strftime("%Y-%m-%d") not in markdown,
        "im Tagebuch steht nirgends das heutige Datum",
    )


# -- Personen und Stilprobe ------------------------------------------------


def test_people() -> None:
    """Angelernte Personen leben im Arbeitsspeicher — es gibt keinen Persistenzpfad."""
    print("Personen (nur im Speicher)")
    book = faces.People()
    person = book.add("Oma")
    check(book.add("Oma") == person, "derselbe Name legt keine zweite Person an")
    for i in range(3):
        book.add_embedding(person, np.random.default_rng(i).random(128).astype(np.float32))
    check(len(book) == 1 and book.all()[0].reference_count == 3, "drei Referenzen angelernt")

    references = faces.build_references(book.all())
    check(references[person][1].shape == (3, 128), "Embeddings kommen als Matrix heraus")

    check(book.purge() == 3, "purge löscht alle Embeddings")
    check(len(book) == 1 and book.all()[0].reference_count == 0,
          "die Person selbst bleibt nach dem Purge bestehen")
    book.delete(person)
    check(book.all() == [], "delete entfernt die Person")

    # Die eigentliche Zusage: nichts landet auf der Platte. Es gibt keinen Pfad, kein
    # Öffnen, kein Schließen — das Objekt ist die einzige Ablage.
    check(not hasattr(faces.People, "close") and not hasattr(faces.People, "path"),
          "die Sammlung hat keinen Datei- oder Verbindungsbegriff")


def test_style() -> None:
    print("Stilprobe")
    check(style.style_instruction("zu kurz") == "", "zu kurze Proben werden ignoriert")
    sample = "Der Hafen lag still im Morgenlicht. " * 12
    instruction = style.style_instruction(sample)
    check("STILVORGABE" in instruction and sample.strip()[:30] in instruction,
          "brauchbare Probe landet im System-Prompt")
    check("Übernimm keine Inhalte" in instruction,
          "die Anweisung trennt Stil ausdrücklich von Inhalt")
    caption_scope = style.style_instruction(sample, scope="caption")
    check("nur Tonfall und Satzbau" in caption_scope,
          "für Captions wirkt der Stil eingeschränkt")
    check(len(style.normalise_sample("x " * 20000)) <= style.MAX_STYLE_CHARS,
          "überlange Proben werden gekürzt")
    check(style.word_count(sample) == 72 and "Wörter" in style.describe_sample(sample),
          "Längenrückmeldung für die Oberfläche")


# -- Gesichter (mit Attrappen-Backend) -------------------------------------


def test_faces(workdir: str, source_dir: str) -> None:
    print("Gesichtserkennung")

    def vector(*values: float) -> np.ndarray:
        array = np.array(values, dtype=np.float32)
        return array / np.linalg.norm(array)

    oma = vector(1.0, 0.0, 0.0)
    freund = vector(0.0, 1.0, 0.0)
    references = {1: ("Oma", np.stack([oma])), 2: ("Freund X", np.stack([freund]))}

    treffer = faces.DetectedFace(box=(0, 0, 50, 50), embedding=vector(0.98, 0.05, 0.05))
    match = faces.match_face(treffer, references, threshold=0.42)
    check(match is not None and match.name == "Oma", "ein ähnliches Gesicht wird zugeordnet")

    fremd = faces.DetectedFace(box=(0, 0, 50, 50), embedding=vector(0.0, 0.0, 1.0))
    check(faces.match_face(fremd, references, 0.42) is None, "ein fremdes Gesicht bleibt unbenannt")

    mittig = faces.DetectedFace(box=(0, 0, 50, 50), embedding=vector(1.0, 1.0, 0.0))
    check(
        faces.match_face(mittig, references, 0.42, margin=0.05) is None,
        "bei zwei fast gleich guten Treffern wird nicht geraten",
    )
    check(
        faces.match_face(mittig, references, 0.42, margin=0.0) is not None,
        "ohne Mindestabstand entscheidet allein die Schwelle",
    )

    # Regression: es dürfen **keine** Bilddaten entstehen. Gesichtsausschnitte wurden
    # früher nach ``workdir/crops/<Person>/`` geschrieben — angezeigt hat sie niemand,
    # aber es waren Bilder von Gesichtern auf der Platte, neben der Zusage, dass nichts
    # geschrieben wird (siehe ``BEFUNDE.md`` P.7).
    check(
        not any(hasattr(faces, name) for name in ("export_crop", "pad_box", "safe_name")),
        "kein Weg mehr, Gesichtsausschnitte auf die Platte zu schreiben",
    )
    check(
        "crop_dir" not in inspect.signature(faces.settings_from_people).parameters
        and not hasattr(faces.FaceSettings(), "crop_dir"),
        "FaceSettings kennt kein Crop-Verzeichnis mehr",
    )

    settings = faces.FaceSettings(enabled=True)
    check(settings.resolved_threshold() == faces.DEFAULT_THRESHOLD,
          "ohne eigene Angabe gilt die Standardschwelle")
    check(faces.FaceSettings(enabled=True, threshold=0.7).resolved_threshold() == 0.7,
          "eine gesetzte Schwelle sticht den Standard")
    check(not settings.usable, "ohne angelegte Personen bleibt die Erkennung aus")
    settings.references = references
    check(settings.usable, "mit Personen ist sie nutzbar")

    source = sorted(
        os.path.join(source_dir, n)
        for n in os.listdir(source_dir)
        if n.lower().endswith((".jpg", ".jpeg"))
    )[0]

    # Eine Person darf je Bild nur einmal auftauchen
    class StubEncoder:
        def detect(self, path: str, min_face_size: int = 40):
            return [
                faces.DetectedFace(box=(0, 0, 60, 60), embedding=vector(0.99, 0.02, 0.0)),
                faces.DetectedFace(box=(80, 80, 140, 140), embedding=vector(0.95, 0.10, 0.0)),
                faces.DetectedFace(box=(0, 80, 60, 140), embedding=vector(0.02, 0.99, 0.0)),
            ]

    result = faces.analyse_image(StubEncoder(), source, settings)
    check(result.faces == 3, "alle Gesichter werden gemeldet")
    check(
        sorted(result.names) == ["Freund X", "Oma"],
        f"jede Person genau einmal je Bild (erhalten: {result.names})",
    )
    check(
        not os.path.isdir(os.path.join(workdir, "crops")),
        "und es entsteht dabei kein Verzeichnis mit Gesichtsausschnitten",
    )

    # Regression: die Stage-2-Zusammenfassung griff auf ``faces.backend`` zu — ein Feld,
    # das seit dem Entfernen des zweiten Backends nicht mehr existiert. Jeder Lauf mit
    # eingeschalteter Erkennung brach dort mit AttributeError ab. Der Fehler überlebte,
    # weil die Tests ``analyse_image``/``analyse_images`` direkt aufriefen und
    # ``_detect_faces`` übersprangen — ausgerechnet die Funktion mit dem Fehler war die
    # einzige ungeprüfte. Deshalb wird sie hier ganz aufgerufen.
    original = faces.analyse_images
    faces.analyse_images = lambda paths, settings, progress=True: {
        path: faces.ImageFaces(path=path, faces=2, matches=[faces.FaceMatch(treffer, 1, "Oma", 0.9)])
        for path in paths
    }
    try:
        record = stage2.ImageRecord(path=source, file=os.path.basename(source))
        summary = stage2._detect_faces([record], settings, progress=False)
    finally:
        faces.analyse_images = original

    check(summary.get("enabled") is True, "Stage 2 meldet die Erkennung als aktiv")
    check(record.people == ["Oma"], f"der Name landet am Record ({record.people})")
    check(summary.get("per_person") == {"Oma": 1}, f"Zählung je Person ({summary.get('per_person')})")
    check(
        "backend" not in summary,
        "die Zusammenfassung nennt kein Backend-Feld mehr (es gibt nur insightface)",
    )
    check(
        stage2._detect_faces([record], faces.FaceSettings(enabled=False), progress=False)
        == {"enabled": False},
        "ohne eingeschaltete Erkennung bleibt die Zusammenfassung leer",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Tests der Pipeline-Erweiterungen")
    parser.add_argument("--data", default="Data", help="Ordner mit Ausgangsbildern")
    parser.add_argument("--keep", action="store_true", help="Temporäres Verzeichnis behalten")
    args = parser.parse_args()

    if not os.path.isdir(args.data):
        raise SystemExit(f"Testdaten fehlen: {args.data!r}")

    workdir = tempfile.mkdtemp(prefix="extension-tests-")
    try:
        test_timestamps(workdir, args.data)
        test_hashindex()
        test_stage1_strategies(args.data, workdir)
        test_cluster()
        test_hybrid_events()
        test_time_policy()
        test_chapter_not_split_by_size()
        test_section_floor()
        test_undated_warning()
        test_chapters()
        test_landmarks()
        test_people()
        test_style()
        test_faces(workdir, args.data)
    finally:
        if args.keep:
            print(f"\nArbeitsverzeichnis: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} Test(s) fehlgeschlagen:")
        for failure in FAILURES:
            print(f"  - {failure}")
        raise SystemExit(1)
    print("Alle Tests bestanden.")


if __name__ == "__main__":
    main()
