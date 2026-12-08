"""Stage 3: aus der Stage-2-Auswahl wird ein Reisetagebuch.

Die Struktur ergibt sich aus den Daten, nicht aus dem Modell:

    Reise (Lücke > ``--trip-gap-days``) → Tag → Etappe → Bilder

und ohne Aufnahmezeiten stattdessen: Kapitel → Gruppe → Bilder.

Alle Fakten (Daten, Uhrzeiten, Bildanzahl) schreibt der Renderer deterministisch aus
der JSON. Das Modell schreibt ausschließlich Fließtext zu einem feststehenden Gerüst —
das begrenzt Halluzinationen und den Kontext je Anfrage: ein Request pro Tag bzw.
Kapitel plus einer pro Reise, nie die ganze Sammlung.

Backends: ``offline`` (Template, deterministisch, für Tests) und ``local`` (Textmodell
über ``pipeline.localllm``). Einen Cloud-Pfad gibt es nicht.
"""

from __future__ import annotations

import html
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Sequence

from tqdm import tqdm

from pipeline.progress import progress_bar

from pipeline.style import style_instruction

WEEKDAYS_DE = [
    "Montag",
    "Dienstag",
    "Mittwoch",
    "Donnerstag",
    "Freitag",
    "Samstag",
    "Sonntag",
]
MONTHS_DE = [
    "Januar",
    "Februar",
    "März",
    "April",
    "Mai",
    "Juni",
    "Juli",
    "August",
    "September",
    "Oktober",
    "November",
    "Dezember",
]


@dataclass
class Day:
    date: str  # ISO YYYY-MM-DD
    events: List[dict] = field(default_factory=list)

    @property
    def as_date(self) -> datetime:
        return datetime.strptime(self.date, "%Y-%m-%d")

    @property
    def image_count(self) -> int:
        return sum(int(event["image_count"]) for event in self.events)

    @property
    def selected_count(self) -> int:
        return sum(len(event["selected"]) for event in self.events)

    def label(self) -> str:
        moment = self.as_date
        return f"{WEEKDAYS_DE[moment.weekday()]}, {moment.day}. {MONTHS_DE[moment.month - 1]} {moment.year}"


@dataclass
class Trip:
    trip_id: int
    days: List[Day] = field(default_factory=list)

    @property
    def start(self) -> datetime:
        return self.days[0].as_date

    @property
    def end(self) -> datetime:
        return self.days[-1].as_date

    @property
    def image_count(self) -> int:
        return sum(day.image_count for day in self.days)

    def label(self) -> str:
        start, end = self.start, self.end
        if start.year == end.year and start.month == end.month:
            return f"{start.day}.–{end.day}. {MONTHS_DE[start.month - 1]} {start.year}"
        if start.year == end.year:
            return (
                f"{start.day}. {MONTHS_DE[start.month - 1]} – "
                f"{end.day}. {MONTHS_DE[end.month - 1]} {start.year}"
            )
        return f"{start:%d.%m.%Y} – {end:%d.%m.%Y}"


def clean_generated_text(text: str) -> str:
    """Entfernt Markdown-Überschriften und Meta-Zeilen aus der Modellantwort.

    Die Gliederung (Reise/Tag/Etappe) erzeugt der Renderer selbst; kleinere lokale
    Modelle setzen trotz Prompt gelegentlich eigene ``#``-Überschriften oder ein
    „Tagebucheintrag:“ davor. Beides würde die erzeugte Struktur doppeln.
    """
    lines: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if stripped.lower().rstrip(":") in {"tagebucheintrag", "eintrag", "einleitung"}:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def load_selection(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def is_undated(event: dict) -> bool:
    """Etappe ohne jedes Zeitsignal — sie hat keinen Platz im Kalender.

    Solche Etappen entstehen in Stage 2, wenn Bilder weder EXIF noch ein verwertbares
    Dateinamensmuster haben und sich auch keiner datierten Etappe semantisch zuordnen
    lassen (siehe ``pipeline.stage2.cluster_events_hybrid``).
    """
    return bool(event.get("undated")) or not event.get("day")


def group_days(selection: dict) -> List[Day]:
    by_date: Dict[str, Day] = {}
    for event in selection.get("events", []):
        if is_undated(event):
            continue
        day = by_date.setdefault(event["day"], Day(date=event["day"]))
        day.events.append(event)
    days = [by_date[key] for key in sorted(by_date)]
    for day in days:
        day.events.sort(key=lambda e: e.get("start") or "")
    return days


def undated_events(selection: dict) -> List[dict]:
    """Die Etappen ohne Datum, in der Reihenfolge, in der Stage 2 sie gebildet hat."""
    return [event for event in selection.get("events", []) if is_undated(event)]


@dataclass
class Chapter:
    """Gliederungsebene für Sammlungen ohne Zeitachse — der Ersatz für den „Tag“.

    Entsteht in ``pipeline.stage2.assign_chapters`` durch grobes Clustering der
    Etappenzentroide. Ein Kapitel ist damit eine inhaltliche, keine zeitliche Einheit:
    „die Bilder vom Meer“, nicht „der zweite Reisetag“.
    """

    number: int
    events: List[dict] = field(default_factory=list)

    @property
    def image_count(self) -> int:
        return sum(int(event["image_count"]) for event in self.events)

    @property
    def selected(self) -> List[dict]:
        return [image for event in self.events for image in event["selected"]]

    @property
    def received_range(self) -> List[str]:
        days = sorted(
            {day for event in self.events for day in (event.get("received_range") or [])}
        )
        return [days[0], days[-1]] if days else []

    def label(self) -> str:
        return f"Kapitel {self.number}"

    def received_note(self) -> str:
        """Die einzige belastbare Zeitaussage: die Aufnahme liegt *vor* dem Empfang."""
        days = self.received_range
        if not days:
            return ""
        first, last = days[0], days[-1]
        when = first if first == last else f"{first} bis {last}"
        return f"Empfangen am {when}; die Aufnahmen liegen davor, das Datum ist unbekannt."


def group_chapters(events: Sequence[dict]) -> List[Chapter]:
    """Undatierte Etappen zu Kapiteln bündeln, sortiert nach Kapitelnummer.

    Die Nummer trägt die Reihenfolge, in der die Bilder geteilt wurden (siehe
    ``pipeline.stage2._order_chapters_by_sequence``) — eine Reihenfolge, kein Datum.
    """
    by_number: Dict[int, Chapter] = {}
    for event in events:
        number = int(event.get("chapter") or 0)
        chapter = by_number.setdefault(number, Chapter(number=number))
        chapter.events.append(event)
    return [by_number[key] for key in sorted(by_number)]


def group_trips(days: Sequence[Day], trip_gap_days: float = 2.0) -> List[Trip]:
    """Aufeinanderfolgende Tage zu Reisen bündeln; große Lücken trennen zwei Reisen."""
    trips: List[Trip] = []
    for day in days:
        if trips:
            gap = (day.as_date - trips[-1].days[-1].as_date).days
            if gap <= trip_gap_days:
                trips[-1].days.append(day)
                continue
        trips.append(Trip(trip_id=len(trips) + 1, days=[day]))
    return trips


def _time_range(event: dict) -> str:
    if not event.get("start") or not event.get("end"):
        return "ohne Zeitangabe"
    start = datetime.fromisoformat(event["start"])
    end = datetime.fromisoformat(event["end"])
    if start.strftime("%H:%M") == end.strftime("%H:%M"):
        return start.strftime("%H:%M")
    return f"{start:%H:%M}–{end:%H:%M}"


def _image_time(image: dict) -> str:
    """Uhrzeit eines Bildes — geschätzte Zeiten werden als solche gekennzeichnet."""
    if not image.get("iso"):
        return "ohne Zeit"
    moment = datetime.fromisoformat(image["iso"])
    if image.get("time_source") == "inferred":
        return f"~{moment:%H:%M} (geschätzt)"
    return f"{moment:%H:%M}"


def day_outline(day: Day) -> str:
    """Kompakte, faktische Beschreibung eines Tages als Modell-Eingabe."""
    lines = [f"Datum: {day.label()}", f"Fotos an diesem Tag: {day.image_count}"]
    for index, event in enumerate(day.events, start=1):
        lines.append(f"- Etappe {index} ({_time_range(event)}, {event['image_count']} Fotos)")
        for image in event["selected"]:
            caption = image.get("caption") or "(keine Beschreibung)"
            tags = ", ".join(image.get("tags", [])[:4])
            people = ", ".join(image.get("people", []))
            line = f"    * {_image_time(image)} — {caption}"
            if tags:
                line += f" [{tags}]"
            if people:
                line += f" (erkannt: {people})"
            lines.append(line)
    if any(img.get("time_source") == "inferred" for e in day.events for img in e["selected"]):
        lines.append(
            "Hinweis: mit „geschätzt“ markierte Uhrzeiten stammen nicht aus dem Bild, "
            "sondern aus der inhaltlichen Zuordnung zu dieser Etappe."
        )
    return "\n".join(lines)


def chapter_outline(chapter: Chapter) -> str:
    """Faktenblatt eines Kapitels (Bildinhalt statt Chronologie)."""
    lines = [
        f"{chapter.label()} — kein Aufnahmedatum bekannt.",
        f"{chapter.image_count} Fotos in {len(chapter.events)} inhaltlich "
        "zusammengehörigen Gruppen.",
    ]
    note = chapter.received_note()
    if note:
        lines.append(note)
    for index, event in enumerate(chapter.events, start=1):
        lines.append(f"- Gruppe {index} ({event['image_count']} Fotos):")
        for image in event["selected"]:
            caption = image.get("caption") or "(keine Beschreibung)"
            tags = ", ".join(image.get("tags", [])[:4])
            people = ", ".join(image.get("people", []))
            line = f"    * {caption}"
            if tags:
                line += f" [{tags}]"
            if people:
                line += f" (erkannt: {people})"
            lines.append(line)
    return "\n".join(lines)


def render_chapter_offline(chapter: Chapter) -> str:
    """Ohne Textmodell bleibt die Aufzählung der Motive — die Überschrift steht schon."""
    parts: List[str] = []
    note = chapter.received_note()
    if note:
        parts.append(f"_{note}_")
    for image in chapter.selected:
        parts.append(f"- {image.get('caption') or '(keine Beschreibung)'}")
    return "\n".join(parts)


def trip_outline(trip: Trip) -> str:
    lines = [
        f"Reise {trip.trip_id}: {trip.label()}",
        f"{len(trip.days)} Tage, {trip.image_count} Fotos insgesamt.",
        "Tagesübersicht:",
    ]
    for day in trip.days:
        motifs = [
            image.get("caption", "")
            for event in day.events
            for image in event["selected"]
        ]
        summary = "; ".join(m for m in motifs[:4] if m)
        lines.append(f"- {day.label()}: {len(day.events)} Etappen — {summary}")
    return "\n".join(lines)


# -- Offline-Backend -------------------------------------------------------


def render_day_offline(day: Day) -> str:
    parts: List[str] = []
    for index, event in enumerate(day.events, start=1):
        parts.append(f"**{_time_range(event)} — Etappe {index}**")
        for image in event["selected"]:
            caption = image.get("caption") or "(keine Beschreibung)"
            parts.append(f"- {_image_time(image)} — {caption}")
        parts.append("")
    return "\n".join(parts).strip()


def render_trip_intro_offline(trip: Trip) -> str:
    events = sum(len(day.events) for day in trip.days)
    return (
        f"Diese Reise umfasst {len(trip.days)} Tage ({trip.label()}) mit {events} Etappen "
        f"und insgesamt {trip.image_count} Fotos."
    )


# ------------------ LLM-Backend ---------------------------------------

NARRATIVE_SYSTEM = """Du schreibst ein persönliches Reisetagebuch. Als Material \
bekommst du automatisch erzeugte Beschreibungen der Fotos eines Tages, in ihrer \
zeitlichen Reihenfolge.

Deine Aufgabe ist nicht, die Fotos zu beschreiben, sondern den Tag zu erzählen.

So klingt es falsch (Bildbeschreibung):
„Ein breiter gepflasterter Platz mit mehreren Personen vor einem großen Säulenbau unter \
blauem Himmel. Im Hintergrund sind Statuen zu erkennen, rechts ein beleuchtetes Bauwerk.“

So klingt es richtig (Erzählung):
„Am Nachmittag standen wir vor dem Brandenburger Tor, zwischen Leuten, die in alle \
Richtungen unterwegs waren. Abends kamen wir noch einmal zurück, da konnten wir das Tor \
im dunkeln nochmal betrachten.“

So schreibst du:
- **Erzähle den Ablauf**: wohin es ging, was dort geschah, was danach kam. Die Reihenfolge \
der Etappen ist der Tagesablauf und darf als Bewegung erzählt werden („danach ging es \
weiter zu…“, „am Abend noch einmal…“).
- **Fasse zusammen.** Mehrere Aufnahmen desselben Ortes sind *ein* Moment, nicht fünf. \
Ein Tag mit zwanzig Fotos braucht keine zwanzig Sätze.
- **Behalte, was hängen bleibt**: der Ort, die Tageszeit, was man dort tat. Bodenbeläge, \
Materialien und die Zahl der Personen gehören nicht in ein Tagebuch.
- **Vergangenheit, Ich- oder Wir-Form.** Das „ich“ ist die Person hinter der Kamera oder \
die in den Cpations „ich“ genannte Person. Alle \
Personen, die in den Beschreibungen vorkommen, sind andere Leute: schreibe über sie in \
der dritten Person oder lass sie weg. Zwei Beschreibungen mit „eine Person“ meinen nicht \
dieselbe Person.
- **Bleib bei den Daten.** Erzählerische Übergänge zwischen Etappen sind erlaubt, \
erfundene Inhalte nicht: „danach ging es zum Fernsehturm“ folgt aus den Daten, „wir \
freuten uns auf den Abend“ nicht.
- **Was du nicht weißt, lässt du weg** — statt es mit „vermutlich“ oder „wirkt“ \
abzusichern. Die Beschreibungen stammen aus einer automatischen Analyse und können \
ungenau sein. Ein kurzer klarer Absatz ist besser als ein aufgefüllter.
- **Zeitangaben nur aus den Daten.** Steht dort „kein Aufnahmedatum bekannt“, nenne weder \
Datum noch Wochentag noch Tageszeit und behaupte keine Dauer und keine Abfolge. Ein \
Empfangsdatum ist der Tag, an dem die Fotos geteilt wurden, nie der Tag der Aufnahme.
- Deutsch, Fließtext in Absätzen, sachlicher Ton, keine Emojis.

Nie: über das Foto sprechen („zu sehen ist“, „das Bild zeigt“, „im Vordergrund“, „im \
Hintergrund“, „die Aufnahme“) — der Leser hat die Fotos daneben. Nie über Kamera, \
Bildqualität, Perspektive oder die Metadaten selbst schreiben („die Aufnahmezeit \
zeigt…“). Keine Überschriften, keine Aufzählungen, kein Markdown."""


def _photo_count(chapter: Chapter) -> str:
    """Überschriftenangabe „N von M Fotos“ — beides, weil beides gemeint sein kann.

    Beide Zahlen, weil die Auswahl der Kern der Pipeline ist und sichtbar gehört: auf
    ``real_data`` wichen sie in 30 von 74 Kapiteln ab, im Extremfall „209 Fotos“ über
    74 gezeigten. Der Sonderfall „1 Foto“ vermeidet das falsche „1 Fotos“.
    """
    shown, total = len(chapter.selected), chapter.image_count
    if total == 1:
        return "1 Foto"
    if shown >= total:
        return f"{total} Fotos"
    return f"{shown} von {total} Fotos"


def _chapter_length(chapter: Chapter) -> str:
    """Verlangte Textlänge, gekoppelt an die Zahl der Bildbeschreibungen.

    Eine feste Vorgabe („4–6 Sätze“) geht an beiden Enden schief: bei einem einzigen
    Foto *muss* das Modell erfinden, um sie zu erfüllen — Erfindung ist dann keine
    Modellschwäche, sondern eine Anweisung. Bei 86 Beschreibungen entstehen umgekehrt
    1,3 Wörter je Bild, also Allgemeinplätze.
    """
    count = len(chapter.selected)
    if count <= 1:
        return "einen bis zwei Sätze"
    if count <= 3:
        return "zwei bis drei Sätze"
    if count <= 8:
        return "vier bis sechs Sätze"
    if count <= 20:
        return "einen Absatz von etwa 120 Wörtern"
    if count <= 40:
        return "zwei Absätze von zusammen etwa 220 Wörtern"
    # Ein Kapitel darf so groß werden wie ein Reisetag (auf ``real_data`` bis 380 Fotos,
    # rund 57 ausgewählt). Ohne diese beiden Stufen fielen 57 Beschreibungen auf 220
    # Wörter zurück — unter 4 Wörter je Bild, also Allgemeinplätze. Die Obergrenze
    # orientiert sich an ``--words-per-day``.
    if count <= 80:
        return "drei Absätze von zusammen etwa 350 Wörtern"
    return "vier Absätze von zusammen etwa 500 Wörtern"


def _build_writer(
    backend: str,
    model: Optional[str],
    llm_url: Optional[str],
):
    """Erzeugt das Text-Backend; es bietet ``text(system, prompt, max_tokens)``."""
    if backend != "local":
        raise ValueError(f"unbekanntes Text-Backend: {backend}")
    from pipeline import localllm

    writer = localllm.LocalBackend(
        base_url=localllm.resolve_base_url(llm_url),
        text_model=model or localllm.DEFAULT_TEXT_MODEL,
    )
    writer.require_ready([writer.text_model])
    return writer, writer.text_model


def _generate_texts(
    trips: Sequence[Trip],
    writer,
    words_per_day: int,
    workers: int,
    progress: bool,
    chapters: Sequence[Chapter] = (),
    style_sample: str = "",
) -> Dict[str, str]:
    """Liefert einen Text je Tag/Reise/Kapitel, gekeyt über 'day:'/'trip:'/'chapter:'."""
    system = NARRATIVE_SYSTEM + style_instruction(style_sample)
    jobs: List[tuple] = []
    for trip in trips:
        jobs.append(
            (
                f"trip:{trip.trip_id}",
                "Schreibe eine kurze Einleitung (3–5 Sätze) für diese Reise:\n\n"
                + trip_outline(trip),
                600,
            )
        )
        for day in trip.days:
            jobs.append(
                (
                    f"day:{day.date}",
                    f"Erzähle diesen Tag (etwa {words_per_day} Wörter, 1–3 Absätze). "
                    "Folge dem Ablauf der Etappen, aber zähle die Fotos nicht auf — "
                    "schreibe, wie der Tag verlief:\n\n" + day_outline(day),
                    2000,
                )
            )

    for chapter in chapters:
        jobs.append(
            (
                f"chapter:{chapter.number}",
                "Für diese Bilder ist kein Aufnahmedatum bekannt. Erzähle "
                f"{_chapter_length(chapter)} von dem, was hier passiert ist — nicht, "
                "was auf den Fotos zu sehen ist. Nenne kein Datum, keinen Wochentag "
                "und keine Uhrzeit, und behaupte keinen zeitlichen Abstand zwischen "
                "den Gruppen:\n\n" + chapter_outline(chapter),
                # Wie beim Tagestext: das Budget muss die längste Stufe aus
                # ``_chapter_length`` (500 Wörter) mit Reserve tragen, sonst bricht die
                # Antwort mitten im Satz ab.
                2000,
            )
        )

    results: Dict[str, str] = {}
    bar = progress_bar(total=len(jobs), desc="Narrativ", unit="req", disable=not progress)

    def run(job: tuple) -> None:
        key, prompt, max_tokens = job
        try:
            results[key] = clean_generated_text(
                writer.text(
                    system=system,
                    prompt=prompt,
                    max_tokens=max_tokens,
                )
            )
        except Exception as exc:  # noqa: BLE001 - ein Tag darf den Lauf nicht abbrechen
            results[key] = ""
            tqdm.write(f"[narrativ] {key} übersprungen: {exc}")
        finally:
            bar.update(1)

    try:
        if workers <= 1:
            for job in jobs:
                run(job)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(run, jobs))
    finally:
        bar.close()

    results["__usage__"] = json.dumps(writer.usage.as_dict(), ensure_ascii=False)
    return results


# -- Rendering -------------------------------------------------------------


def render_markdown(
    selection: dict,
    trips: Sequence[Trip],
    texts: Optional[Dict[str, str]] = None,
    title: str = "Reisetagebuch",
    image_dir: Optional[str] = None,
    output_dir: str = ".",
    chapters: Sequence[Chapter] = (),
) -> str:
    texts = texts or {}
    lines: List[str] = [f"# {title}", ""]
    lines.append(
        f"_Automatisch erzeugt aus {selection.get('image_count', 0)} Fotos "
        f"({selection.get('selected_count', 0)} ausgewählt, "
        f"{selection.get('event_count', 0)} Etappen)._"
    )
    note = time_note(selection)
    if note:
        lines.extend(["", f"_{note}_"])
    lines.append("")

    for trip in trips:
        lines.append(f"## Reise {trip.trip_id} — {trip.label()}")
        lines.append("")
        lines.append(texts.get(f"trip:{trip.trip_id}") or render_trip_intro_offline(trip))
        lines.append("")
        for day in trip.days:
            lines.append(f"### {day.label()}")
            lines.append("")
            day_text = texts.get(f"day:{day.date}")
            lines.append(day_text or render_day_offline(day))
            lines.append("")
            if image_dir:
                for event in day.events:
                    for image in event["selected"]:
                        rel = os.path.relpath(
                            os.path.join(image_dir, image["file"]), start=output_dir
                        )
                        caption = image.get("caption") or image["file"]
                        lines.append(f"![{caption}]({rel})")
                lines.append("")

    if chapters:
        if trips:  # nur ein Anhang zu einer datierten Reise
            lines.append("## Ohne Datum")
            lines.append("")
        lines.append(f"_{undated_intro(selection, bool(trips))}_")
        lines.append("")
        # Ohne datierte Reise sind die Kapitel die oberste Ebene des Dokuments, sonst
        # hängen sie unter „Ohne Datum“.
        heading = "###" if trips else "##"
        for chapter in chapters:
            lines.append(f"{heading} {chapter.label()} — {_photo_count(chapter)}")
            lines.append("")
            lines.append(
                texts.get(f"chapter:{chapter.number}") or render_chapter_offline(chapter)
            )
            lines.append("")
            if image_dir:
                for image in chapter.selected:
                    rel = os.path.relpath(
                        os.path.join(image_dir, image["file"]), start=output_dir
                    )
                    caption = image.get("caption") or image["file"]
                    lines.append(f"![{caption}]({rel})")
                lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def undated_intro(selection: dict, as_appendix: bool) -> str:
    """Erklärt der Leserin, warum dieses Tagebuch keine Daten trägt.

    Der Satz steht bewusst vor den Kapiteln: dass die Gliederung inhaltlich und nicht
    zeitlich ist, muss man wissen, bevor man sie liest — sonst liest man Kapitel 1 bis
    N als Tag 1 bis N.
    """
    policy = selection.get("time_policy") or {}
    lead = (
        "Für diese Bilder ließ sich keine Aufnahmezeit ermitteln."
        if as_appendix
        else "Diese Sammlung enthält keine verwertbaren Aufnahmezeiten."
    )
    reason = {
        "no_capture_time": (
            " Die Dateien tragen nur Empfangsdaten — so benennt ein Messenger die "
            "Bilder beim Download, das Aufnahmedatum geht beim Versand verloren."
        ),
        "no_resolution": (
            " Die vorhandenen Zeitstempel liegen alle auf demselben Wert und sind "
            "damit unbrauchbar."
        ),
    }.get(str((policy.get("axis") or {}).get("reason", "")), "")
    return (
        lead
        + reason
        + " Die Kapitel sind deshalb nach Bildinhalt gebildet und in der Reihenfolge "
        "geordnet, in der die Bilder geteilt wurden. Sie entsprechen keinen Reisetagen."
    )


def time_note(selection: dict) -> str:
    """Ein Satz darüber, wie belastbar die Zeitachse dieses Tagebuchs ist.

    Steht bewusst ganz oben in der Ausgabe: ob die Chronologie gemessen oder geraten
    ist, ist für die Leserin die wichtigste Einordnung des ganzen Dokuments.
    """
    coverage = selection.get("time_coverage") or {}
    by_source = coverage.get("by_source") or {}
    total = int(coverage.get("total") or 0)
    if not total:
        return ""
    exif = int(by_source.get("exif", 0))
    if exif == total:
        return ""

    # Sonderfall mit eigener Erklärung: es gibt überhaupt keine Aufnahmezeit. Eine
    # Aufzählung „0 von 1184 haben EXIF, 1184 stammen aus dem Dateinamen“ wäre hier
    # irreführend — der Dateiname datiert ja nicht die Aufnahme.
    policy = selection.get("time_policy") or {}
    received = int(by_source.get("filename_received", 0))
    if not policy.get("usable", True) and received:
        days = policy.get("received_days") or []
        span = ""
        if days:
            first, last = days[0], days[-1]
            span = f" (empfangen am {first}" + ("" if first == last else f"–{last}") + ")"
        return (
            f"Zeitachse: keines der {total} Fotos trägt eine Aufnahmezeit. Die Daten in "
            f"den Dateinamen sind Empfangsdaten{span} und datieren nicht die Aufnahme; "
            "die Gliederung stammt deshalb aus dem Bildinhalt."
        )

    # ``time_coverage`` beschreibt, was in den *Dateien* stand — vor der Zuordnung in
    # Stage 2. Die semantisch zugeordneten Bilder sind deshalb eine Teilmenge der
    # Bilder ohne Signal und dürfen nicht zusätzlich gezählt werden.
    inferred = int(selection.get("inferred_time_count") or 0)
    # Herabgestufte Empfangsdaten zählen wie „kein Signal“: für die Chronologie sind
    # sie genau das. Ohne sie hier mitzuzählen käme eine zu optimistische Bilanz heraus.
    without_signal = int(by_source.get("none", 0)) + int(
        policy.get("demoted_received") or 0
    )
    still_undated = max(0, without_signal - inferred)

    parts = [f"Zeitachse: {exif} von {total} Fotos haben eine echte Aufnahmezeit (EXIF)"]
    filename = int(by_source.get("filename", 0))
    if filename:
        parts.append(f"bei {filename} stammt das Datum nur aus dem Dateinamen")
    if received:
        parts.append(
            f"{received} tragen lediglich ein Empfangsdatum, das die Aufnahme nicht datiert"
        )
    if inferred:
        parts.append(f"{inferred} wurden über den Bildinhalt einer Etappe zugeordnet")
    if still_undated:
        parts.append(f"{still_undated} bleiben ohne Datum")
    return ", ".join(parts) + "."


#: Kantenlänge der eingebetteten Bilder. Nicht ``llmcommon.MAX_IMAGE_EDGE`` (1024)
#: mitbenutzen — der Wert ist auf Vision-Modelle gerechnet, dieser aufs Ansehen und
#: Ausdrucken. Gemessen auf ``real_data_exif`` (base64, JPEG q82): 800 px ≈ 126 KB je
#: Bild, 1200 px ≈ 303 KB, 1600 px ≈ 543 KB. Bei 136 ausgewählten Bildern sind das
#: 18 / 42 / 76 MB — 1200 ist der Punkt, an dem ein Bild auf halber Seitenbreite noch
#: scharf ist, ohne dass die Datei unhandlich wird.
EMBED_MAX_EDGE = 1200


def _figure(image: dict, image_dir: str, output_dir: str, embed: bool, max_edge: int) -> str:
    """Ein ``<figure>`` der Galerie — eingebettet oder relativ verlinkt.

    **Eingebettet ist der Normalfall.** Die Oberfläche legt die Bilder in ein
    Sitzungsverzeichnis, das beim Beenden gelöscht wird — eine heruntergeladene
    ``diary.html`` mit relativen Pfaden zeigt dauerhaft nichts an. Relative Pfade nur
    für den CLI-Fall, wo das Arbeitsverzeichnis stehen bleibt.
    """
    source = os.path.join(image_dir, image["file"])
    caption = image.get("caption") or image["file"]
    if embed:
        from pipeline.llmcommon import encode_image_base64

        try:
            src = "data:image/jpeg;base64," + encode_image_base64(source, max_edge=max_edge)
        except Exception:  # noqa: BLE001 - ein unlesbares Bild darf das Tagebuch nicht kippen
            return ""
    else:
        src = html.escape(os.path.relpath(source, start=output_dir))
    return (
        f'<figure><img src="{src}" alt="{html.escape(caption)}">'
        f"<figcaption>{html.escape(caption)}</figcaption></figure>"
    )


def render_html(markdown_title: str, selection: dict, trips: Sequence[Trip],
                texts: Optional[Dict[str, str]], image_dir: Optional[str],
                output_dir: str, chapters: Sequence[Chapter] = (),
                embed_images: bool = True, max_edge: int = EMBED_MAX_EDGE) -> str:
    """Schlichte HTML-Ansicht mit Bildern — zum Durchblättern, Ausdrucken und Sichern.

    Mit ``embed_images`` (Default) **eine einzige, in sich geschlossene Datei**: die
    Bilder stecken als ``data:``-URI darin, das PDF macht der Druckdialog des Browsers.
    """
    texts = texts or {}
    out: List[str] = [
        "<!doctype html>",
        '<html lang="de"><head><meta charset="utf-8">',
        f"<title>{html.escape(markdown_title)}</title>",
        "<style>",
        "body{font-family:Georgia,serif;max-width:52rem;margin:2rem auto;padding:0 1rem;"
        "line-height:1.6;color:#222}",
        "h1,h2,h3{font-family:system-ui,sans-serif;line-height:1.25}",
        "h2{margin-top:3rem;border-bottom:1px solid #ddd;padding-bottom:.3rem}",
        ".gallery{display:flex;flex-wrap:wrap;gap:.6rem;margin:1rem 0}",
        ".gallery figure{margin:0;width:15rem}",
        ".gallery img{width:100%;height:10rem;object-fit:cover;border-radius:.3rem}",
        ".gallery figcaption{font-size:.8rem;color:#555;font-family:system-ui,sans-serif}",
        ".meta{color:#666;font-size:.9rem}",
        # Druckansicht: der Weg zum PDF führt über den Browser, also muss die Seite
        # den Umbruch überstehen. Bilder werden vollständig gezeigt statt beschnitten —
        # im Tagebuch zählt das Motiv, nicht die gleichmäßige Kachelhöhe.
        "@media print{",
        "  body{max-width:none;margin:0;font-size:11pt;color:#000}",
        "  h2{margin-top:1.2rem;break-before:page}",
        "  h2:first-of-type{break-before:auto}",
        "  h3{break-after:avoid}",
        "  p{orphans:3;widows:3}",
        "  .gallery{display:grid;grid-template-columns:1fr 1fr;gap:.5rem}",
        "  .gallery figure{width:auto;break-inside:avoid}",
        "  .gallery img{height:auto;max-height:8cm;object-fit:contain}",
        "  .meta{color:#444}",
        "}",
        "</style></head><body>",
        f"<h1>{html.escape(markdown_title)}</h1>",
        f'<p class="meta">Automatisch erzeugt aus {selection.get("image_count", 0)} Fotos '
        f'({selection.get("selected_count", 0)} ausgewählt, '
        f'{selection.get("event_count", 0)} Etappen).</p>',
    ]
    note = time_note(selection)
    if note:
        out.append(f'<p class="meta">{html.escape(note)}</p>')
    for trip in trips:
        out.append(f"<h2>Reise {trip.trip_id} — {html.escape(trip.label())}</h2>")
        intro = texts.get(f"trip:{trip.trip_id}") or render_trip_intro_offline(trip)
        out.append(f"<p>{html.escape(intro)}</p>")
        for day in trip.days:
            out.append(f"<h3>{html.escape(day.label())}</h3>")
            text = texts.get(f"day:{day.date}")
            if text:
                for paragraph in text.split("\n\n"):
                    if paragraph.strip():
                        out.append(f"<p>{html.escape(paragraph.strip())}</p>")
            else:
                out.append(f"<pre>{html.escape(render_day_offline(day))}</pre>")
            if image_dir:
                out.append('<div class="gallery">')
                for event in day.events:
                    for image in event["selected"]:
                        out.append(
                            _figure(image, image_dir, output_dir, embed_images, max_edge)
                        )
                out.append("</div>")

    if chapters:
        if trips:
            out.append("<h2>Ohne Datum</h2>")
        out.append(f'<p class="meta">{html.escape(undated_intro(selection, bool(trips)))}</p>')
        level = "h3" if trips else "h2"
        for chapter in chapters:
            out.append(
                f"<{level}>{html.escape(chapter.label())} — "
                f"{_photo_count(chapter)}</{level}>"
            )
            text = texts.get(f"chapter:{chapter.number}")
            if text:
                for paragraph in text.split("\n\n"):
                    if paragraph.strip():
                        out.append(f"<p>{html.escape(paragraph.strip())}</p>")
            else:
                out.append(f"<pre>{html.escape(render_chapter_offline(chapter))}</pre>")
            if image_dir:
                out.append('<div class="gallery">')
                for image in chapter.selected:
                    out.append(_figure(image, image_dir, output_dir, embed_images, max_edge))
                out.append("</div>")
    out.append("</body></html>")
    return "\n".join(out)


def run_stage3(
    selection_path: str,
    output_markdown: str,
    output_html: Optional[str] = None,
    backend: str = "local",
    model: Optional[str] = None,
    llm_url: Optional[str] = None,
    title: str = "Reisetagebuch",
    trip_gap_days: float = 2.0,
    words_per_day: int = 180,
    workers: int = 4,
    image_dir: Optional[str] = None,
    progress: bool = True,
    style_sample: str = "",
    #: Bilder als ``data:``-URI ins HTML legen statt relativ zu verlinken. Default an —
    #: siehe ``_figure``, warum ein relativer Pfad für die Oberfläche unbrauchbar ist.
    embed_images: bool = True,
    embed_max_edge: int = EMBED_MAX_EDGE,
) -> Dict[str, object]:
    selection = load_selection(selection_path)
    days = group_days(selection)
    undated = undated_events(selection)
    if not days and not undated:
        raise SystemExit(f"{selection_path} enthält keine Events.")
    trips = group_trips(days, trip_gap_days=trip_gap_days)
    chapters = group_chapters(undated)

    texts: Dict[str, str] = {}
    usage: Dict[str, object] = {}
    model_name: Optional[str] = None
    if backend == "local":
        writer, model_name = _build_writer(
            backend=backend,
            model=model,
            llm_url=llm_url,
        )
        texts = _generate_texts(
            trips,
            writer=writer,
            words_per_day=words_per_day,
            workers=workers,
            progress=progress,
            chapters=chapters,
            style_sample=style_sample,
        )
        usage = json.loads(texts.pop("__usage__", "{}"))

    output_dir = os.path.dirname(os.path.abspath(output_markdown))
    os.makedirs(output_dir, exist_ok=True)
    markdown = render_markdown(
        selection,
        trips,
        texts,
        title=title,
        image_dir=image_dir,
        output_dir=output_dir,
        chapters=chapters,
    )
    with open(output_markdown, "w", encoding="utf-8") as handle:
        handle.write(markdown)

    if output_html:
        html_dir = os.path.dirname(os.path.abspath(output_html))
        os.makedirs(html_dir, exist_ok=True)
        with open(output_html, "w", encoding="utf-8") as handle:
            handle.write(
                render_html(
                    title, selection, trips, texts, image_dir, html_dir, chapters,
                    embed_images=embed_images, max_edge=embed_max_edge,
                )
            )

    return {
        "markdown": output_markdown,
        "html": output_html,
        "trips": len(trips),
        "days": len(days),
        "undated_groups": len(undated),
        "chapters": len(chapters),
        "backend": backend,
        "model": model_name,
        "usage": usage,
    }
