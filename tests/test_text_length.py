#!/usr/bin/env python3
"""Tests der Textlängen in Stage 3 — ohne Modell, ohne Netzwerk.

Geprüft wird die Länge als *Vorgabe*: welche Wort- bzw. Satzzahl in den Prompt geht,
ob sie zur Zahl der Bildbeschreibungen passt und ob das Token-Budget die verlangte
Länge überhaupt zulässt. Was das Modell daraus macht, ist hier nicht messbar — dafür
gibt es ``tools/measure_runtime.py`` gegen einen echten Server.

    python tests/test_text_length.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import stage3

FAILURES: list = []


def check(condition: bool, message: str) -> None:
    if condition:
        print(f"  ok   {message}")
    else:
        print(f"  FAIL {message}")
        FAILURES.append(message)


# -- Fixtures --------------------------------------------------------------


def make_image(caption: str = "Ein Brunnen auf einem Platz.", iso: str = "2023-07-01T10:00:00") -> dict:
    return {"file": "x.jpg", "caption": caption, "tags": ["platz"], "iso": iso}


def make_event(day: str, count: int, selected: int, start: str = "10:00") -> dict:
    return {
        "day": day,
        "start": f"{day}T{start}:00",
        "end": f"{day}T{start}:00",
        "image_count": count,
        "selected": [make_image(iso=f"{day}T{start}:00") for _ in range(selected)],
    }


def make_day(date: str, events: int = 2, selected_per_event: int = 3) -> stage3.Day:
    return stage3.Day(
        date=date,
        events=[make_event(date, 10, selected_per_event) for _ in range(events)],
    )


def make_chapter(number: int, selected: int) -> stage3.Chapter:
    """Ein Kapitel mit genau ``selected`` Bildbeschreibungen — die Größe, an der
    ``_chapter_length`` die verlangte Textlänge festmacht."""
    return stage3.Chapter(
        number=number,
        events=[{"image_count": selected * 3, "selected": [make_image() for _ in range(selected)]}],
    )


class RecordingWriter:
    """Attrappe für das Textmodell: merkt sich jeden Prompt und liefert ``words`` Wörter."""

    def __init__(self, words: int = 50) -> None:
        self.calls: list = []
        self.words = words
        self.text_model = "attrappe"
        self.usage = _StubUsage()

    def text(self, system: str, prompt: str, max_tokens: int = 2000, model=None) -> str:
        self.calls.append({"system": system, "prompt": prompt, "max_tokens": max_tokens})
        return " ".join(f"wort{i}" for i in range(self.words))


class _StubUsage:
    def as_dict(self) -> dict:
        return {"requests": 0, "input_tokens": 0, "output_tokens": 0}


def jobs_for(
    days: int = 2, chapters: tuple = (), words_per_day: int = 180, writer_words: int = 50
):
    """``_generate_texts`` einmal laufen lassen und die aufgezeichneten Prompts liefern."""
    day_list = [make_day(f"2023-07-0{i + 1}") for i in range(days)]
    trips = stage3.group_trips(day_list) if day_list else []
    chapter_list = [make_chapter(n + 1, size) for n, size in enumerate(chapters)]
    writer = RecordingWriter(words=writer_words)
    texts = stage3._generate_texts(
        trips,
        writer,
        words_per_day=words_per_day,
        workers=1,
        progress=False,
        chapters=chapter_list,
    )
    return writer, texts, trips, chapter_list


def by_kind(writer: RecordingWriter, needle: str) -> list:
    return [call for call in writer.calls if needle in call["prompt"]]


# -- Tests -----------------------------------------------------------------


def test_chapter_length_thresholds() -> None:
    print("Kapitellänge folgt der Bildzahl")
    length = stage3._chapter_length
    check(length(make_chapter(1, 1)) == "einen bis zwei Sätze", "1 Foto verlangt 1–2 Sätze")
    check(length(make_chapter(1, 3)) == "zwei bis drei Sätze", "3 Fotos verlangen 2–3 Sätze")
    check(length(make_chapter(1, 8)) == "vier bis sechs Sätze", "8 Fotos verlangen 4–6 Sätze")
    check("120 Wörtern" in length(make_chapter(1, 20)), "20 Fotos verlangen einen Absatz")
    check("220 Wörtern" in length(make_chapter(1, 21)), "über 20 Fotos verlangen zwei Absätze")
    check("350 Wörtern" in length(make_chapter(1, 60)), "60 Fotos verlangen drei Absätze")
    check("500 Wörtern" in length(make_chapter(1, 120)), "über 80 Fotos verlangen vier Absätze")

    # Der eigentliche Zweck der Staffelung: die Vorgabe darf mit wachsender Bildzahl nie
    # kürzer werden, sonst müsste das Modell bei vielen Fotos Allgemeinplätze schreiben
    # und bei einem einzigen Foto etwas erfinden.
    ranks = {
        "einen bis zwei Sätze": 0,
        "zwei bis drei Sätze": 1,
        "vier bis sechs Sätze": 2,
        "einen Absatz von etwa 120 Wörtern": 3,
        "zwei Absätze von zusammen etwa 220 Wörtern": 4,
        "drei Absätze von zusammen etwa 350 Wörtern": 5,
        "vier Absätze von zusammen etwa 500 Wörtern": 6,
    }
    # Bis 380 Fotos je Kapitel: ein Kapitel darf so groß werden wie ein Reisetag, seit
    # die Zwangsteilung entfernt ist.
    sizes = [1, 2, 3, 4, 8, 9, 20, 21, 40, 41, 80, 81, 200]
    got = [ranks[length(make_chapter(1, n))] for n in sizes]
    check(got == sorted(got), f"Vorgabe wächst monoton mit der Bildzahl ({got})")


def test_words_per_day_reaches_the_prompt() -> None:
    print("--words-per-day steht im Prompt")
    for words in (60, 180, 400):
        writer, _texts, _trips, _ = jobs_for(days=2, words_per_day=words)
        day_calls = by_kind(writer, "Erzähle diesen Tag")
        check(len(day_calls) == 2, f"je Tag ein Request ({words} Wörter): {len(day_calls)}")
        check(
            all(f"etwa {words} Wörter" in call["prompt"] for call in day_calls),
            f"Tagesprompt nennt {words} Wörter",
        )


def test_one_request_per_unit() -> None:
    print("Ein Request je Einheit")
    writer, texts, trips, chapters = jobs_for(days=3, chapters=(2, 25))
    check(len(trips) == 1, "drei aufeinanderfolgende Tage sind eine Reise")
    check(len(writer.calls) == 1 + 3 + 2, f"1 Reise + 3 Tage + 2 Kapitel = 6 Requests ({len(writer.calls)})")
    keys = {key for key in texts if not key.startswith("__")}
    check(len(keys) == 6, f"jede Einheit genau einmal im Ergebnis ({len(keys)})")
    prompts = [call["prompt"] for call in writer.calls]
    check(len(set(prompts)) == len(prompts), "kein Prompt wird doppelt gestellt")


def test_chapter_prompt_carries_its_length() -> None:
    print("Kapitelprompt trägt die eigene Längenvorgabe")
    writer, _texts, _trips, chapters = jobs_for(days=0, chapters=(1, 25))
    chapter_calls = by_kind(writer, "kein Aufnahmedatum bekannt")
    check(len(chapter_calls) == 2, f"zwei Kapitelrequests ({len(chapter_calls)})")
    small, large = chapter_calls[0]["prompt"], chapter_calls[1]["prompt"]
    check("einen bis zwei Sätze" in small, "Kapitel mit 1 Foto verlangt 1–2 Sätze")
    check("220 Wörtern" in large, "Kapitel mit 25 Fotos verlangt zwei Absätze")


def test_token_budget_covers_the_request() -> None:
    print("Token-Budget deckt die verlangte Wortzahl")
    # Deutsche Wörter kosten bei den hier benutzten Modellen grob 2 Tokens; mit
    # Sicherheitsfaktor 3 bleibt Luft für Zeichensetzung und Absätze. Reißt diese
    # Schranke, schneidet der Server die Antwort mitten im Satz ab.
    tokens_per_word = 3
    for words in (60, 180, 400):
        writer, _texts, _trips, _ = jobs_for(days=1, words_per_day=words)
        day_call = by_kind(writer, "Erzähle diesen Tag")[0]
        check(
            day_call["max_tokens"] >= words * tokens_per_word,
            f"{words} Wörter passen in {day_call['max_tokens']} Tokens",
        )

    # Größtes Kapitel: 500 Wörter verlangt — das Budget muss auch das tragen.
    writer, _texts, _trips, _ = jobs_for(days=1, chapters=(120,))
    chapter_call = by_kind(writer, "kein Aufnahmedatum bekannt")[0]
    check(
        chapter_call["max_tokens"] >= 500 * tokens_per_word,
        f"500 Kapitelwörter passen in {chapter_call['max_tokens']} Tokens",
    )
    trip_call = by_kind(writer, "kurze Einleitung")[0]
    check(trip_call["max_tokens"] >= 600, f"Reiseeinleitung hat Budget ({trip_call['max_tokens']})")


def test_generated_length_survives_cleaning() -> None:
    print("Nachbearbeitung kürzt den Text nicht")
    long_text = " ".join(f"wort{i}" for i in range(180))
    check(
        len(stage3.clean_generated_text(long_text).split()) == 180,
        "sauberer Text behält alle 180 Wörter",
    )
    with_heading = "# Tag 1\nTagebucheintrag:\n" + long_text
    cleaned = stage3.clean_generated_text(with_heading)
    check(len(cleaned.split()) == 180, f"Überschrift und Meta-Zeile fallen weg ({len(cleaned.split())})")
    check(not cleaned.startswith("#"), "keine Markdown-Überschrift mehr im Text")


def test_length_reaches_the_markdown() -> None:
    print("Modelltext landet ungekürzt im Tagebuch")
    writer, texts, trips, chapters = jobs_for(days=2, chapters=(4,), writer_words=140)
    selection = {"events": [], "generated_at": "2023-07-01T12:00:00"}
    markdown = stage3.render_markdown(
        selection, trips, texts=texts, title="Test", chapters=chapters
    )
    for key, text in texts.items():
        if key.startswith("__"):
            continue
        check(text in markdown, f"Text für {key} steht vollständig im Markdown")
    # Ohne Modelltext greift der Offline-Renderer — die Länge kommt dann aus den Daten,
    # nicht aus einer Vorgabe.
    fallback = stage3.render_markdown(selection, trips, texts={}, title="Test", chapters=chapters)
    check(len(fallback) > 0, "auch ohne Modelltexte entsteht ein Dokument")
    check(len(markdown) > len(fallback), "mit Modelltexten ist das Dokument länger")


def main() -> int:
    test_chapter_length_thresholds()
    test_words_per_day_reaches_the_prompt()
    test_one_request_per_unit()
    test_chapter_prompt_carries_its_length()
    test_token_budget_covers_the_request()
    test_generated_length_survives_cleaning()
    test_length_reaches_the_markdown()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} Test(s) fehlgeschlagen:")
        for failure in FAILURES:
            print(f"  - {failure}")
        return 1
    print("Alle Tests bestanden.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
