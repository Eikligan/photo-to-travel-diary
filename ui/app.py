#!/usr/bin/env python3
"""Streamlit-Oberfläche: eine Seite, von oben nach unten.

    streamlit run ui/app.py

Die Reihenfolge auf der Seite ist die Reihenfolge der Entscheidungen: Bilder wählen,
Personen anlernen (oder nicht), Einstellungen, Schreibstil, starten. Darunter erscheint
der Fortschritt und danach das Tagebuch.

Bewusst **kein** Mehr-Projekt-Betrieb und keine Navigation: es gibt genau eine Sammlung
je Sitzung, und die verschwindet mit ihr (siehe ``ui.session``). Angelernte Personen und
die Stilprobe liegen ausschließlich im Arbeitsspeicher (``pipeline.faces.People`` bzw.
``st.session_state``) — es gibt keine Datenbank und keinen Pfad, auf dem biometrische
Daten geschrieben würden.

Die Oberfläche enthält **keine** Verarbeitungslogik: jeder Knopf ruft dieselbe Funktion
auf wie die CLI. Damit bleibt die Pipeline unabhängig testbar und die Messwerte der
Arbeit gelten für beide Wege.

Das Anlernen von Personen ist der einzige Schritt, der ohne Oberfläche nicht geht —
Bildauswahl und Sichtprüfung sind im Terminal nicht zumutbar. Das ist der Grund, warum
es die Oberfläche überhaupt gibt.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from typing import Dict, List, Optional

# ``streamlit run`` legt das Skriptverzeichnis auf sys.path, nicht die Repo-Wurzel.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st

from pipeline import faces as facemod
from pipeline.geolocate import GeoSettings, geoclip_available
from pipeline.landmarks import LandmarkSettings
from pipeline.stage1 import DEDUP_STRATEGIES, iter_images
from pipeline.stage2 import UNDATED_CONFIRM_THRESHOLD, undated_warning
from pipeline.style import RECOMMENDED_STYLE_WORDS, describe_sample, is_usable
from pipeline.timestamps import sample_coverage, time_is_reliable
from ui import session
from ui.runner import STEP_LABELS, PipelineJob, RunConfig, planned_steps

st.set_page_config(page_title="Bildkollektion → Reisetagebuch", page_icon="📷")


# -- Zustand ---------------------------------------------------------------


def people() -> facemod.People:
    """Die angelernten Personen dieser Sitzung — ausschließlich im Arbeitsspeicher.

    Biometrische Daten (Art. 9 DSGVO) werden nie geschrieben: sie leben in diesem
    Objekt, das in ``st.session_state`` liegt und mit dem Browser-Tab verschwindet.
    Anlegen, Aufbewahren und Wiedererkennen stehen gemeinsam in ``pipeline.faces``.
    """
    cached = st.session_state.get("_people")
    if cached is None:
        cached = facemod.People()
        st.session_state["_people"] = cached
    return cached


def job() -> Optional[PipelineJob]:
    return st.session_state.get("job")


def workdir() -> str:
    return session.path("out")


def upload_dir() -> str:
    return session.path("uploads")


# -- 1. Bilder -------------------------------------------------------------


def section_images() -> tuple[str, int]:
    """Quelle wählen: hochladen oder auf einen vorhandenen Ordner zeigen."""
    st.subheader("1 · Bilder")
    target = upload_dir()
    os.makedirs(target, exist_ok=True)

    uploaded = st.file_uploader(
        "Fotos hochladen",
        type=["jpg", "jpeg", "png", "bmp", "tiff", "webp"],
        accept_multiple_files=True,
    )
    if uploaded and st.button(f"{len(uploaded)} Datei(en) übernehmen"):
        for item in uploaded:
            with open(os.path.join(target, item.name), "wb") as handle:
                handle.write(item.getbuffer())
        st.rerun()

    folder = st.text_input(
        "…oder Pfad zu einem Bildordner",
        st.session_state.get("folder", ""),
        placeholder="/pfad/zu/fotos",
    )
    st.session_state["folder"] = folder
    if folder and not os.path.isdir(folder):
        st.error("Ordner existiert nicht.")

    source = folder if folder and os.path.isdir(folder) else target
    count = len(iter_images(source)) if os.path.isdir(source) else 0
    if count:
        st.success(f"{count} Bilder aus `{source}`")
    else:
        st.info("Noch keine Bilder.")
    return source, count


# -- 2. Personen -----------------------------------------------------------


def section_people() -> bool:
    """Gesichtserkennung an/aus und, wenn an, das Anlernen direkt daneben."""
    st.subheader("2 · Personen (Empfohlen)")

    if not facemod.FaceEncoder.available():
        st.caption(
            "Kein Backend installiert — Gesichtserkennung nicht verfügbar. "
            "`uv pip install insightface onnxruntime`"
        )
        return False

    use_faces = st.checkbox(
        "Personen im Tagebuch benennen",
        value=False,
        help="Erkannte Personen werden in den Bildbeschreibungen namentlich genannt.",
    )
    if not use_faces:
        return False

    st.caption(
        "Empfohlen ist es eine Person als \"Ich\" anzulegen, damit das Modell die eigene Perspektive kennt.       \n"
        "Gesichtsdaten sind **biometrische Daten** (Art. 9 DSGVO). Alles läuft lokal, "
        "gespeichert wird nur ein Zahlenvektor je Person — nicht das Referenzbild —, "
        "und mit dem Schließen der Sitzung ist es weg. Lege nur Personen an, deren "
        "Einverständnis du hast."
    )

    with st.form("neue-person", clear_on_submit=True):
        name = st.text_input("Name", placeholder="z. B. Oma")
        references = st.file_uploader(
            "Referenzbilder (1–5 Fotos, Person gut sichtbar)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        if st.form_submit_button("Anlegen und anlernen"):
            if not name.strip():
                st.error("Bitte einen Namen angeben.")
            elif not references:
                st.error("Bitte mindestens ein Referenzbild hochladen.")
            else:
                learn_person(name.strip(), references)

    known = people().all()
    if not known:
        st.warning("Noch keine Person angelegt — die Erkennung bleibt ohne Wirkung.")
        return use_faces

    for person in known:
        row, action = st.columns([5, 1])
        row.write(f"**{person.name}** · {person.reference_count} Referenz(en)")
        if action.button("Löschen", key=f"del-{person.id}"):
            people().delete(person.id)
            st.rerun()
    if st.button("Alle biometrischen Daten löschen"):
        removed = people().purge()
        st.success(f"{removed} Embeddings gelöscht.")
        st.rerun()
    return use_faces


def learn_person(name: str, references: List[object]) -> None:
    """Referenzbilder einlesen, Embeddings berechnen, Bilddaten wieder verwerfen."""
    import tempfile

    encoder = facemod.FaceEncoder()
    person_id = people().add(name)
    learned, skipped = 0, []

    with tempfile.TemporaryDirectory(prefix="referenz-") as scratch:
        for item in references:
            path = os.path.join(scratch, item.name)  # type: ignore[attr-defined]
            with open(path, "wb") as handle:
                handle.write(item.getbuffer())  # type: ignore[attr-defined]
            with st.spinner(f"Analysiere {item.name} …"):  # type: ignore[attr-defined]
                embedding = encoder.encode_reference(path)
            if embedding is None:
                skipped.append(item.name)  # type: ignore[attr-defined]
                continue
            people().add_embedding(person_id, embedding)
            learned += 1

    if skipped:
        st.warning("Kein Gesicht gefunden in: " + ", ".join(skipped))
    if learned:
        st.success(f"„{name}“ angelegt — {learned} Referenz(en) angelernt.")
        st.rerun()


# -- 3. Einstellungen ------------------------------------------------------


def section_settings() -> Dict[str, object]:
    """Das Nötige sichtbar, der Rest eingeklappt. Defaults wie auf der Kommandozeile."""
    st.subheader("3 · Einstellungen")

    backend = st.radio(
        "Texte schreiben",
        ["offline", "local"],
        format_func={
            "offline": "Ohne Sprachmodell (Vorlagen, schnell)",
            "local": "Lokales Modell über Ollama",
        }.get,
        horizontal=True,
    )
    title = st.text_input("Titel des Tagebuchs", "Reisetagebuch")

    with st.expander("Mehr einstellen"):
        left, right = st.columns(2)
        with left:
            per_event = st.slider("Bilder je Etappe", 1, 10, 6)
            ratio = st.slider("Anteil je Seite", 0.05, 0.50, step=0.05, value=0.25)
            words = st.slider("Wörter je Tag", 60, 400, 180, step=20)
            device = st.selectbox("CLIP-Gerät", ["auto", "cpu", "cuda"])
        with right:
            strategy = st.selectbox("Duplikatsuche", list(DEDUP_STRATEGIES))
            max_total = st.number_input(
                "Höchstzahl ausgewählter Bilder (0 = automatisch)", 0, 5000, 0, step=10
            )

    landmarks, geo = section_landmarks()

    return {
        "backend": backend,
        "title": title,
        "per_event": per_event,
        "ratio": ratio,
        "dedup_strategy": strategy,
        "words_per_day": words,
        "max_total": int(max_total) or None,
        "device": device,
        "landmarks": landmarks,
        "geo": geo,
    }


def section_landmarks() -> tuple[Optional[LandmarkSettings], Optional[GeoSettings]]:
    """Wahrzeichen: automatisch, selbst eingetippt oder gar nicht — wie auf der CLI."""
    ready = geoclip_available()
    modes = ["aus", "selbst angeben"]
    if ready:
        modes.insert(1, "automatisch bestimmen")

    with st.expander("Wahrzeichen benennen"):
        if not ready:
            st.caption("„Automatisch“ braucht `geoclip` und `datasets`.")
        mode = st.radio("Kandidaten", modes, horizontal=True, label_visibility="collapsed")
        if mode == "automatisch bestimmen":
            st.caption(
                "Der Ort wird aus den Bildern geschätzt und die Wahrzeichen im Umkreis "
                "nachgeschlagen. Zeigt die Sammlung mehrere Regionen, bleibt sie unbenannt."
            )
            radius = st.slider("Umkreis (km)", 5, 100, 30, step=5)
            return None, GeoSettings(mode="auto", radius_km=float(radius))
        if mode == "selbst angeben":
            text = st.text_area(
                "Ein Wahrzeichen je Zeile",
                placeholder="Brandenburger Tor\nFernsehturm Berlin",
                height=110,
            )
            names = [line.strip() for line in text.splitlines() if line.strip()]
            return LandmarkSettings(names=names), None
    return None, None


# -- 4. Schreibstil --------------------------------------------------------


def section_style() -> str:
    """Die Stilprobe steht direkt auf der Seite statt in einem eigenen Bereich."""
    st.subheader("4 · Schreibstil")
    low, high = RECOMMENDED_STYLE_WORDS
    sample = st.text_area(
        "Textprobe (optional)",
        value=st.session_state.get("style_sample", ""),
        height=160,
        placeholder=(
            f"Ein eigener Text von {low}–{high} Wörtern. Das Modell übernimmt daraus "
            "Tonfall und Satzbau — keine Inhalte."
        ),
    )
    if sample.strip():
        st.caption(describe_sample(sample))
        if not is_usable(sample):
            st.warning("Zu kurz — die Probe wird beim Lauf ignoriert.")
    return sample


# -- 5. Starten ------------------------------------------------------------


def section_start(source: str, count: int, options: Dict[str, object],
                  style: str, use_faces: bool) -> None:
    st.subheader("5 · Starten")

    # Vor dem Start prüfen, ob die Sammlung überhaupt eine Zeitachse trägt. Die
    # Stichprobe kostet Bruchteile einer Sekunde. Im Browser gibt es kein Terminal, die
    # Rückfrage der CLI (``--yes``) wird deshalb hier zur Checkbox.
    acknowledged = True
    if count:
        key = ("coverage", source, count)
        if st.session_state.get("_coverage_key") != key:
            st.session_state["_coverage_key"] = key
            st.session_state["_coverage"] = sample_coverage(sorted(iter_images(source)))
        coverage = st.session_state.get("_coverage")
        if coverage is not None and not time_is_reliable(coverage, min_ratio=0.5):
            st.warning(undated_warning(count).replace("[warnung] ", ""))
            if count >= UNDATED_CONFIRM_THRESHOLD:
                acknowledged = st.checkbox(
                    "Verstanden — Kapitel nach Bildinhalt erzeugen", key="ack_undated"
                )

    running = job() is not None and job().running  # type: ignore[union-attr]
    if st.button(
        "Tagebuch erzeugen",
        type="primary",
        disabled=running or not acknowledged or count == 0,
    ):
        st.session_state["style_sample"] = style
        config = RunConfig(input_dir=source, workdir=workdir(), **options)  # type: ignore[arg-type]
        config.style_sample = style
        config.faces = facemod.settings_from_people(
            people(), enabled=use_faces
        )
        new_job = PipelineJob(config)
        st.session_state["job"] = new_job
        new_job.start()
        st.rerun()

    render_progress()


def render_progress() -> None:
    """Fortschritt eines laufenden Jobs — pollt ``ProgressState`` bis zum Ende."""
    current = job()
    if current is None:
        return

    steps = planned_steps(current.config)
    placeholders = {step: st.empty() for step in steps}
    log_box = st.empty()

    while True:
        snapshot, messages, active = current.state.snapshot()
        for step in steps:
            completed, total = snapshot.get(step, (0, 0))
            label = STEP_LABELS.get(step, step)
            with placeholders[step]:
                if total:
                    st.progress(min(1.0, completed / total), text=f"{label}: {completed}/{total}")
                elif step == active:
                    st.progress(0.0, text=f"{label}: läuft …")
                else:
                    st.progress(0.0, text=f"{label}: wartet")
        if messages:
            log_box.code("\n".join(messages[-8:]), language=None)
        if not current.running:
            break
        time.sleep(0.4)

    if current.state.error:
        st.error(f"Der Lauf ist fehlgeschlagen: {current.state.error}")
        if current.state.messages:
            with st.expander("Details"):
                st.code(current.state.messages[-1])
        return

    result = current.result
    if result is None:
        return
    st.success(f"Fertig in {result.seconds:.1f} s.")
    if result.stage1:
        st.caption(
            f"Stage 1: {result.stage1['kept']} von {result.stage1['total']} Bildern behalten · "
            f"Zeitsignal {result.stage1['coverage']['by_source']}"
        )
    if result.selection:
        st.caption(
            f"Stage 2: {result.selection['selected_count']} Bilder in "
            f"{result.selection['event_count']} Etappen · "
            f"{result.selection.get('undated_event_count', 0)} davon ohne Datum"
        )


# -- 6. Ergebnis -----------------------------------------------------------


def section_result() -> None:
    path = os.path.join(workdir(), "diary.md")
    if not os.path.exists(path):
        return

    st.divider()
    st.subheader("Tagebuch")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()

    left, right = st.columns(2)
    left.download_button("diary.md", text, "diary.md", "text/markdown")
    html_path = os.path.join(workdir(), "diary.html")
    if os.path.exists(html_path):
        with open(html_path, encoding="utf-8") as handle:
            right.download_button("diary.html", handle.read(), "diary.html", "text/html")
        st.caption(
            "Die diary.html enthält die Bilder — sie ist vollständig und funktioniert "
            "überall. Für ein PDF im Browser öffnen und über „Drucken“ als PDF sichern."
        )
    render_diary_markdown(text, workdir())


def render_diary_markdown(text: str, base_dir: str, columns: int = 4) -> None:
    """Markdown anzeigen und die relativen Bildpfade selbst auflösen.

    ``st.markdown`` löst relative Pfade gegen die Server-URL auf und bekommt von
    Streamlit HTTP 200 mit HTML statt eines 404 — die Bilder blieben deshalb unsichtbar,
    ohne dass ein Fehler zu sehen war. Deswegen werden die ``![…](…)``-Zeilen hier
    herausgezogen und über ``st.image`` mit absolutem Pfad gezeigt.
    """
    pattern = re.compile(r"^!\[[^\]]*\]\(([^)]+)\)\s*$")
    buffer: List[str] = []
    images: List[str] = []

    def flush_text() -> None:
        if buffer:
            st.markdown("\n".join(buffer))
            buffer.clear()

    def flush_images() -> None:
        if not images:
            return
        for start in range(0, len(images), columns):
            row = images[start : start + columns]
            for column, path in zip(st.columns(columns), row):
                column.image(path, width="stretch")
        images.clear()

    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            candidate = os.path.normpath(os.path.join(base_dir, match.group(1)))
            if os.path.exists(candidate):
                flush_text()
                images.append(candidate)
            continue
        flush_images()
        buffer.append(line)
    flush_text()
    flush_images()


# -- Einstiegspunkt --------------------------------------------------------


def main() -> None:
    st.title("📷 Bildkollektion → Reisetagebuch")
    st.caption(
        "Alles läuft lokal. Bilder, Personen und Stilprobe liegen in einem "
        f"Sitzungsverzeichnis und werden beim Beenden gelöscht — {session.describe()}"
    )

    source, count = section_images()
    st.divider()
    use_faces = section_people()
    st.divider()
    options = section_settings()
    st.divider()
    style = section_style()
    st.divider()
    section_start(source, count, options, style, use_faces)
    section_result()


main()
