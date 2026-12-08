from __future__ import annotations

import re

# Unterhalb dieser Länge trägt eine Probe kaum Stilsignal, oberhalb frisst sie nur
# Kontext (und die charakteristischen Merkmale wiederholen sich ohnehin).
MIN_STYLE_WORDS = 40
RECOMMENDED_STYLE_WORDS = (150, 500)
MAX_STYLE_CHARS = 6000


def word_count(sample: str) -> int:
    return len(re.findall(r"\S+", sample or ""))


def normalise_sample(sample: str) -> str:
    """Whitespace glätten und auf ``MAX_STYLE_CHARS`` kürzen (an einer Satzgrenze)."""
    text = re.sub(r"[ \t]+", " ", (sample or "").strip())
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) <= MAX_STYLE_CHARS:
        return text
    return text[:MAX_STYLE_CHARS]


def describe_sample(sample: str) -> str:
    """Kurze Rückmeldung für die Oberfläche, ob die Probe brauchbar lang ist."""
    words = word_count(sample)
    low, high = RECOMMENDED_STYLE_WORDS
    if words == 0:
        return "Keine Stilprobe hinterlegt."
    if words < MIN_STYLE_WORDS:
        return f"{words} Wörter — zu kurz für ein verlässliches Stilsignal (mind. {MIN_STYLE_WORDS})."
    if words < low:
        return f"{words} Wörter — nutzbar, {low}–{high} Wörter wären deutlicher."
    if words > high:
        return f"{words} Wörter — mehr als nötig, die ersten {high} tragen das Meiste."
    return f"{words} Wörter — gute Länge."


def is_usable(sample: str) -> bool:
    return word_count(sample) >= MIN_STYLE_WORDS


def style_instruction(sample: str, scope: str = "narrative") -> str:
    """Zusatz für den System-Prompt. Leerer String, wenn keine brauchbare Probe vorliegt.

    ``scope="caption"`` hält den Einfluss klein (siehe Modul-Docstring), ``scope=
    "narrative"`` lässt den Stil voll wirken.
    """
    text = normalise_sample(sample)
    if not is_usable(text):
        return ""

    if scope == "caption":
        rule = (
            "Übernimm daraus nur Tonfall und Satzbau. Länge, Sachlichkeit und der "
            "Verzicht auf Spekulation bleiben unverändert."
        )
    else:
        rule = (
            "Schreibe im Tonfall, Rhythmus und Satzbau dieser Probe. Alle inhaltlichen "
            "Regeln oben gelten unverändert weiter."
        )

    return (
        "\n\nSTILVORGABE\n"
        "Die folgende Textprobe ist ein reines *Stilmuster*. Übernimm keine Inhalte, "
        "Namen, Orte oder Ereignisse daraus — sie gehören nicht zu dieser Fotosammlung.\n\n"
        "--- Beginn der Stilprobe ---\n"
        f"{text}\n"
        "--- Ende der Stilprobe ---"
        f"\n\n{rule}"
    )
