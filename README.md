# Bildkollektion → Reisetagebuch

Praktischer Teil der Bachelorarbeit „Konzeption und Implementierung einer Pipeline zur
automatisierten Analyse und narrativen Aufbereitung von Bildkollektionen“.

Aus einem Ordner mit tausenden Urlaubsfotos wird ein lesbares Reisetagebuch. Der Trick
ist die Reihenfolge: klassische, billige Bildverarbeitung reduziert die Sammlung, bevor
ein Modell überhaupt ein Bild sieht.

**Läuft vollständig lokal.** Captions und Fließtext kommen von einem Modell auf der
eigenen GPU (Ollama/ROCm, getestet auf einer Radeon RX 7900 XTX). Keine Cloud, keine
API-Keys, keine Bilder, die das Gerät verlassen.

```
Fotos ──▶ Stage 1 ──▶ Stage 2 ──▶ Stage 3 ──▶ diary.md / diary.html
          Filter &     Events,      Reise → Tag → Etappe,
          Dedup        Auswahl,     Fließtext
          (OpenCV)     Captions     (lokales LLM)
                       (CLIP + lokales VLM)
```

Beispiel-Lauf über 1622 Fotos (Stage 1 + CLIP auf der CPU, Modelle auf einer
RX 7900 XTX):

| Stufe | Ergebnis | Dauer |
|-------|----------|-------|
| Stage 1 | 1622 → 508 Bilder | 33 s |
| Stage 2: Auswahl | 508 → 212 Bilder in 195 Etappen / 50 Tagen | 26 s |
| Stage 2: Captions (`qwen2.5vl:7b`) | 212 Bildbeschreibungen | 5 min 14 s |
| Stage 3 (`qwen3:14b`) | 50 Tage in 9 Reisen, Markdown + HTML | 3 min 40 s |

Ohne LLM (`--backend offline`) ist dieselbe Kette in gut einer Minute fertig, dann allerdings
mit Template-Texten statt Fließtext.

## Installation

Python-Seite:

```bash
uv venv
VIRTUAL_ENV=.venv uv pip install opencv-python pillow imagehash tqdm numpy   # Stage 1
VIRTUAL_ENV=.venv uv pip install torch torchvision openai-clip              # Stage 2 (CLIP)
VIRTUAL_ENV=.venv uv pip install streamlit                                  # Oberfläche
VIRTUAL_ENV=.venv uv pip install insightface onnxruntime                    # Gesichtserkennung
```

Die letzten beiden Zeilen sind optional. Die Stilprobe braucht kein zusätzliches Paket,
sie lebt im Arbeitsspeicher und wird nirgends abgelegt.

Lokales Modell (Ollama, ohne root, mit ROCm-Runtime für AMD-GPUs):

```bash
V=v0.32.5
mkdir -p ~/.local/ollama-dl && cd ~/.local/ollama-dl
curl -fLO https://github.com/ollama/ollama/releases/download/$V/ollama-linux-amd64.tar.zst
curl -fLO https://github.com/ollama/ollama/releases/download/$V/ollama-linux-amd64-rocm.tar.zst
tar --zstd -xf ollama-linux-amd64.tar.zst      -C ~/.local
tar --zstd -xf ollama-linux-amd64-rocm.tar.zst -C ~/.local

~/.local/bin/ollama serve &
~/.local/bin/ollama pull qwen3.5:9b   # Captions  (~6 GB)
~/.local/bin/ollama pull qwen3.5:27b      # Fließtext (~17 GB)
```

Beim Start meldet der Server die Karte, z.B.
`library=ROCm compute=gfx1100 name="AMD Radeon RX 7900 XTX" total="24.0 GiB"`.

## Benutzung

### Oberfläche

```bash
streamlit run ui/app.py
```

**Eine Seite, von oben nach unten.** Die Reihenfolge auf der Seite ist die Reihenfolge
der Entscheidungen:

| Schritt | Inhalt |
|---------|--------|
| **1 · Bilder** | Multi-Upload oder Pfad zu einem vorhandenen Ordner |
| **2 · Personen** | An/aus. Wenn an, Person anlegen und Referenzbilder anlernen |
| **3 · Einstellungen** | Textmodell und Titel sichtbar, alles Weitere eingeklappt |
| **4 · Schreibstil** | Textprobe, in deren Ton geschrieben wird |
| **5 · Starten** | Warnung bei fehlenden Aufnahmezeiten, dann Fortschritt je Stufe |
| **Tagebuch** | erscheint darunter, sobald der Lauf durch ist, mit Download |

Es gibt bewusst **keine Projektverwaltung**: eine Sammlung je Sitzung, und die
verschwindet mit ihr. Mehrere Sammlungen nebeneinander führt die CLI über `--workdir`.

Angelernte Personen und die Stilprobe werden **nirgends gespeichert**. Sie liegen im
Arbeitsspeicher und sind mit dem Schließen des Tabs weg.

Die Oberfläche ruft dieselben Funktionen auf wie die CLI und enthält selbst keine
Verarbeitungslogik.

### Kommandozeile

Alles auf einmal:

```bash
python run_pipeline.py --input Data --workdir out                    # lokales Modell (Default)
python run_pipeline.py --input Data --workdir out --backend offline  # ganz ohne LLM
python run_pipeline.py --input Data --workdir out --style-file mein_stil.txt
```

Oder Stufe für Stufe:

```bash
python stage1_filter.py --input Data --output out/filtered_stage1 --report out/stage1_report.csv
python stage2_select.py --input out/filtered_stage1 --output out/selected_stage2 \
    --json out/stage2_selection.json --stage1-report out/stage1_report.csv
python stage3_narrative.py --selection out/stage2_selection.json \
    --output out/diary.md --html out/diary.html --image-dir out/selected_stage2
```

Jedes Skript erklärt seine Optionen mit `--help`.

## Sammlungen ohne verlässliche Zeitstempel

> **Empfohlen ist eine Sammlung mit EXIF-Aufnahmezeiten.** Ohne sie kann die Pipeline
> das Tagebuch nicht nach Tagen gliedern. Die Kapitel entstehen dann aus Bildinhalt und
> Teilungsreihenfolge und sind eine *Vermutung*: ein Kapitel kann Bilder mehrerer Tage
> zusammenfassen oder einen Tag zerlegen. Gemessen an einer Sammlung mit bekannten Tagen
> (`real_data_exif`, 3 Tage) trifft die Zuordnung mit Precision 0,98 bei Recall 0,97,
> aber nur, solange die Dateien grob in der Reihenfolge vorliegen, in der die Bilder
> entstanden sind. Bei gemischter oder alphabetisch umbenannter Reihenfolge fällt die
> Precision auf 0,62.
>
> Die Pipeline weist beim Start darauf hin. Ab 200 Bildern ohne Aufnahmezeit fragt sie
> am Terminal nach, bevor sie weitermacht (`--yes` überspringt die Rückfrage, die
> Warnung bleibt). Die Oberfläche verlangt stattdessen ein Häkchen.

Der häufigste Fall in echten Sammlungen: Bilder aus Messengern haben **kein EXIF** mehr,
das Dateiänderungsdatum ist das Downloaddatum, und `IMG-20240817-WA0031.jpg` trägt den
Tag des Empfangs und nicht den der Aufnahme. Die Pipeline behandelt das ausdrücklich:

- Die Aufnahmezeit wird über eine Fallback-Kette bestimmt (EXIF → Dateinamensmuster →
  keins) und **mit ihrer Herkunft** weitergereicht. Die Datei-`mtime` ist bewusst kein
  Glied dieser Kette: bei geteilten Bildern ist sie die Schreibzeit des Downloads.
- Entscheidend ist die Trennung von **Aufnahme- und Empfangsdatum**. Ein Kamera-Name
  (`PXL_20240817_143512.jpg`) datiert das Auslösen, ein Messenger-Name
  (`IMG-20240817-WA0031.jpg`) den Download. Nur Aufnahmezeiten begründen die
  Chronologie. Ein Empfangsdatum wird als obere Schranke geführt („aufgenommen
  spätestens am …“) und stellt das Bild ansonsten zu den undatierten.
- Zusätzlich wird die Zeitachse als Ganzes geprüft: Zeitpunkte in der Zukunft sind
  unmöglich, und hunderte Bilder auf derselben Sekunde sind defekte Metadaten, keine
  Aufnahmezeit. Beides wird verworfen statt geglaubt.
- Die Duplikatsuche partitioniert nur dann über Zeitfenster, wenn die Zeitstempel das
  hergeben, sonst vergleicht sie vollständig (`--dedup-strategy auto`).
- Bilder ohne Zeitsignal werden nicht in eine erfundene Chronologie gezwungen, sondern
  über ihre CLIP-Embeddings inhaltlich gruppiert und, wenn möglich, einer datierten
  Etappe zugeordnet. Solche Zeiten sind als *geschätzt* markiert.
- Hat die Sammlung **gar keine** Aufnahmezeit, übernehmen **Kapitel** die Gliederungs­rolle
  des Tages: eine gröbere Clusterung der Etappen (`--chapter-distance`), sortiert nach der
  Reihenfolge, in der die Bilder geteilt wurden. Kapitel sind inhaltliche, keine zeitlichen
  Einheiten, und das Tagebuch sagt das ausdrücklich dazu.
- Das erzeugte Tagebuch schreibt oben hin, wie belastbar seine Zeitachse ist, und stellt
  Bilder ohne Datum in einen eigenen Abschnitt „Ohne Datum“.

```bash
python stage1_filter.py --input Fotos --dedup-strategy auto   # entscheidet selbst
```

Empfangsdaten aus Messenger-Dateinamen (`IMG-20240817-WA0031.jpg`) werden dabei immer
zu „ohne Datum“ herabgestuft. Sie bleiben als obere Schranke erhalten („aufgenommen
spätestens am …“), begründen aber keine Chronologie. Einen Schalter, der sie doch als
Aufnahmezeit gelten lässt, gibt es bewusst nicht. Sie tragen nur ein Datum und keine
Uhrzeit, sodass alle Bilder eines Tages auf denselben Zeitstempel fielen und der Tag zu
einer einzigen Etappe würde.

## Schreibstil und Personen

**Stilprobe:** 150 bis 500 Wörter eigener Text. Das Modell übernimmt daraus Tonfall und
Satzbau (nicht die Inhalte). Über die Oberfläche oder `--style-file`.

**Personen:** eigene Personen mit Referenzbildern anlernen. Erkannte Namen gehen in die
Bildbeschreibungen ein, und pro Person entsteht eine Galerie der gefundenen
Gesichtsausschnitte (`out/<projekt>/crops/<Person>/`).

> Gesichtsdaten sind biometrische Daten (Art. 9 DSGVO). Die Verarbeitung läuft
> vollständig lokal, gespeichert werden nur Embeddings (keine Referenzbilder), die
> Erkennung ist ohne angelegte Person aus, und Personen wie Embeddings lassen sich
> jederzeit löschen (`.projekt/` ist gitignored).

## Testdatensatz

Der Ausgangsdatensatz besteht aus unabhängigen Einzelszenen und hat keine Reisestruktur.
`tools/make_test_dataset.py` erzeugt daraus einen Datensatz mit mehreren Reisen, mehreren
Tagen je Reise und mehreren Etappen je Tag, indem ausschließlich die Metadaten
(Aufnahmezeit, GPS) neu geschrieben werden. Bilder mit gleichem Original-Datum bleiben
dabei zusammen, und kein Tag enthält zwei Fotos mit identischem Zeitstempel.

```bash
python tools/make_test_dataset.py --input Data --output Data_testset --seed 42
```

Erzeugt zusätzlich `manifest.csv` (Ground Truth: Quellbild, Reise, Tag, Etappe, Serie,
Zeit, GPS) für die spätere Evaluation.

## Tests

```bash
python tests/test_pipeline.py        # Stage 1 bis 3 ohne Modell
python tests/test_extensions.py      # Zeitsignale, Hash-Index, Clustering, Store, Stil, Gesichter
python tests/test_local_llm.py       # lokales Backend gegen Fake-HTTP-Server
```

Die Schwellwerte der Pipeline sind gemessen, nicht geraten. Beide Auswertungen lassen
sich gegen die Ground Truth des Testdatensatzes wiederholen:

```bash
python tools/eval_dedup.py   --data Data_testset   # pHash-Schwelle der Duplikatsuche
python tools/eval_cluster.py --data Data_testset   # Distanz des Szenen-Clusterings
```

## Aufbau

| Pfad | Inhalt |
|------|--------|
| `pipeline/` | Implementierung (`stage1` bis `stage3`, `exif`, `timestamps`, `hashindex`, `clipmodel`, `cluster`, `style`, `faces`, `progress`, `localllm`, `llmcommon`, `geolocate`, `landmarks`) |
| `ui/` | Streamlit-Oberfläche (`app.py`, `runner.py`) |
| `stage1_filter.py`, `stage2_select.py`, `stage3_narrative.py` | CLIs der einzelnen Stufen |
| `run_pipeline.py` | Orchestrierung Stage 1→2→3 |
| `tools/` | Generator für den Testdatensatz, Auswertungsskripte |
| `tests/` | Smoke-Tests (ohne pytest lauffähig) |
| `experiments/` | archivierter CLIP-Prototyp |

Einige Kommentare im Code verweisen auf `BEFUNDE.md`, das Messprotokoll der Arbeit. Es ist
nicht Teil dieses Repositorys, weil es Beschreibungen privater Fotos enthält. Die Ergebnisse
stehen in der Bachelorarbeit.
