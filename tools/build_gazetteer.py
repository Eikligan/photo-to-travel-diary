"""Gazetteer aus Wikidata bauen — einmalig, das Ergebnis wird eingecheckt.

Die Wahrzeichenerkennung in ``pipeline.landmarks`` braucht Kandidatennamen, und die
Pipeline kann sie nicht erraten: ohne GPS gibt es kein Ortssignal. Statt den Nutzer
tippen zu lassen, kommt die Kandidatenliste aus einem festen Verzeichnis, das dieses
Werkzeug baut. Zur Laufzeit ist das eine CSV-Datei — kein Netz, kein Dienst, nichts,
was ausfallen kann.

**Zwei Dateien.** ``cities.csv`` sind Orte ab 100 000 Einwohnern; sie sind die
Zwischenebene, auf der Stage 2 bestimmt, wo die Reise stattfand. ``landmarks.csv``
sind die Wahrzeichen, jedes einem dieser Orte zugeordnet. Erst beides zusammen erlaubt
grob-zu-fein: Region über die ganze Kollektion bestimmen, dann nur die Wahrzeichen
dieser Region als CLIP-Kandidaten anbieten. Eine Weltliste als Kandidatenmenge wäre
der falsche Weg — je mehr Kandidaten, desto kleiner die Margen (siehe
``pipeline.landmarks``).

Vier Dinge, die beim Bauen nicht offensichtlich waren und den Aufbau erklären:

**Klassen von Hand aufzuzählen funktioniert nicht.** Erster Versuch war eine Liste
konkreter Klassen — „Kathedrale“, „Burg“, „Turm“. Das Ergebnis hatte 13 000 Einträge und
enthielt weder Eiffelturm noch Brandenburger Tor noch Notre-Dame. Die Objekte tragen
nämlich sehr spezielle Klassen: der Eiffelturm ist „observation tower“ und „lattice
tower“, Notre-Dame „minor basilica“ und „Catholic cathedral“, das Brandenburger Tor
„city gate“ und „triumphal arch“, der Fernsehturm „television tower“. Von Hand ist das
nicht einzuholen.

**Also der Klassengraph — aber nach unten nur ohne Instanzen.** ``?item
wdt:P31/wdt:P279* ?wurzel`` bricht ab (HTTP 504), der Join aus Unterklassenbaum und
Instanzen ist zu groß. Der Baum *allein* ist billig: ``?c wdt:P279* wd:Q570116``
liefert 663 Klassen in 0,7 s. Deshalb zwei Schritte — erst die Klassen aufzählen
(seitenweise, weil große Bäume sonst die Antwortgröße sprengen), dann die Instanzen
dieser Klassen in Stapeln abfragen.

**Nach oben ist der Graph auch billig.** Bei den Orten wird das genutzt: Einwohnerzahl
ab 100 000 trifft nicht nur Städte, sondern auch Landkreise, Bistümer und Wahlkreise —
in einer Stichprobe waren nur 29 % echte Siedlungen. Statt eine Positivliste zu pflegen
(aussichtslos: „county of China“, „regency of Indonesia“, „upazila of Bangladesh“ …)
werden die vorkommenden Klassen eingesammelt und gefragt, welche davon ``wdt:P279*``
einer Siedlung sind. Bekannte Lücke: „county-level city“ hängt nur unter
„Verwaltungseinheit“, einige chinesische Städte fehlen dadurch. Die Verwaltungswurzel
mitzunehmen würde Bistümer und Wahlkreise zurückholen, das wäre der schlechtere Tausch.

**Zuordnung über die Einwohnerzahl, nicht über die Entfernung.** Der nächstgelegene Ort
ist der falsche: Berlins Wahrzeichen landeten so verstreut auf „Bezirk Mitte“,
„Prenzlauer Berg“ und „East Berlin“ — Stadtteile sind selbst Siedlungen ab 100 000
Einwohnern. Für die Kandidatenliste zählt der große, wiedererkennbare Name, deshalb
gewinnt unter allen Orten im Umkreis der einwohnerstärkste. Aufgelöste Entitäten
(``P576``, z. B. „East Berlin“) und Metropolregionen fallen vorher raus, sonst schlügen
sie die Stadt selbst.

Aufruf (dauert rund eine Stunde, hängt am Wikidata-Endpunkt):

    python tools/build_gazetteer.py --out gazetteer/
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, Iterable, List, Sequence, Set, Tuple

ENDPOINT = "https://query.wikidata.org/sparql"

#: Wikidata verlangt einen aussagekräftigen User-Agent; anonyme Anfragen werden
#: gedrosselt oder abgewiesen.
USER_AGENT = "bachelorarbeit-gazetteer/2.0 (Bachelorarbeit Bildpipeline)"

#: Ab wie vielen Wikipedia-Sprachversionen ein Wahrzeichen aufgenommen wird. Ein
#: Wahrzeichen ist, was viele Wikipedias beschreiben — grob, steht aber schon in
#: Wikidata. Die Spalte bleibt in der CSV, damit Stage 2 härter filtern kann, ohne
#: dass hier neu geladen werden muss.
MIN_SITELINKS = 12

#: Ab welcher Einwohnerzahl ein Ort als Region taugt.
MIN_POPULATION = 100_000

#: Wurzel der Siedlungshierarchie.
SETTLEMENT_ROOT = "Q486972"

#: Metropolregionen sind formal Siedlungen, würden aber als einwohnerstärkster Ort im
#: Umkreis die eigentliche Stadt verdrängen („Berlin metropolitan area“ statt Berlin).
METRO_ROOT = "Q1907114"

#: Wurzeln des Wahrzeichenbaums. Bewusst weit: lieber ein Bahnhof zu viel im
#: Verzeichnis als der Eiffelturm zu wenig. Die Sitelink-Schwelle hält die Menge klein.
LANDMARK_ROOTS: Tuple[Tuple[str, str], ...] = (
    ("Q811979", "architectural structure"),
    ("Q4989906", "monument"),
    ("Q570116", "tourist attraction"),
    ("Q271669", "landform"),
    ("Q33506", "museum"),
    ("Q22698", "park"),
    ("Q839954", "archaeological site"),
    ("Q2319498", "architectural landmark"),
)

#: Bis zu welcher Entfernung ein Wahrzeichen einem Ort zugeschlagen wird. Größer als
#: eine Stadtgrenze, weil Schloss Neuschwanstein, Machu Picchu oder der Grand Canyon
#: sonst in keinen Ort fielen und aus dem Verzeichnis verschwänden.
CITY_RADIUS_KM = 50.0

#: Wie viele QIDs pro ``VALUES``-Anfrage. An QIDs gebundene Anfragen sind schnell; die
#: Grenze ist die Antwortgröße, nicht die Rechenzeit.
VALUES_BATCH = 1000

#: Wie viele Klassen pro Instanzabfrage. Bei Abbruch halbiert ``_fetch_instances``.
CLASS_BATCH = 250

#: Seitengröße beim Aufzählen des Klassenbaums.
PAGE_SIZE = 5000


# --------------------------------------------------------------------------- SPARQL


def sparql(query: str, timeout: int = 180, retries: int = 4) -> List[Dict[str, dict]]:
    """Eine SPARQL-Anfrage per POST; gibt die Bindings zurück.

    Der öffentliche Endpunkt antwortet unzuverlässig — dieselbe Anfrage lief einmal in
    29 s durch und lieferte beim nächsten Versuch 502. Deshalb wird bei Transportfehlern
    mit wachsendem Abstand wiederholt. Eine abgeschnittene Antwort (JSONDecodeError)
    wird *nicht* wiederholt: sie bedeutet, dass das Ergebnis zu groß ist, und muss vom
    Aufrufer durch Aufteilen gelöst werden.
    """
    payload = urllib.parse.urlencode({"query": query, "format": "json"}).encode()
    request = urllib.request.Request(
        ENDPOINT,
        data=payload,
        headers={"User-Agent": USER_AGENT, "Accept": "application/sparql-results+json"},
    )
    last: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)["results"]["bindings"]
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            last = exc
            time.sleep(5 * (attempt + 1))
    assert last is not None
    raise last


def _value(row: Dict[str, dict], key: str, default: str = "") -> str:
    entry = row.get(key)
    return entry["value"] if entry else default


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _point(wkt: str) -> Tuple[float, float]:
    """``Point(13.3777 52.5163)`` → ``(52.5163, 13.3777)``. Wikidata liefert lon lat."""
    try:
        inner = wkt[wkt.index("(") + 1 : wkt.rindex(")")]
        lon, lat = inner.split()
        return float(lat), float(lon)
    except (ValueError, IndexError):
        return math.nan, math.nan


def _batches(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _values(qids: Sequence[str]) -> str:
    return " ".join("wd:" + qid for qid in qids)


def subclasses_of(root: str) -> Set[str]:
    """Alle Unterklassen einer Wurzel, seitenweise (siehe Modul-Doc)."""
    found: Set[str] = set()
    offset = 0
    while True:
        rows = sparql(
            "SELECT ?c WHERE { ?c wdt:P279* wd:%s . } ORDER BY ?c LIMIT %d OFFSET %d"
            % (root, PAGE_SIZE, offset)
        )
        found |= {_qid(_value(row, "c")) for row in rows}
        if len(rows) < PAGE_SIZE:
            return found
        offset += PAGE_SIZE


# ----------------------------------------------------------------------------- Orte

CITY_CANDIDATE_QUERY = """
SELECT ?item ?coord ?p WHERE {
  ?item wdt:P1082 ?p .
  FILTER(?p >= %(min_pop)d)
  ?item wdt:P625 ?coord .
}
"""

CLASS_QUERY = "SELECT ?item ?c WHERE { VALUES ?item { %(items)s } ?item wdt:P31 ?c . }"

DISSOLVED_QUERY = "SELECT ?item WHERE { VALUES ?item { %(items)s } ?item wdt:P576 ?d . }"

DETAIL_QUERY = """
SELECT ?item ?itemLabel ?countryLabel WHERE {
  VALUES ?item { %(items)s }
  OPTIONAL { ?item wdt:P17 ?country . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""


def fetch_cities() -> List[dict]:
    """Orte ab ``MIN_POPULATION``, gefiltert auf echte, heute existierende Siedlungen."""
    print("  Kandidaten (Einwohnerzahl + Koordinate) …", flush=True)
    candidates: Dict[str, dict] = {}
    for row in sparql(CITY_CANDIDATE_QUERY % {"min_pop": MIN_POPULATION}):
        qid = _qid(_value(row, "item"))
        population = int(float(_value(row, "p", "0")))
        # Mehrere Bevölkerungsstände je Ort: der größte gewinnt, damit die Reihenfolge
        # der Zeilen das Ergebnis nicht beeinflusst.
        known = candidates.get(qid)
        if known and known["population"] >= population:
            continue
        lat, lon = _point(_value(row, "coord"))
        candidates[qid] = {"qid": qid, "lat": lat, "lon": lon, "population": population}
    print(f"    {len(candidates)} Objekte")

    print("  Klassen der Kandidaten …", flush=True)
    per_item: Dict[str, Set[str]] = {}
    all_classes: Set[str] = set()
    qids = sorted(candidates)
    for batch in _batches(qids, VALUES_BATCH):
        for row in sparql(CLASS_QUERY % {"items": _values(batch)}):
            class_qid = _qid(_value(row, "c"))
            per_item.setdefault(_qid(_value(row, "item")), set()).add(class_qid)
            all_classes.add(class_qid)
    print(f"    {len(all_classes)} verschiedene Klassen")

    print("  Siedlungs- und Metropolklassen bestimmen …", flush=True)
    settlement: Set[str] = set()
    metro: Set[str] = set()
    for batch in _batches(sorted(all_classes), 400):
        values = _values(batch)
        settlement |= {
            _qid(_value(row, "c"))
            for row in sparql(
                "SELECT ?c WHERE { VALUES ?c { %s } ?c wdt:P279* wd:%s . }"
                % (values, SETTLEMENT_ROOT)
            )
        }
        metro |= {
            _qid(_value(row, "c"))
            for row in sparql(
                "SELECT ?c WHERE { VALUES ?c { %s } ?c wdt:P279* wd:%s . }"
                % (values, METRO_ROOT)
            )
        }
    print(f"    {len(settlement)} Siedlungsklassen, {len(metro)} davon Metropolregionen")

    # Es reicht *eine* Siedlungsklasse, die keine Metropolregion ist. Ein Ausschluss
    # schon bei einer einzigen Metropolklasse war zu scharf: Berlin ist unter anderem
    # „town divided by border“, und das hängt unter „metropolitan area“ — die Stadt
    # flog damit aus dem Verzeichnis, obwohl acht andere Klassen sie als Siedlung
    # ausweisen. „Berlin metropolitan area“ trägt dagegen nur Metropolklassen.
    kept = [
        qid
        for qid in qids
        if (per_item.get(qid, set()) & settlement) - metro
        and not math.isnan(candidates[qid]["lat"])
    ]

    print("  aufgelöste Entitäten aussortieren …", flush=True)
    dissolved: Set[str] = set()
    for batch in _batches(kept, VALUES_BATCH):
        rows = sparql(DISSOLVED_QUERY % {"items": _values(batch)})
        dissolved |= {_qid(_value(row, "item")) for row in rows}
    kept = [qid for qid in kept if qid not in dissolved]
    print(f"    {len(dissolved)} aufgelöst, {len(kept)} Orte bleiben")

    print("  Namen und Länder …", flush=True)
    details = _fetch_details(kept)
    cities = []
    for qid in kept:
        detail = details.get(qid)
        if not detail:
            continue
        city = dict(candidates[qid])
        city.update(detail)
        cities.append(city)
    return sorted(cities, key=lambda c: -c["population"])


def _fetch_details(qids: Sequence[str]) -> Dict[str, dict]:
    """Label und Land für QIDs nachladen. Unbeschriftete Objekte fallen weg."""
    out: Dict[str, dict] = {}
    for batch in _batches(list(qids), VALUES_BATCH):
        for row in sparql(DETAIL_QUERY % {"items": _values(batch)}):
            qid = _qid(_value(row, "item"))
            name = _value(row, "itemLabel")
            if not name or name == qid:  # ohne Namen als CLIP-Prompt wertlos
                continue
            out[qid] = {"name": name, "country": _value(row, "countryLabel")}
    return out


# ---------------------------------------------------------------------- Wahrzeichen

LANDMARK_QUERY = """
SELECT ?item ?itemLabel ?countryLabel ?coord ?sitelinks WHERE {
  VALUES ?class { %(classes)s }
  ?item wdt:P31 ?class .
  ?item wikibase:sitelinks ?sitelinks .
  FILTER(?sitelinks >= %(min_sitelinks)d)
  ?item wdt:P625 ?coord .
  OPTIONAL { ?item wdt:P17 ?country . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""

# Welterbestätten tragen oft gar keine bauliche Klasse („Historisches Zentrum von
# Prag“ ist kein Gebäude), sind aber genau das, was auf Reisefotos landet.
UNESCO_QUERY = """
SELECT ?item ?itemLabel ?countryLabel ?coord ?sitelinks WHERE {
  ?item wdt:P1435 wd:Q9259 .
  ?item wikibase:sitelinks ?sitelinks .
  ?item wdt:P625 ?coord .
  OPTIONAL { ?item wdt:P17 ?country . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
"""


def _parse_landmarks(rows: Iterable[Dict[str, dict]], sink: Dict[str, dict]) -> None:
    for row in rows:
        qid = _qid(_value(row, "item"))
        name = _value(row, "itemLabel")
        if not name or name == qid:
            continue
        sitelinks = int(float(_value(row, "sitelinks", "0")))
        # Dasselbe Objekt kommt über mehrere Klassen; so ist das Ergebnis von der
        # Reihenfolge der Anfragen unabhängig.
        known = sink.get(qid)
        if known and known["sitelinks"] >= sitelinks:
            continue
        lat, lon = _point(_value(row, "coord"))
        sink[qid] = {
            "qid": qid,
            "name": name,
            "country": _value(row, "countryLabel"),
            "lat": lat,
            "lon": lon,
            "sitelinks": sitelinks,
        }


def _fetch_instances(classes: Sequence[str], sink: Dict[str, dict], depth: int = 0) -> None:
    """Instanzen einer Klassengruppe holen; bei Abbruch die Gruppe halbieren."""
    if not classes:
        return
    try:
        rows = sparql(
            LANDMARK_QUERY
            % {"classes": _values(classes), "min_sitelinks": MIN_SITELINKS}
        )
    except Exception as exc:  # noqa: BLE001
        if len(classes) == 1:
            print(f"      ! {classes[0]}: aufgegeben ({type(exc).__name__})", file=sys.stderr)
            return
        middle = len(classes) // 2
        _fetch_instances(classes[:middle], sink, depth + 1)
        _fetch_instances(classes[middle:], sink, depth + 1)
        return
    _parse_landmarks(rows, sink)


def fetch_landmarks() -> List[dict]:
    print("  Klassenbaum aufzählen …", flush=True)
    classes: Set[str] = set()
    for root, label in LANDMARK_ROOTS:
        try:
            found = subclasses_of(root)
            classes |= found
            print(f"    {label}: {len(found)} Klassen (gesamt {len(classes)})", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"    ! {label}: {type(exc).__name__}", file=sys.stderr, flush=True)

    ordered = sorted(classes)
    print(f"  Instanzen von {len(ordered)} Klassen laden …", flush=True)
    sink: Dict[str, dict] = {}
    started = time.time()
    for index, batch in enumerate(_batches(ordered, CLASS_BATCH)):
        _fetch_instances(list(batch), sink)
        done = min((index + 1) * CLASS_BATCH, len(ordered))
        print(
            f"    {done}/{len(ordered)} Klassen, {len(sink)} Wahrzeichen "
            f"({time.time() - started:.0f}s)",
            flush=True,
        )

    try:
        before = len(sink)
        _parse_landmarks(sparql(UNESCO_QUERY), sink)
        print(f"    UNESCO-Welterbe: {len(sink) - before} neu", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"    ! UNESCO-Welterbe: aufgegeben ({type(exc).__name__})", file=sys.stderr)
    return sorted(sink.values(), key=lambda item: -item["sitelinks"])


# --------------------------------------------------------------------- Ortszuordnung


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi, dlambda = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    )
    return 2 * radius * math.asin(math.sqrt(a))


def assign_cities(landmarks: List[dict], cities: List[dict]) -> None:
    """Jedem Wahrzeichen den *größten* Ort im Umkreis eintragen (siehe Modul-Doc).

    Die Orte liegen in 1°-Zellen, geprüft werden nur die neun umliegenden Zellen. Das
    ersetzt das vollständige Kreuzprodukt (Hunderte Millionen Abstandsrechnungen) durch
    einige Dutzend je Wahrzeichen — ohne numpy als Abhängigkeit für ein Werkzeug, das
    einmal läuft. Ein Grad Länge ist am Äquator 111 km und schrumpft zu den Polen, die
    Nachbarzellen decken den 50-km-Radius also überall ab.
    """
    grid: Dict[Tuple[int, int], List[dict]] = {}
    for city in cities:
        if math.isnan(city["lat"]) or math.isnan(city["lon"]):
            continue
        grid.setdefault((int(city["lat"]), int(city["lon"])), []).append(city)

    for landmark in landmarks:
        lat, lon = landmark["lat"], landmark["lon"]
        landmark["city"] = ""
        landmark["distance_km"] = ""
        if math.isnan(lat) or math.isnan(lon):
            continue
        best: dict | None = None
        best_km = 0.0
        base_lat, base_lon = int(lat), int(lon)
        for dlat in (-1, 0, 1):
            for dlon in (-1, 0, 1):
                for city in grid.get((base_lat + dlat, base_lon + dlon), ()):
                    km = haversine_km(lat, lon, city["lat"], city["lon"])
                    if km > CITY_RADIUS_KM:
                        continue
                    # Größter Ort gewinnt; bei gleicher Größe der nähere.
                    if best is None or (city["population"], -km) > (
                        best["population"],
                        -best_km,
                    ):
                        best, best_km = city, km
        if best is not None:
            landmark["city"] = best["name"]
            landmark["distance_km"] = f"{best_km:.1f}"


# --------------------------------------------------------------------------- Ausgabe


def write_csv(path: str, rows: Sequence[dict], columns: Sequence[str]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{path}: {len(rows)} Zeilen, {os.path.getsize(path) / 1024:.0f} KiB")


def main() -> int:
    parser = argparse.ArgumentParser(description="Gazetteer aus Wikidata bauen")
    parser.add_argument("--out", default="gazetteer", help="Zielverzeichnis")
    args = parser.parse_args()

    started = time.time()
    print("Orte laden …", flush=True)
    cities = fetch_cities()

    print("Wahrzeichen laden …", flush=True)
    landmarks = fetch_landmarks()
    print(f"  {len(landmarks)} Wahrzeichen ab {MIN_SITELINKS} Sprachversionen")

    print("Wahrzeichen den Orten zuordnen …", flush=True)
    assign_cities(landmarks, cities)
    located = sum(1 for item in landmarks if item["city"])
    print(f"  {located} in einem Ort, {len(landmarks) - located} nur mit Land")

    write_csv(
        os.path.join(args.out, "cities.csv"),
        cities,
        ("qid", "name", "country", "lat", "lon", "population"),
    )
    write_csv(
        os.path.join(args.out, "landmarks.csv"),
        landmarks,
        ("qid", "name", "country", "city", "lat", "lon", "sitelinks", "distance_km"),
    )
    print(f"fertig in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
