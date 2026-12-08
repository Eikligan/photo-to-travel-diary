#!/usr/bin/env python3
"""Hängt die Wahrzeichenbenennung an der *Zahl* der Kandidaten? — Nein, an ihrer Güte.

Zu O.13. Der Negativprompt-Argmax in ``landmarks.identify`` ist die einzige verbliebene
Ablehnungsinstanz auf der CLIP-Seite, und er ist strukturell schwach: ein zusätzlicher
Kandidat kann den Sieger nur *ersetzen*, nie einen Negativprompt zurück an die Spitze
bringen. Mehr Kandidaten müssten also mechanisch mehr Benennungen ergeben.

Dieses Werkzeug misst das über Zufallsteilmengen der Kandidatenliste (fünf Ziehungen je
Größe) und trennt dabei zwei Größen, die leicht verwechselt werden: die **Benennungsrate**
steigt tatsächlich mit der Kandidatenzahl, die **Bestätigungsquote** gegen Titel und Tags
bleibt flach. Der Rückgang gegenüber O.9 liegt damit nicht an der Zahl der Kandidaten,
sondern an dem, was der Gazetteer liefert.

    YFCC_OUT=YFCC100M/summary_images python tools/yfcc_landmark_dilution.py
"""
import collections, csv, os, random, sys
sys.path.insert(0, '.'); sys.path.insert(0, 'tools')
import numpy as np
from yfcc_landmark_eval import corroborated
from pipeline import landmarks as lm
from pipeline.clipmodel import ClipEncoder, unit_vectors
from pipeline.geolocate import GeoSettings, locate
from pipeline.landmarks import LandmarkSettings

DATA = os.environ.get('YFCC_OUT', 'YFCC100M/summary_images')
rows = [r for r in csv.DictReader(open(os.path.join(DATA,'manifest.csv'),encoding='utf-8'))
        if os.path.exists(r['file'])]
by_city = collections.defaultdict(list)
for r in rows: by_city[r['city']].append(r)

enc = ClipEncoder()
cities = {}
for city in ('Amsterdam','Istanbul','Tokyo','Venice'):
    members = sorted(by_city[city], key=lambda r: r['file'])
    paths = [r['file'] for r in members]
    text_of = {r['file']: f"{r.get('title','')} {r.get('tags','')}" for r in members}
    raw, used = enc.encode_images(paths, batch_size=64, progress=False, normalize=False)
    unit = unit_vectors(raw)
    geo = locate(enc, raw, unit, GeoSettings(mode='auto'))
    cities[city] = (unit, used, text_of, list(geo.candidates))
    print(f"{city}: {len(used)} Bilder, {len(geo.candidates)} Kandidaten", flush=True)

print(f"\n{'N Kand.':>8}{'benannt':>10}{'Benennungsrate':>16}{'bestätigt':>11}{'Quote':>8}")
print('-'*53)
for n in (10, 20, 40, 80, 160, 0):
    tot = collections.Counter()
    for seed in range(5):
        for city,(unit,used,text_of,cands) in cities.items():
            sub = cands if n == 0 or n >= len(cands) else random.Random(seed).sample(cands, n)
            found = lm.identify(enc, unit, LandmarkSettings(names=list(sub)))
            named = [(p, e[0]) for p, e in zip(used, found) if e[0]]
            tot['img'] += len(used); tot['named'] += len(named)
            tot['hit'] += sum(1 for p,a in named if corroborated(a, text_of.get(p,'')))
        if n == 0: break          # ohne Teilmenge ist die Wiederholung identisch
    label = 'alle' if n == 0 else str(n)
    q = tot['hit']/tot['named'] if tot['named'] else 0
    print(f"{label:>8}{tot['named']:>10}{tot['named']/tot['img']:>16.0%}{tot['hit']:>11}{q:>8.1%}")
