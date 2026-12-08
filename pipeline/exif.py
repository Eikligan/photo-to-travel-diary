from __future__ import annotations

import math
import os
from datetime import datetime
from typing import Optional, Tuple

from PIL import Image

# EXIF-Tag-IDs
TAG_DATETIME = 306  # DateTime (IFD0)
TAG_DATETIME_ORIGINAL = 36867  # DateTimeOriginal (Exif-IFD)
TAG_MAKE = 271
TAG_MODEL = 272
TAG_IMAGE_DESCRIPTION = 270
IFD_EXIF = 0x8769
IFD_GPS = 0x8825

EXIF_DATETIME_FORMAT = "%Y:%m:%d %H:%M:%S"


def _parse_exif_datetime(raw: object) -> Optional[datetime]:
    if not isinstance(raw, str):
        return None
    try:
        return datetime.strptime(raw.strip(), EXIF_DATETIME_FORMAT)
    except ValueError:
        return None

def read_exif_datetime(path: str) -> Optional[datetime]:
    """DateTimeOriginal, sonst DateTime. None wenn beides fehlt."""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif:
                return None
            dt = _parse_exif_datetime(exif.get_ifd(IFD_EXIF).get(TAG_DATETIME_ORIGINAL))
            if dt is None:
                dt = _parse_exif_datetime(exif.get(TAG_DATETIME_ORIGINAL))
            if dt is None:
                dt = _parse_exif_datetime(exif.get(TAG_DATETIME))
            return dt
    except Exception:  # noqa: BLE001 - defekte Datei: wie "kein Zeitstempel" behandeln
        return None


def haversine_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Distanz zwischen zwei GPS-Koordinaten in km (Haversine-Formel)."""
    lat1, lon1 = math.radians(a[0]), math.radians(a[1])
    lat2, lon2 = math.radians(b[0]), math.radians(b[1])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2 # Haversine-Formel -> Distanz zwischen zwei Punkten über der Erdoberfläche.
    return 2 * 6371.0088 * math.asin(math.sqrt(h))


def _degrees_to_dms(value: float) -> Tuple[float, float, float]:
    value = abs(value)
    degrees = int(value)
    minutes_full = (value - degrees) * 60.0
    minutes = int(minutes_full)
    seconds = round((minutes_full - minutes) * 60.0, 4)
    return float(degrees), float(minutes), float(seconds)


def build_exif_bytes(
    timestamp: datetime,
    gps: Optional[Tuple[float, float]] = None,
    make: str = "SyntheticCam",
    model: str = "TestSet-1",
    description: Optional[str] = None,
) -> bytes:
    """
    Baut ein vollständiges Exif-Payload (ohne ``Exif\\x00\\x00``-Präfix).
    Wird nur für Testdatensatz-Generierung verwendet
    """
    exif = Image.Exif()
    stamp = timestamp.strftime(EXIF_DATETIME_FORMAT)
    exif[TAG_DATETIME] = stamp
    exif[TAG_MAKE] = make
    exif[TAG_MODEL] = model
    if description:
        exif[TAG_IMAGE_DESCRIPTION] = description

    exif_ifd = exif.get_ifd(IFD_EXIF)
    exif_ifd[TAG_DATETIME_ORIGINAL] = stamp
    exif_ifd[36868] = stamp  # DateTimeDigitized

    if gps is not None:
        lat, lon = gps
        gps_ifd = exif.get_ifd(IFD_GPS)
        gps_ifd[1] = "N" if lat >= 0 else "S"
        gps_ifd[2] = _degrees_to_dms(lat)
        gps_ifd[3] = "E" if lon >= 0 else "W"
        gps_ifd[4] = _degrees_to_dms(lon)

    payload = exif.tobytes()
    # Pillow >= 6 liefert das "Exif\x00\x00"-Präfix bereits mit; robust abschneiden.
    if payload.startswith(b"Exif\x00\x00"):
        payload = payload[6:]
    return payload


def _iter_jpeg_segments(data: bytes):
    """Liefert (marker, start, end) für jedes JPEG-Segment bis zum Scan-Beginn."""
    i = 2
    while i < len(data) - 1:
        if data[i] != 0xFF:
            break
        marker = data[i + 1]
        if marker == 0xD8 or marker == 0x01 or 0xD0 <= marker <= 0xD7:
            yield marker, i, i + 2
            i += 2
            continue
        if marker == 0xDA:  # Start of Scan: ab hier folgen die Bilddaten
            yield marker, i, len(data)
            return
        seglen = int.from_bytes(data[i + 2 : i + 4], "big")
        yield marker, i, i + 2 + seglen
        i += 2 + seglen


def write_jpeg_with_exif(src_path: str, dst_path: str, exif_payload: bytes) -> None:
    """Kopiert src_path nach dst_path und ersetzt dabei das EXIF-Segment.
    Schärfe/Helligkeit bleiben exakt erhalten.
    Wird nur für Testdatensatz-Generierung verwendet
    """
    with open(src_path, "rb") as handle:
        data = handle.read()
    if data[:2] != b"\xff\xd8":
        raise ValueError(f"{src_path} ist kein JPEG (SOI fehlt)")

    app1 = b"Exif\x00\x00" + exif_payload
    app1_segment = b"\xff\xe1" + (len(app1) + 2).to_bytes(2, "big") + app1

    out = bytearray(b"\xff\xd8")
    inserted = False
    for marker, start, end in _iter_jpeg_segments(data):
        if marker == 0xD8:
            continue
        if marker == 0xDA:
            if not inserted:
                out += app1_segment
                inserted = True
            out += data[start:end]
            break
        is_old_exif = marker == 0xE1 and data[start + 4 : start + 10] == b"Exif\x00\x00"
        if not is_old_exif:
            out += data[start:end]
        if marker == 0xE0 and not inserted:  # direkt nach JFIF einfügen
            out += app1_segment
            inserted = True

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with open(dst_path, "wb") as handle:
        handle.write(bytes(out))

