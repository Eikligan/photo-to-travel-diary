from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

# Kosinus-Ähnlichkeit, ab der ein Gesicht einer Person zugeordnet wird
DEFAULT_THRESHOLD = 0.42

# Mindestabstand zwischen bester und zweitbester Person.
DEFAULT_MARGIN = 0.05

class FaceBackendUnavailable(RuntimeError):
    """Das Gesichtserkennungs-Backend ist nicht installiert."""


@dataclass
class DetectedFace:
    """Ein gefundenes Gesicht in einem Bild."""

    box: Tuple[int, int, int, int]  # (left, top, right, bottom)
    embedding: np.ndarray  # L2-normalisiert
    score: float = 0.0  # Konfidenz

    @property
    def area(self) -> int:
        left, top, right, bottom = self.box
        return max(0, right - left) * max(0, bottom - top)


@dataclass
class FaceMatch:
    """Zuordnung eines Gesichts zu einer angelegten Person."""

    face: DetectedFace
    person_id: int
    name: str
    similarity: float


@dataclass
class Person:
    """Eine angelernte Person samt ihrer Referenz-Embeddings."""

    id: int
    name: str
    embeddings: List[np.ndarray] = field(default_factory=list)

    @property
    def reference_count(self) -> int:
        return len(self.embeddings)


class People:
    """Die angelernten Personen einer Sitzung"""

    def __init__(self) -> None:
        self._people: Dict[int, Person] = {}
        self._next_id = 1

    def add(self, name: str) -> int:
        """Person anlegen"""
        name = name.strip()
        for person in self._people.values():
            if person.name == name:
                return person.id
        person = Person(id=self._next_id, name=name)
        self._people[person.id] = person
        self._next_id += 1
        return person.id

    def add_embedding(self, person_id: int, embedding: np.ndarray) -> None:
        self._people[person_id].embeddings.append(np.asarray(embedding, dtype=np.float32))

    def all(self) -> List[Person]:
        return [self._people[key] for key in sorted(self._people)]

    def delete(self, person_id: int) -> None:
        self._people.pop(person_id, None)

    def purge(self) -> int:
        """Alle Embeddings verwerfen, die Personen selbst behalten."""
        removed = sum(person.reference_count for person in self._people.values())
        for person in self._people.values():
            person.embeddings.clear()
        return removed

    def clear(self) -> None:
        self._people.clear()

    def __len__(self) -> int:
        return len(self._people)


@dataclass
class FaceSettings:
    """Konfiguration der Gesichtserkennung für Stage 2."""

    enabled: bool = False
    threshold: Optional[float] = None
    margin: float = DEFAULT_MARGIN
    min_face_size: int = 40
    detect_size: int = 640
    #: person_id -> (Name, Referenzmatrix (n, dim))
    references: Dict[int, Tuple[str, np.ndarray]] = field(default_factory=dict)

    def resolved_threshold(self) -> float:
        return self.threshold if self.threshold is not None else DEFAULT_THRESHOLD

    @property
    def usable(self) -> bool:
        return self.enabled and bool(self.references)


def _normalise(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(array))
    return array / norm if norm > 1e-9 else array


# Backends
class FaceEncoder:
    """Wrapper um insightface, das Modell wird beim ersten Bild geladen."""

    def __init__(self, detect_size: int = 640) -> None:
        self.detect_size = detect_size
        self._model = None

    @staticmethod
    def available() -> bool:
        try:
            import insightface
            import onnxruntime
        except ImportError:
            return False
        return True

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise FaceBackendUnavailable(
                "insightface ist nicht installiert.\n"
                "  Installieren: uv pip install insightface onnxruntime"
            ) from exc
        # Nur Detektion + Erkennung
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])
        app.prepare(ctx_id=-1, det_size=(self.detect_size, self.detect_size))
        self._model = app

    def detect(self, path: str, min_face_size: int = 40) -> List[DetectedFace]:
        """Alle Gesichter eines Bildes mit Box und normalisiertem Embedding."""
        import cv2

        self._ensure_loaded()
        image = cv2.imread(path)
        if image is None:
            return []
        out: List[DetectedFace] = []
        for face in self._model.get(image):  # type: ignore[union-attr]
            left, top, right, bottom = (int(value) for value in face.bbox)
            if min(right - left, bottom - top) < min_face_size:
                continue
            out.append(
                DetectedFace(
                    box=(left, top, right, bottom),
                    embedding=_normalise(face.normed_embedding),
                    score=float(getattr(face, "det_score", 0.0)),
                )
            )
        return out

    def encode_reference(self, path: str, min_face_size: int = 40) -> Optional[np.ndarray]:
        """Embedding des größten Gesichts eines Referenzbildes."""
        faces = self.detect(path, min_face_size=min_face_size)
        if not faces:
            return None
        return max(faces, key=lambda face: face.area).embedding


def match_face(
    face: DetectedFace,
    references: Dict[int, Tuple[str, np.ndarray]],
    threshold: float,
    margin: float = DEFAULT_MARGIN,
) -> Optional[FaceMatch]:
    """Bestes Match für ein Gesicht, oder None."""
    scored: List[Tuple[float, int, str]] = []
    for person_id, (name, matrix) in references.items():
        if matrix is None or matrix.size == 0:
            continue
        similarity = float(np.max(matrix @ face.embedding))
        scored.append((similarity, person_id, name))
    if not scored:
        return None

    scored.sort(reverse=True)
    best_similarity, person_id, name = scored[0]
    if best_similarity < threshold:
        return None
    if len(scored) > 1 and best_similarity - scored[1][0] < margin:
        return None  # zu dicht beieinander — lieber nicht benennen
    return FaceMatch(face=face, person_id=person_id, name=name, similarity=best_similarity)


def build_references(people: Sequence[Person]) -> Dict[int, Tuple[str, np.ndarray]]:
    """Person-Liste → Referenzstruktur für match_face."""
    references: Dict[int, Tuple[str, np.ndarray]] = {}
    for person in people:
        if not person.embeddings:
            continue
        matrix = np.stack([_normalise(vector) for vector in person.embeddings])
        references[person.id] = (person.name, matrix)
    return references


@dataclass
class ImageFaces:
    """Ergebnis der Gesichtserkennung für ein einzelnes Bild."""

    path: str
    faces: int = 0
    matches: List[FaceMatch] = field(default_factory=list)

    @property
    def names(self) -> List[str]:
        """Erkannte Namen, ohne Wiederholung, in der Reihenfolge der Erkennung."""
        return list(dict.fromkeys(match.name for match in self.matches))


def analyse_image(
    encoder: FaceEncoder, path: str, settings: FaceSettings
) -> ImageFaces:
    """Ein Bild: Ähnlichstes Gesicht finden und den angelegten Personen zuordnen."""
    result = ImageFaces(path=path)
    faces = encoder.detect(path, min_face_size=settings.min_face_size)
    result.faces = len(faces)
    threshold = settings.resolved_threshold()

    best_by_person: Dict[int, Tuple[int, FaceMatch]] = {}
    for index, face in enumerate(faces):
        match = match_face(face, settings.references, threshold, settings.margin)
        if match is None:
            continue
        previous = best_by_person.get(match.person_id)
        if previous is None or match.similarity > previous[1].similarity:
            best_by_person[match.person_id] = (index, match)

    for _index, match in sorted(best_by_person.values()):
        result.matches.append(match)
    return result


def settings_from_people(
    people: People,
    enabled: bool = True,
    threshold: Optional[float] = None,
    margin: float = DEFAULT_MARGIN,
) -> FaceSettings:
    """FaceSettings aus einer People-Sammlung bauen. Keine People keine Erkennung.
    """
    references = build_references(people.all())
    return FaceSettings(
        enabled=enabled and bool(references),
        threshold=threshold,
        margin=margin,
        references=references,
    )


def analyse_images(
    paths: Sequence[str],
    settings: FaceSettings,
    progress: bool = True,
) -> Dict[str, ImageFaces]:
    """Gesichtserkennung über eine Bildliste. Pfad → Ergebnis."""
    from tqdm import tqdm

    from pipeline.progress import progress_bar

    if not settings.usable:
        return {}
    encoder = FaceEncoder(detect_size=settings.detect_size)
    results: Dict[str, ImageFaces] = {}
    bar = progress_bar(total=len(paths), desc="Gesichter", unit="img", disable=not progress)
    try:
        for path in paths:
            try:
                results[path] = analyse_image(encoder, path, settings)
            except FaceBackendUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001
                tqdm.write(f"[gesichter] übersprungen ({os.path.basename(path)}): {exc}")
                results[path] = ImageFaces(path=path)
            finally:
                bar.update(1)
    finally:
        bar.close()
    return results

def settings_from_paths(
    dirs: Sequence[str],
    enabled: bool = True,
    threshold: Optional[float] = None,
    margin: float = DEFAULT_MARGIN,
) -> FaceSettings:
    """FaceSettings aus einer Bildliste bauen. Keine Bilder keine Erkennung."""
    people = People()
    encoder = FaceEncoder()
    for directory in dirs:
        person_id = people.add(os.path.basename(os.path.normpath(directory)))
        for path in sorted(os.listdir(directory)):
            embedding = encoder.encode_reference(os.path.join(directory, path))
            if embedding is not None:
                people.add_embedding(person_id, embedding)
    learned = sum(person.reference_count for person in people.all())
    print(f"[gesichter] {len(people)} Personen, {learned} Referenzen gelernt")
    return settings_from_people(people, enabled=enabled, threshold=threshold, margin=margin)
