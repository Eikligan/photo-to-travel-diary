from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

# Erste Ebene, um Bilder der gleichen Szene zu erkennen
DEFAULT_SCENE_DISTANCE = 0.12

# Zweite Ebene, um Kapitel mithilfe von Mittelwerden der ersten Ebene zusammenzufassen
DEFAULT_CHAPTER_DISTANCE = 0.55

# Grenze bis zu der die Matrix direkt berechnet wird, darüber blockweise
MAX_DIRECT = 6000

# Gewichtung der Reihenfolge in der Distanzberechnung
DEFAULT_SEQUENCE_WEIGHT = 0.75


def cosine_distance_matrix(matrix: np.ndarray) -> np.ndarray:
    """Paarweise Kosinus-Distanzen. Erwartet L2-normalisierte Zeilen (wie von CLIP)."""
    similarity = matrix @ matrix.T
    np.clip(similarity, -1.0, 1.0, out=similarity)
    return (1.0 - similarity).astype(np.float32)


def sequence_aware_distance(
    matrix: np.ndarray,
    positions: Sequence[float],
    weight: float = DEFAULT_SEQUENCE_WEIGHT,
) -> np.ndarray:
    """Kosinus-Distanz, gemischt mit dem Abstand in der Teilungsreihenfolge."""
    distances = cosine_distance_matrix(matrix)
    if weight <= 0.0 or len(positions) < 2:
        return distances
    spots = np.asarray(positions, dtype=np.float32)
    span = float(spots.max() - spots.min())
    if span < 1e-9:
        return distances
    gap = np.abs(spots[:, None] - spots[None, :]) / span
    return (distances + weight * gap).astype(np.float32)


def agglomerative_average(
    distances: np.ndarray, threshold: float
) -> np.ndarray:
    """
    Wrapper um sklearn.cluster.AgglomerativeClustering um die 
    labels zeitlich nach erstem Auftreten zu sortieren.
    """
    size = distances.shape[0]
    if size == 0:
        return np.zeros(0, dtype=np.int64)
    if size == 1:
        return np.zeros(1, dtype=np.int64)

    from sklearn.cluster import AgglomerativeClustering

    raw = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=threshold,
    ).fit_predict(distances.astype(np.float64))

    # Umnummerieren: Cluster in der Reihenfolge ihres kleinsten Mitglieds.
    order: Dict[int, int] = {}
    for label in raw:
        order.setdefault(int(label), len(order))
    return np.array([order[int(label)] for label in raw], dtype=np.int64)


def cluster_embeddings(
    matrix: np.ndarray,
    threshold: float = DEFAULT_SCENE_DISTANCE,
    max_direct: int = MAX_DIRECT,
) -> np.ndarray:
    """Events bzw Etappen werden verglichen um ein Kapitel zu erkennen"""
    count = matrix.shape[0]
    if count == 0:
        return np.zeros(0, dtype=np.int64)
    if count <= max_direct:
        return agglomerative_average(cosine_distance_matrix(matrix), threshold)

    block = max_direct // 2
    offsets: List[int] = []
    centroids: List[np.ndarray] = []
    local_labels = np.zeros(count, dtype=np.int64)
    running = 0
    for start in range(0, count, block):
        chunk = matrix[start : start + block]
        labels = agglomerative_average(cosine_distance_matrix(chunk), threshold)
        for label in range(int(labels.max()) + 1):
            mask = labels == label
            local_labels[start : start + block][mask] = running
            centroids.append(unit_vector(chunk[mask].mean(axis=0)))
            offsets.append(running)
            running += 1

    merged = agglomerative_average(
        cosine_distance_matrix(np.stack(centroids)), threshold
    )
    remap = {offset: int(merged[i]) for i, offset in enumerate(offsets)}
    return np.array([remap[int(label)] for label in local_labels], dtype=np.int64)


def group_indices(labels: Sequence[int]) -> List[List[int]]:
    """Labels → Liste von Indexgruppen, sortiert nach dem kleinsten Index je Gruppe."""
    groups: Dict[int, List[int]] = {}
    for index, label in enumerate(labels):
        groups.setdefault(int(label), []).append(index)
    return [groups[key] for key in sorted(groups, key=lambda k: groups[k][0])]


def unit_vector(vector: np.ndarray) -> np.ndarray:
    """Einen Vektor auf Länge 1 bringen L2-normalisieren."""
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-9 else vector


def centroid(matrix: np.ndarray, indices: Sequence[int]) -> Optional[np.ndarray]:
    """L2-normalisierter Mittelwertvektor einer Indexmenge."""
    if len(indices) == 0:
        return None
    return unit_vector(matrix[np.asarray(indices, dtype=np.intp)].mean(axis=0))
