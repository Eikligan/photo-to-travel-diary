from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

import imagehash

ROTATIONS = 4


def hash_to_int(value: "imagehash.ImageHash") -> int:
    """64-Bit-Hash als ``int`` — die Bit-Matrix zeilenweise gelesen."""
    return int("".join("1" if bit else "0" for bit in value.hash.flatten()), 2)


def _variants(hashes: Sequence["imagehash.ImageHash"]) -> List[int]:
    """Die vier Rotationsvarianten eines Bildes als Integer."""
    return [hash_to_int(h) for h in hashes[:ROTATIONS]]


class HashStore:
    """pHash-Matrix der behaltenen Bilder; liefert Distanzen vektorisiert.

    Layout: ``(n_bilder, 4)`` als ``uint64``. Die Kapazität wächst durch Verdopplung,
    damit ein Anhängen amortisiert konstant bleibt und keine Matrix pro Bild neu
    alloziert wird.
    """

    def __init__(self, capacity: int = 256) -> None:
        self._data = np.zeros((max(1, capacity), ROTATIONS), dtype=np.uint64)
        self._size = 0

    def __len__(self) -> int:
        return self._size

    @property
    def matrix(self) -> np.ndarray:
        return self._data[: self._size]

    def add(self, hashes: Sequence["imagehash.ImageHash"]) -> int:
        """Hängt ein Bild an und liefert seinen Index."""
        if self._size == len(self._data):
            grown = np.zeros((len(self._data) * 2, ROTATIONS), dtype=np.uint64)
            grown[: self._size] = self._data[: self._size]
            self._data = grown
        self._data[self._size] = np.array(_variants(hashes), dtype=np.uint64)
        self._size += 1
        return self._size - 1

    def replace(self, index: int, hashes: Sequence["imagehash.ImageHash"]) -> None:
        """Ersetzt die Hashes an ``index`` (Stage 1 tauscht das schärfere Bild ein)."""
        self._data[index] = np.array(_variants(hashes), dtype=np.uint64)

    def distances(
        self, hashes: Sequence["imagehash.ImageHash"], indices: Optional[Sequence[int]] = None
    ) -> np.ndarray:
        """Minimale Hamming-Distanz über alle Rotationspaare, je behaltenem Bild.

        Ohne ``indices`` gegen alle behaltenen Bilder (vollständiger paarweiser
        Vergleich), sonst nur gegen die angegebene Teilmenge. Rückgabe ist ein Array
        in der Reihenfolge von ``indices`` bzw. der Bildindizes.
        """
        target = self.matrix if indices is None else self._data[np.asarray(indices, dtype=np.intp)]
        if target.size == 0:
            return np.zeros(0, dtype=np.int64)
        query = np.array(_variants(hashes), dtype=np.uint64)
        # (4, n, 4) -> Minimum über die beiden Rotationsachsen ergibt (n,).
        xor = query[:, None, None] ^ target[None, :, :]
        return np.bitwise_count(xor).min(axis=(0, 2)).astype(np.int64)


def choose_strategy(time_is_reliable: bool) -> str:
    """Automatische Wahl des Dedup-Verfahrens — es hängt allein am Zeitsignal.

    * verlässlich → ``time-window``: die Annahme „Duplikate entstehen als Serie
      innerhalb weniger Minuten“ trägt, und die Partitionierung ist die billigste.
    * sonst → ``pairwise``: vollständiger Vergleich über ``HashStore``, vektorisiert.
    """
    return "time-window" if time_is_reliable else "pairwise"
