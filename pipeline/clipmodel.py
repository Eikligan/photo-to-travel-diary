from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.special import softmax as sp_softmax
from sklearn.preprocessing import normalize as l2_normalize

from pipeline.progress import progress_bar

CLIP_MODEL_NAME = "ViT-L/14"


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        return "cpu"


class ClipEncoder:
    """Lädt CLIP einmal und liefert normalisierte Embeddings."""

    def __init__(self, device: str = "auto", model_name: str = CLIP_MODEL_NAME) -> None:
        self.device = pick_device(device)
        self.model_name = model_name
        self._model = None
        self._preprocess = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import clip  # type: ignore
        except ImportError as exc:  # pragma: no cover - Abhängigkeit fehlt
            raise RuntimeError(
                "CLIP ist nicht installiert. Installiere 'openai-clip' und 'torch'"
            ) from exc
        self._model, self._preprocess = clip.load(self.model_name, device=self.device)
        if self._model is None:
            raise RuntimeError(f"CLIP-Modell {self.model_name} konnte nicht geladen werden.")
        self._model.eval()

    def encode_images(
        self,
        paths: Sequence[str],
        batch_size: int = 32,
        progress: bool = True,
        normalize: bool = True,
    ) -> Tuple[np.ndarray, List[str]]:
        """Embeddings [N, D], tatsächlich verarbeitete Pfade. Unlesbare Bilder entfallen."""
        import torch

        self._ensure_loaded()
        vectors: List[np.ndarray] = []
        used: List[str] = []
        bar = progress_bar(total=len(paths), desc="CLIP embed", unit="img", disable=not progress)
        try:
            for start in range(0, len(paths), batch_size):
                chunk = paths[start : start + batch_size]
                tensors, chunk_paths = [], []
                for path in chunk:
                    try:
                        with Image.open(path) as img:
                            tensors.append(self._preprocess(img.convert("RGB")))  # type: ignore[misc]
                        chunk_paths.append(path)
                    except Exception:  # noqa: BLE001 - defektes Bild überspringen
                        continue
                    finally:
                        bar.update(1)
                if not tensors:
                    continue
                with torch.no_grad():
                    batch = torch.stack(tensors).to(self.device)
                    if self._model is None:
                        raise RuntimeError("CLIP-Modell ist nicht geladen.")
                    features = self._model.encode_image(batch)  # type: ignore[union-attr]
                    if normalize:
                        features = features / features.norm(dim=-1, keepdim=True)
                vectors.append(features.cpu().numpy().astype(np.float32))
                used.extend(chunk_paths)
        finally:
            bar.close()
        if not vectors:
            if self._model is None:
                raise RuntimeError("CLIP-Modell ist nicht geladen.")
            return np.zeros((0, self._model.visual.output_dim), dtype=np.float32), []
        return np.concatenate(vectors, axis=0), used

    def encode_texts(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        import clip  # type: ignore
        import torch

        self._ensure_loaded()
        out: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            tokens = clip.tokenize(list(texts[start : start + batch_size])).to(self.device)
            with torch.no_grad():
                if self._model is None:
                    raise RuntimeError("CLIP-Modell ist nicht geladen.")
                features = self._model.encode_text(tokens)  # type: ignore[union-attr]
                features = features / features.norm(dim=-1, keepdim=True)
            out.append(features.cpu().numpy().astype(np.float32))
        if not out:
            return np.zeros((0, 512), dtype=np.float32)
        return np.concatenate(out, axis=0)


def unit_vectors(matrix: np.ndarray) -> np.ndarray:
    """
    Wrapper um sklearn.preprocessing.normalize weil die funktion bereits oft importiert wurde
    """
    return l2_normalize(matrix)


def softmax(logits: np.ndarray) -> np.ndarray:
    """
    Wrapper weil die axis zu oft vergessen wird
    """
    return sp_softmax(logits, axis=-1)
