"""Dense text embedding generator using sentence-transformers with offline TF-IDF/SVD fallback."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


@dataclass
class TextEmbeddingResult:
    """Encoded text vectors and backend metadata."""

    vectors: np.ndarray
    backend: str
    model_name: str
    dim: int


class TextEmbedder:
    """Embed text snippets using all-MiniLM-L6-v2 or deterministic Hashing+SVD fallback."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        prefer_pretrained: bool = True,
        fallback_dim: int = 128,
        local_files_only: bool = False,
    ) -> None:
        self.model_name = model_name
        self.prefer_pretrained = prefer_pretrained
        self.fallback_dim = fallback_dim
        self.local_files_only = local_files_only
        self._st_model: Any = None
        self._svd: TruncatedSVD | None = None
        self._vectorizer: HashingVectorizer | None = None
        self.active_backend: str = "uninitialized"

    def _try_load_sentence_transformer(self) -> bool:
        if not self.prefer_pretrained:
            return False
        if self._st_model is not None:
            return True
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            if torch.get_num_threads() > 1:
                torch.set_num_threads(1)
            self._st_model = SentenceTransformer(
                self.model_name,
                local_files_only=self.local_files_only,
            )
            self.active_backend = "sentence_transformers"
            return True
        except Exception:
            self._st_model = None
            return False

    def encode(self, texts: Sequence[str], batch_size: int = 128) -> TextEmbeddingResult:
        """Encode a sequence of texts into L2-normalized float32 embeddings."""
        text_list = [str(t) for t in texts]
        if len(text_list) == 0:
            return TextEmbeddingResult(
                vectors=np.zeros((0, self.fallback_dim), dtype=np.float32),
                backend="empty",
                model_name=self.model_name,
                dim=self.fallback_dim,
            )

        if self._try_load_sentence_transformer() and self._st_model is not None:
            if len(text_list) > 500:
                unique_texts, inv_idx = np.unique(
                    np.asarray(text_list, dtype=object), return_inverse=True
                )
                u_vecs = self._st_model.encode(
                    unique_texts.tolist(),
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                arr = np.asarray(u_vecs, dtype=np.float32)[inv_idx]
            else:
                vecs = self._st_model.encode(
                    text_list,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                arr = np.asarray(vecs, dtype=np.float32)
            return TextEmbeddingResult(
                vectors=arr,
                backend="sentence_transformers",
                model_name=self.model_name,
                dim=int(arr.shape[1]),
            )

        # Deterministic offline fallback using HashingVectorizer + TruncatedSVD
        if self._vectorizer is None:
            self._vectorizer = HashingVectorizer(
                n_features=2048,
                ngram_range=(1, 2),
                alternate_sign=False,
                norm="l2",
            )
        sparse_mat = self._vectorizer.transform(text_list)
        if self._svd is None:
            n_comp = min(self.fallback_dim, max(2, min(sparse_mat.shape) - 1))
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            dense = self._svd.fit_transform(sparse_mat)
        else:
            dense = self._svd.transform(sparse_mat)
        arr = normalize(dense, norm="l2").astype(np.float32)
        self.active_backend = "hashing_svd_fallback"
        return TextEmbeddingResult(
            vectors=arr,
            backend="hashing_svd_fallback",
            model_name="hashing-ngram-svd",
            dim=int(arr.shape[1]),
        )
