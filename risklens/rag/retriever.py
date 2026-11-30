"""Hybrid BM25 + FAISS retrieval with Reciprocal Rank Fusion and RBAC filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

import torch  # isort: skip  # Ensure OpenMP loads cleanly before faiss on Windows
import faiss  # isort: skip
import numpy as np
from rank_bm25 import BM25Okapi

from risklens.embeddings.text_embeddings import TextEmbedder
from risklens.rag.chunker import DocumentChunk

torch.set_num_threads(1)
faiss.omp_set_num_threads(1)

RetrievalMode = Literal["bm25", "dense", "hybrid"]

ROLE_ACCESS_MAP: dict[str, set[str]] = {
    "public_internal": {"public_internal"},
    "collections_agent": {"public_internal", "collections_agent"},
    "underwriter": {"public_internal", "collections_agent", "underwriter"},
    "fraud_investigator": {
        "public_internal",
        "collections_agent",
        "underwriter",
        "fraud_investigation_only",
    },
    "admin": {
        "public_internal",
        "collections_agent",
        "underwriter",
        "fraud_investigation_only",
    },
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def allowed_levels_for_role(role: str) -> set[str]:
    """Fail-closed RBAC mapping returning permitted document access levels for a caller role."""
    return ROLE_ACCESS_MAP.get(role, {"public_internal"})


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    score: float
    rank: int
    mode: RetrievalMode


class HybridPolicyRetriever:
    """Indexes policy chunks for BM25, dense FAISS, and RRF hybrid search with RBAC."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        prefer_pretrained: bool = True,
        local_files_only: bool = True,
    ) -> None:
        self.chunks = chunks
        self._tokenized_corpus = [_tokenize(f"{c.title} {c.section} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus)
        self._embedder = TextEmbedder(
            prefer_pretrained=prefer_pretrained,
            local_files_only=local_files_only,
        )
        texts = [f"{c.title} | {c.section}\n{c.text}" for c in chunks]
        emb_res = self._embedder.encode(texts)
        self.dense_backend = emb_res.backend
        self._vectors = np.ascontiguousarray(emb_res.vectors, dtype=np.float32)
        if len(self._vectors) > 0:
            faiss.normalize_L2(self._vectors)
            self._faiss_index = faiss.IndexFlatIP(self._vectors.shape[1])
            self._faiss_index.add(self._vectors)
        else:
            self._faiss_index = faiss.IndexFlatIP(128)

    def _authorized_indices(
        self,
        role: str,
        product: str | None = None,
        department: str | None = None,
    ) -> list[int]:
        allowed = allowed_levels_for_role(role)
        idxs = []
        for i, ch in enumerate(self.chunks):
            if ch.access_level not in allowed:
                continue
            if product and ch.product not in (product, "all"):
                continue
            if department and ch.department != department:
                continue
            idxs.append(i)
        return idxs

    def retrieve(
        self,
        query: str,
        role: str = "public_internal",
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        product: str | None = None,
        department: str | None = None,
        rrf_k: int = 60,
    ) -> list[RetrievedChunk]:
        """Retrieve top_k authorized policy chunks using BM25, dense FAISS, or RRF hybrid."""
        auth_idxs = self._authorized_indices(role=role, product=product, department=department)
        if not auth_idxs:
            return []
        auth_set = set(auth_idxs)

        # BM25 ranking over authorized subset
        bm25_scores = self._bm25.get_scores(_tokenize(query))
        bm25_ranked = sorted(auth_idxs, key=lambda idx: float(bm25_scores[idx]), reverse=True)

        # Dense FAISS search (over-fetch then filter strictly by authorized set)
        q_emb = np.ascontiguousarray(self._embedder.encode([query]).vectors, dtype=np.float32)
        faiss.normalize_L2(q_emb)
        fetch_n = len(self.chunks)
        d_scores_arr, d_idx_arr = self._faiss_index.search(q_emb, fetch_n)
        dense_ranked = [int(i) for i in d_idx_arr[0] if int(i) in auth_set]
        dense_score_map = {
            int(i): float(s)
            for i, s in zip(d_idx_arr[0], d_scores_arr[0], strict=True)
            if int(i) in auth_set
        }

        if mode == "bm25":
            selected = [(idx, float(bm25_scores[idx])) for idx in bm25_ranked[:top_k]]
        elif mode == "dense":
            selected = [(idx, dense_score_map.get(idx, 0.0)) for idx in dense_ranked[:top_k]]
        elif mode == "hybrid":
            rrf_scores: dict[int, float] = {}
            for rank_pos, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank_pos)
            for rank_pos, idx in enumerate(dense_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank_pos)
            ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            selected = [(idx, float(score)) for idx, score in ordered]
        else:
            raise ValueError(f"Unsupported retrieval mode: {mode}")

        return [
            RetrievedChunk(chunk=self.chunks[idx], score=round(score, 6), rank=rank_i, mode=mode)
            for rank_i, (idx, score) in enumerate(selected, start=1)
        ]

    def to_dicts(self, results: list[RetrievedChunk]) -> list[dict[str, Any]]:
        """Serialize retrieved chunks for API and evaluation outputs."""
        return [
            {
                "rank": r.rank,
                "score": r.score,
                "mode": r.mode,
                "chunk_id": r.chunk.chunk_id,
                "doc_id": r.chunk.doc_id,
                "title": r.chunk.title,
                "product": r.chunk.product,
                "department": r.chunk.department,
                "access_level": r.chunk.access_level,
                "version": r.chunk.version,
                "section": r.chunk.section,
                "text": r.chunk.text,
            }
            for r in results
        ]
