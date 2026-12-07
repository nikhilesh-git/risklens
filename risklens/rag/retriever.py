"""Hybrid BM25 + FAISS retrieval with Reciprocal Rank Fusion and RBAC filtering."""

from __future__ import annotations

import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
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


def allowed_levels_for_role(role: str | None) -> set[str]:
    """Fail-closed RBAC mapping returning permitted document access levels for a caller role.

    Missing, empty, or unknown roles receive *no* access (empty set). Callers must use a
    known role explicitly; there is no implicit fallback to ``public_internal``.
    """
    if not role:
        return set()
    return set(ROLE_ACCESS_MAP.get(role, set()))


@dataclass
class AuthzFilterReport:
    """What RBAC removed for one query (counts and access levels only, never content)."""

    role: str
    allowed_levels: list[str]
    unfiltered_top_k_count: int
    filtered_out_count: int
    filtered_access_levels: dict[str, int] = field(default_factory=dict)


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
        cache_size: int = 0,
    ) -> None:
        self.chunks = chunks
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple[Any, ...], tuple[RetrievedChunk, ...]] = OrderedDict()
        self._cache_lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0
        self.last_cache_hit = False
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

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed texts with the same backend used for the dense index (for evaluation)."""
        vecs = np.ascontiguousarray(self._embedder.encode(texts).vectors, dtype=np.float32)
        if len(vecs):
            faiss.normalize_L2(vecs)
        return vecs

    def _rank(
        self,
        query: str,
        auth_idxs: list[int],
        top_k: int,
        mode: RetrievalMode,
        rrf_k: int,
    ) -> list[tuple[int, float]]:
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
            return [(idx, float(bm25_scores[idx])) for idx in bm25_ranked[:top_k]]
        if mode == "dense":
            return [(idx, dense_score_map.get(idx, 0.0)) for idx in dense_ranked[:top_k]]
        if mode == "hybrid":
            rrf_scores: dict[int, float] = {}
            for rank_pos, idx in enumerate(bm25_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank_pos)
            for rank_pos, idx in enumerate(dense_ranked, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank_pos)
            ordered = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
            return [(idx, float(score)) for idx, score in ordered]
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    def _cache_key(
        self,
        query: str,
        role: str,
        top_k: int,
        mode: str,
        product: str | None,
        department: str | None,
        rrf_k: int,
    ) -> tuple[Any, ...]:
        # The authorization context (role AND its resolved access levels) is part of the key,
        # so a cached result for one role can never be served to another role.
        levels = tuple(sorted(allowed_levels_for_role(role)))
        norm_q = " ".join(query.lower().split())
        return (role, levels, norm_q, top_k, mode, product, department, rrf_k)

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
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"Unsupported retrieval mode: {mode}")
        key = self._cache_key(query, role, top_k, mode, product, department, rrf_k)
        if self.cache_size > 0:
            with self._cache_lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    self.last_cache_hit = True
                    return list(cached)
            self.cache_misses += 1
        self.last_cache_hit = False

        auth_idxs = self._authorized_indices(role=role, product=product, department=department)
        selected = self._rank(query, auth_idxs, top_k, mode, rrf_k)
        results = [
            RetrievedChunk(chunk=self.chunks[idx], score=round(score, 6), rank=rank_i, mode=mode)
            for rank_i, (idx, score) in enumerate(selected, start=1)
        ]
        if self.cache_size > 0:
            with self._cache_lock:
                self._cache[key] = tuple(results)
                self._cache.move_to_end(key)
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        return results

    def authz_filter_report(
        self,
        query: str,
        role: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        rrf_k: int = 60,
    ) -> AuthzFilterReport:
        """Report how many of the *unfiltered* top-k candidates RBAC removed for this role.

        Used for auditing unauthorized retrieval attempts. Only counts and access levels are
        returned; restricted chunk content is never exposed.
        """
        all_idxs = list(range(len(self.chunks)))
        unfiltered = self._rank(query, all_idxs, top_k, mode, rrf_k)
        allowed = allowed_levels_for_role(role)
        filtered_levels: dict[str, int] = {}
        for idx, _ in unfiltered:
            lvl = self.chunks[idx].access_level
            if lvl not in allowed:
                filtered_levels[lvl] = filtered_levels.get(lvl, 0) + 1
        return AuthzFilterReport(
            role=role,
            allowed_levels=sorted(allowed),
            unfiltered_top_k_count=len(unfiltered),
            filtered_out_count=sum(filtered_levels.values()),
            filtered_access_levels=filtered_levels,
        )

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._cache.clear()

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
                "effective_date": r.chunk.effective_date,
                "text": r.chunk.text,
            }
            for r in results
        ]
