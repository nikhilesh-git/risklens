"""Context selection: de-duplication, budget control, and conflicting/outdated policy handling."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from risklens.rag.retriever import RetrievedChunk
from risklens.rag.text_utils import content_terms


@dataclass
class PolicyConflict:
    topic: str
    current_doc_id: str
    current_version: str
    superseded: list[dict[str, str]] = field(default_factory=list)

    def note(self) -> str:
        olds = ", ".join(f"{s['doc_id']} ({s['version']})" for s in self.superseded)
        return (
            f"Conflicting versions of '{self.topic}' were retrieved; {olds} superseded by "
            f"{self.current_doc_id} ({self.current_version}). Only the current version is used."
        )


def find_targeted_docs(
    query: str, hits: list[RetrievedChunk], min_title_coverage: float = 0.6
) -> tuple[set[str], set[str]]:
    """Documents the user explicitly named (>= 60% of title terms present in the query).

    Returns (targeted doc_ids, union of their title terms). Many SOPs share templated wording
    with different thresholds, so when a user names a policy the answer must come from that
    policy and not from a look-alike document.
    """
    q_terms = content_terms(query, drop_generic=False)
    targeted: set[str] = set()
    title_terms: set[str] = set()
    for h in hits:
        t_terms = content_terms(h.chunk.title, drop_generic=False)
        if t_terms and len(t_terms & q_terms) / len(t_terms) >= min_title_coverage:
            targeted.add(h.chunk.doc_id)
            title_terms |= t_terms
    return targeted, title_terms


@dataclass
class ContextSelection:
    selected: list[RetrievedChunk]
    conflicts: list[PolicyConflict] = field(default_factory=list)
    excluded_superseded: list[str] = field(default_factory=list)
    truncated: int = 0
    targeted_doc_ids: list[str] = field(default_factory=list)


def _topic_key(title: str) -> str:
    t = title.lower()
    t = re.sub(r"\(.*?\)|\bv\d+(\.\d+)*\b|\b(superseded|draft|legacy|updated|revised)\b", " ", t)
    return " ".join(re.findall(r"[a-z0-9]+", t))


def _version_tuple(version: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", version)
    return tuple(int(n) for n in nums) if nums else (0,)


def select_context(
    hits: list[RetrievedChunk],
    max_chunks: int = 4,
    max_chars: int = 4000,
    max_chunks_per_doc: int = 2,
    targeted_doc_ids: set[str] | None = None,
    focus_terms: set[str] | None = None,
) -> ContextSelection:
    """Pick the context passed to the generator.

    * When different documents cover the same policy topic (same normalized title) with
      different versions, the newest (effective_date, then version) wins and older ones are
      excluded and reported, so the model is never asked to reconcile outdated rules.
    * If the question explicitly names documents (``targeted_doc_ids``), only those documents
      are used, so look-alike SOPs with different thresholds cannot leak into the answer.
    * At most ``max_chunks_per_doc`` chunks per document, ``max_chunks`` overall, and
      ``max_chars`` total characters (keeps prompts within small local-model context windows).
    """
    if targeted_doc_ids:
        focused = [h for h in hits if h.chunk.doc_id in targeted_doc_ids]
        if focused:
            hits = focused
            if focus_terms:
                # Within named documents, prefer the sections that answer the rest of the
                # question (stable sort keeps retrieval order for ties).
                hits = sorted(
                    hits,
                    key=lambda h: -len(
                        focus_terms & content_terms(f"{h.chunk.section} {h.chunk.text}")
                    ),
                )
            # Named documents may contribute all their relevant sections (budget permitting).
            max_chunks_per_doc = max(
                max_chunks_per_doc, -(-max_chunks // max(1, len(targeted_doc_ids)))
            )
    by_topic: dict[str, dict[str, RetrievedChunk]] = {}
    for h in hits:
        by_topic.setdefault(_topic_key(h.chunk.title), {}).setdefault(h.chunk.doc_id, h)

    conflicts: list[PolicyConflict] = []
    superseded_docs: set[str] = set()
    for topic, docs in by_topic.items():
        if len(docs) < 2:
            continue
        ordered = sorted(
            docs.values(),
            key=lambda h: (h.chunk.effective_date or "", _version_tuple(h.chunk.version)),
            reverse=True,
        )
        current = ordered[0].chunk
        olds = [h.chunk for h in ordered[1:]]
        superseded_docs.update(c.doc_id for c in olds)
        conflicts.append(
            PolicyConflict(
                topic=topic,
                current_doc_id=current.doc_id,
                current_version=current.version,
                superseded=[
                    {"doc_id": c.doc_id, "version": c.version, "effective_date": c.effective_date}
                    for c in olds
                ],
            )
        )

    selected: list[RetrievedChunk] = []
    per_doc: dict[str, int] = {}
    chars = 0
    truncated = 0
    excluded: list[str] = []
    for h in hits:
        if h.chunk.doc_id in superseded_docs:
            excluded.append(h.chunk.chunk_id)
            continue
        if per_doc.get(h.chunk.doc_id, 0) >= max_chunks_per_doc or len(selected) >= max_chunks:
            truncated += 1
            continue
        if selected and chars + len(h.chunk.text) > max_chars:
            truncated += 1
            continue
        per_doc[h.chunk.doc_id] = per_doc.get(h.chunk.doc_id, 0) + 1
        chars += len(h.chunk.text)
        selected.append(h)
    return ContextSelection(
        selected, conflicts, excluded, truncated, sorted(targeted_doc_ids or set())
    )
