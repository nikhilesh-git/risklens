"""Lightweight, dependency-free text helpers shared by generation, grounding, and evaluation."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable

STOPWORDS: frozenset[str] = frozenset(
    """a an the and or but if then else of to in on for from by with without at as is are was
    were be been being do does did what which who whom whose when where why how this that these
    those it its it's i me my we our you your they them their he she his her can could should
    would will shall may might must not no yes any all each per than so such into about over
    under up down out there here also only just more most less least very same other some
    tell explain describe give list please according under within apply applies applied
    required require requires many much make made get gets need needs needed happen happens
    allowed allow let lets know want often long kind type types our us one ones there's
    is's whats what's does doesn't do don't compare compared comparison versus vs between
    difference differences""".split()
)

# Domain-generic words that appear in nearly every SOP; they carry no evidence that a
# specific question is answerable, so they are excluded from coverage/support scoring.
GENERIC_TERMS: frozenset[str] = frozenset(
    {"polic", "proce", "sop", "rules", "rule", "stand", "opera", "docum", "guide", "detai"}
)

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_NUMBER = re.compile(r"(?<![a-z0-9])\d+(?:[.,]\d+)?")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
STEM_LEN = 5


def stem(token: str) -> str:
    """Truncation stemming (first 5 chars); robust and transparent for short policy text."""
    return token if token.isdigit() else token[:STEM_LEN]


def content_terms(text: str, drop_generic: bool = True) -> set[str]:
    """Stemmed non-stopword terms (numbers kept verbatim)."""
    terms: set[str] = set()
    for tok in _TOKEN.findall(text.lower()):
        for part in re.split(r"[-_]", tok):
            if not part or part in STOPWORDS or (len(part) < 3 and not part.isdigit()):
                continue
            st = stem(part)
            if drop_generic and st in GENERIC_TERMS:
                continue
            terms.add(st)
    return terms


def extract_numbers(text: str) -> set[str]:
    """Numeric literals in text, normalized (thousand separators removed, '30.0' -> '30')."""
    out: set[str] = set()
    for raw in _NUMBER.findall(text.lower()):
        val = raw.replace(",", "")
        if "." in val:
            val = val.rstrip("0").rstrip(".")
        out.add(val.lstrip("0") or "0")
    return out


def split_sentences(text: str) -> list[str]:
    """Split policy text into sentences, dropping markdown headers and metadata lines."""
    sentences: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.lower().startswith("metadata:"):
            continue
        if re.match(r"^DOC_\d+:", line):
            continue
        sentences.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return sentences


class IdfTable:
    """Inverse document frequency over stemmed terms; unseen terms receive maximum weight."""

    def __init__(self, documents: Iterable[str]) -> None:
        docs = [content_terms(d) for d in documents]
        self.n_docs = max(1, len(docs))
        df: dict[str, int] = {}
        for terms in docs:
            for t in terms:
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log((self.n_docs + 1) / (c + 1)) + 1.0 for t, c in df.items()}
        self.max_idf = math.log(self.n_docs + 1) + 1.0

    def idf(self, term: str) -> float:
        return self._idf.get(term, self.max_idf)

    def weighted_coverage(
        self,
        query_terms: set[str],
        text_terms: set[str],
        synonyms: dict[str, set[str]] | None = None,
        half_weight_terms: set[str] | None = None,
    ) -> float:
        """IDF-weighted fraction of query terms present in text (0..1).

        ``synonyms`` maps a query term to glossary-expansion stems that also count as a match.
        Matches on ``half_weight_terms`` (e.g. words that only echo the document title) count 0.5.
        """
        if not query_terms:
            return 0.0
        syn = synonyms or {}
        half = half_weight_terms or set()
        total = sum(self.idf(t) for t in query_terms)
        hit = 0.0
        for t in query_terms:
            matched = {t} & text_terms or syn.get(t, set()) & text_terms
            if matched:
                hit += self.idf(t) * (0.5 if matched <= half else 1.0)
        return hit / total if total > 0 else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """SQuAD-style token F1 over stemmed content terms."""
    p = content_terms(prediction, drop_generic=False)
    r = content_terms(reference, drop_generic=False)
    if not p or not r:
        return 0.0
    common = len(p & r)
    if common == 0:
        return 0.0
    precision = common / len(p)
    recall = common / len(r)
    return 2 * precision * recall / (precision + recall)
