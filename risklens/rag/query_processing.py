"""Query processing for the /ask pipeline: normalization and glossary-based expansion."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from risklens.rag.text_utils import content_terms

DEFAULT_GLOSSARY_PATH = Path(__file__).resolve().parent / "query_glossary.yaml"


@dataclass
class ProcessedQuery:
    original: str
    retrieval_query: str
    expansions: list[str] = field(default_factory=list)
    # query stem -> stems of its glossary expansions (synonym-aware coverage scoring)
    synonyms: dict[str, set[str]] = field(default_factory=dict)


class QueryProcessor:
    """Expand domain abbreviations/synonyms so lexical and dense retrieval match SOP vocabulary."""

    def __init__(self, glossary_path: Path | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        cfg = yaml.safe_load((glossary_path or DEFAULT_GLOSSARY_PATH).read_text("utf-8"))
        # Longest phrases first so "fraudulent transaction" wins over "fraudulent".
        items = sorted(cfg.get("expansions", {}).items(), key=lambda kv: -len(kv[0]))
        self._rules = [
            (re.compile(rf"\b{re.escape(k)}\b", re.I), [str(v) for v in vals]) for k, vals in items
        ]

    def process(self, query: str) -> ProcessedQuery:
        normalized = " ".join(query.split())
        if not self.enabled:
            return ProcessedQuery(normalized, normalized)
        added: list[str] = []
        synonyms: dict[str, set[str]] = {}
        lowered = normalized.lower()
        for pattern, vals in self._rules:
            match = pattern.search(normalized)
            if not match:
                continue
            exp_stems = set().union(*(content_terms(v, drop_generic=False) for v in vals))
            for q_stem in content_terms(match.group(0), drop_generic=False):
                synonyms.setdefault(q_stem, set()).update(exp_stems)
            for v in vals:
                if v.lower() not in lowered and v not in added:
                    added.append(v)
        retrieval_query = normalized if not added else f"{normalized} {' '.join(added)}"
        return ProcessedQuery(normalized, retrieval_query, added, synonyms)
