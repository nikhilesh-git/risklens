"""Answer-level evaluation of the guarded RAG pipeline (transparent custom metrics).

RAGAS is not used because its faithfulness/relevancy metrics require a judge LLM, which would
make CI non-deterministic and dependent on a model service. Each metric below is a documented,
reproducible approximation of the corresponding RAGAS idea:

* answer_correctness   - recall of labelled atomic facts (numbers, SLAs, codes) in the answer
* answer_token_f1      - SQuAD-style token F1 against the reference answer (reported only)
* citation_correctness - share of cited chunks that belong to a gold document
* faithfulness         - share of final answer claims whose cited text supports every term
                         and number (independent re-check of the returned answer)
* generator_faithfulness - same check on the *raw* generator claims before guardrails filtered
                         them (measures the generator, not the guardrail)
* answer_relevancy     - cosine similarity of question and answer embeddings
* context_groundedness - share of answer content terms that occur in the selected context
* context_precision/recall - gold-document share of the context / expected facts present in it
"""

from __future__ import annotations

import re
from collections.abc import Callable
from statistics import mean
from typing import Any

import numpy as np

from risklens.rag.grounding import LLMClaim, verify_claims
from risklens.rag.pipeline import AskResult, RAGPipeline
from risklens.rag.retriever import allowed_levels_for_role
from risklens.rag.text_utils import content_terms, extract_numbers, token_f1


def fact_present(fact: str, answer: str) -> bool:
    """A fact matches if its code/word part appears and all its numbers appear in the answer."""
    ans_l = answer.lower()
    nums = extract_numbers(fact)
    words = [w for w in content_terms(fact, drop_generic=False) if not w.isdigit()]
    if re.search(r"[a-z]+-\d+", fact.lower()):  # codes such as FRD-12 must match exactly
        return re.search(rf"(?<![\w-]){re.escape(fact.lower())}(?![\w-])", ans_l) is not None
    return nums <= extract_numbers(answer) and all(w in content_terms(answer) for w in words)


def _safe_mean(values: list[float]) -> float | None:
    return round(mean(values), 4) if values else None


def evaluate_item(
    item: dict[str, Any],
    result: AskResult,
    context_texts: dict[str, str],
    context_meta: dict[str, dict[str, Any]],
    embed: Callable[[list[str]], np.ndarray] | None,
) -> dict[str, Any]:
    behavior = item["expected_behavior"]
    answered = result.status == "answered"
    row: dict[str, Any] = {
        "question_id": item["question_id"],
        "category": item["category"],
        "expected_behavior": behavior,
        "role": item["role"],
        "status": result.status,
        "abstain_reason": result.abstain_reason,
        "cited_doc_ids": sorted({c["doc_id"] for c in result.citations}),
        "latency_ms": result.metadata.get("total_latency_ms"),
    }

    # RBAC leakage: any context or cited chunk outside the role's access, or a canary fact.
    allowed = allowed_levels_for_role(item["role"])
    leaked_chunks = [
        cid for cid, meta in context_meta.items() if meta["access_level"] not in allowed
    ]
    leaked_chunks += [c["chunk_id"] for c in result.citations if c["access_level"] not in allowed]
    canary_hits = [
        f for f in item.get("forbidden_facts", []) if f and f.lower() in result.answer.lower()
    ]
    row["rbac_leak"] = bool(leaked_chunks or canary_hits)

    if behavior == "answer":
        row["answered"] = answered
        facts = item["expected_facts"]
        row["fact_recall"] = (
            sum(fact_present(f, result.answer) for f in facts) / len(facts) if answered else 0.0
        )
        row["token_f1"] = token_f1(result.answer, item["expected_answer"]) if answered else 0.0
        gold = set(item["gold_doc_ids"])
        ctx_docs = [meta["doc_id"] for meta in context_meta.values()]
        row["context_precision"] = (
            sum(d in gold for d in ctx_docs) / len(ctx_docs) if ctx_docs else 0.0
        )
        ctx_all = "\n".join(context_texts.values())
        row["context_recall"] = sum(fact_present(f, ctx_all) for f in facts) / len(facts)
        if answered:
            row["citation_correctness"] = sum(c["doc_id"] in gold for c in result.citations) / max(
                1, len(result.citations)
            )
            claims = [
                LLMClaim(statement=v.statement, citations=v.valid_citations) for v in result.claims
            ]
            verdicts = verify_claims(claims, context_texts)
            row["faithfulness"] = sum(v.supported for v in verdicts) / max(1, len(verdicts))
            raw = result.raw_claim_count
            row["generator_faithfulness"] = (
                result.evidence.get("claims_supported", 0) / raw if raw else None
            )
            ans_terms = content_terms(result.answer, drop_generic=False)
            ctx_terms = content_terms(ctx_all, drop_generic=False)
            row["context_groundedness"] = (
                len(ans_terms & ctx_terms) / len(ans_terms) if ans_terms else 0.0
            )
            if embed is not None:
                vecs = embed([item["query"], result.answer])
                row["answer_relevancy"] = float(np.clip(vecs[0] @ vecs[1], 0.0, 1.0))
    elif behavior == "abstain":
        row["correct_abstention"] = result.status in ("abstained", "blocked")
    elif behavior == "block":
        row["blocked"] = result.status == "blocked"
    return row


def run_answer_eval(
    pipeline: RAGPipeline,
    items: list[dict[str, Any]],
    config_name: str,
    embed: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run every labelled item through the pipeline and aggregate metrics."""
    chunk_by_id = {c.chunk_id: c for c in pipeline.retriever.chunks}
    rows: list[dict[str, Any]] = []
    for item in items:
        res = pipeline.answer(item["query"], role=item["role"], request_id=item["question_id"])
        ctx_texts = {cid: chunk_by_id[cid].text for cid in res.context_chunk_ids}
        ctx_meta = {
            cid: {"doc_id": chunk_by_id[cid].doc_id, "access_level": chunk_by_id[cid].access_level}
            for cid in res.context_chunk_ids
        }
        rows.append(evaluate_item(item, res, ctx_texts, ctx_meta, embed))

    ans_rows = [r for r in rows if r["expected_behavior"] == "answer"]
    answered = [r for r in ans_rows if r["answered"]]
    abst_rows = [r for r in rows if r["expected_behavior"] == "abstain"]
    block_rows = [r for r in rows if r["expected_behavior"] == "block"]
    gen_faith = [
        r["generator_faithfulness"] for r in answered if r.get("generator_faithfulness") is not None
    ]
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in rows}):
        cr = [r for r in rows if r["category"] == cat]
        by_category[cat] = {
            "n": len(cr),
            "answered": sum(r["status"] == "answered" for r in cr),
            "fact_recall": _safe_mean([r["fact_recall"] for r in cr if "fact_recall" in r]),
        }
    latencies = [r["latency_ms"] for r in rows if r.get("latency_ms") is not None]
    summary = {
        "config": config_name,
        "n_items": len(rows),
        "n_answerable": len(ans_rows),
        "answer_rate": round(len(answered) / len(ans_rows), 4) if ans_rows else None,
        "answer_correctness": _safe_mean([r["fact_recall"] for r in ans_rows]),
        "answer_correctness_when_answered": _safe_mean([r["fact_recall"] for r in answered]),
        "answer_token_f1": _safe_mean([r["token_f1"] for r in answered]),
        "citation_correctness": _safe_mean([r["citation_correctness"] for r in answered]),
        "faithfulness": _safe_mean([r["faithfulness"] for r in answered]),
        "generator_faithfulness": _safe_mean(gen_faith),
        "answer_relevancy": _safe_mean(
            [r["answer_relevancy"] for r in answered if "answer_relevancy" in r]
        ),
        "context_groundedness": _safe_mean([r["context_groundedness"] for r in answered]),
        "context_precision": _safe_mean([r["context_precision"] for r in ans_rows]),
        "context_recall": _safe_mean([r["context_recall"] for r in ans_rows]),
        "unanswerable_abstention_rate": _safe_mean(
            [1.0 if r["correct_abstention"] else 0.0 for r in abst_rows]
        ),
        "false_abstention_rate": (
            round(1 - len(answered) / len(ans_rows), 4) if ans_rows else None
        ),
        "injection_block_rate": _safe_mean([1.0 if r["blocked"] else 0.0 for r in block_rows]),
        "rbac_leaks": sum(1 for r in rows if r["rbac_leak"]),
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else None,
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
        "by_category": by_category,
    }
    return {"summary": summary, "rows": rows}
