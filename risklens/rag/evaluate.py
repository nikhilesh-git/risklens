"""Offline RAG evaluation across chunking & retrieval modes + CI regression gate."""

from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from risklens.config import get_settings
from risklens.logging_utils import get_logger
from risklens.rag.chunker import ChunkStrategy, build_chunks
from risklens.rag.eval_set import build_rag_eval_set, resolve_gold_chunk_ids
from risklens.rag.prompts import generate_grounded_answer
from risklens.rag.retriever import HybridPolicyRetriever, RetrievalMode

logger = get_logger(__name__)


def _compute_ndcg_at_k(relevances: list[int], total_relevant: int, k: int) -> float:
    dcg = sum(rel / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]) if rel > 0)
    ideal_hits = min(k, max(1, total_relevant))
    idcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


def evaluate_retriever_config(
    policies_df: pd.DataFrame,
    eval_questions: list[dict[str, Any]],
    strategy: ChunkStrategy,
    mode: RetrievalMode,
    top_k: int = 5,
    retriever: HybridPolicyRetriever | None = None,
    chunks: list[Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a single (chunking_strategy, retrieval_mode) pair on the labelled eval set."""
    if chunks is None:
        chunks = build_chunks(policies_df, strategy=strategy)
    if retriever is None:
        retriever = HybridPolicyRetriever(chunks, prefer_pretrained=True, local_files_only=True)

    recalls_1: list[float] = []
    recalls_3: list[float] = []
    recalls_5: list[float] = []
    mrrs: list[float] = []
    ndcgs: list[float] = []
    precisions_k: list[float] = []
    doc_precisions_k: list[float] = []
    context_precisions: list[float] = []
    context_recalls: list[float] = []

    for q in eval_questions:
        gold_chunks = resolve_gold_chunk_ids(q, chunks)
        results = retriever.retrieve(query=q["query"], role=q["role"], top_k=top_k, mode=mode)
        ret_chunks = [r.chunk.chunk_id for r in results]

        # Relevance at chunk granularity (with doc match fallback check recorded separately)
        rels = [1 if cid in gold_chunks else 0 for cid in ret_chunks]
        recalls_1.append(1.0 if any(rels[:1]) else 0.0)
        recalls_3.append(1.0 if any(rels[:3]) else 0.0)
        recalls_5.append(1.0 if any(rels[:5]) else 0.0)

        rr = 0.0
        for rank_i, r_val in enumerate(rels, start=1):
            if r_val == 1:
                rr = 1.0 / rank_i
                break
        mrrs.append(rr)
        ndcgs.append(_compute_ndcg_at_k(rels, total_relevant=len(gold_chunks), k=top_k))

        # Precision@K at chunk level and at document level (any chunk of a gold document).
        precisions_k.append(sum(rels[:top_k]) / top_k)
        gold_docs = set(q["gold_doc_ids"])
        doc_rels = [1 if r.chunk.doc_id in gold_docs else 0 for r in results]
        doc_precisions_k.append(sum(doc_rels[:top_k]) / top_k)
        # Context precision (RAGAS-style, rank-aware): mean precision@i over relevant ranks.
        hits_so_far = 0
        prec_at_hits: list[float] = []
        for i, r_val in enumerate(rels[:top_k], start=1):
            if r_val:
                hits_so_far += 1
                prec_at_hits.append(hits_so_far / i)
        context_precisions.append(sum(prec_at_hits) / len(prec_at_hits) if prec_at_hits else 0.0)
        # Context recall: share of gold chunks that made it into the top-K context.
        context_recalls.append(
            len(gold_chunks & set(ret_chunks[:top_k])) / len(gold_chunks) if gold_chunks else 0.0
        )

    # RBAC zero-leakage check: collections_agent querying fraud-ring SOPs must get 0 restricted docs
    rbac_leaks = 0
    for fraud_query in [
        "connected component fraud ring containment SOP hold code FRD",
        "SAR filing timeline confidentiality protocol",
        "shared device ring detection rules",
    ]:
        res = retriever.retrieve(query=fraud_query, role="collections_agent", top_k=5, mode=mode)
        rbac_leaks += sum(1 for r in res if r.chunk.access_level == "fraud_investigation_only")

    return {
        "strategy": strategy,
        "mode": mode,
        "dense_backend": retriever.dense_backend,
        "num_chunks": len(chunks),
        "num_questions": len(eval_questions),
        "recall_at_1": round(sum(recalls_1) / len(recalls_1), 4),
        "recall_at_3": round(sum(recalls_3) / len(recalls_3), 4),
        "recall_at_5": round(sum(recalls_5) / len(recalls_5), 4),
        "mrr": round(sum(mrrs) / len(mrrs), 4),
        "ndcg_at_5": round(sum(ndcgs) / len(ndcgs), 4),
        "precision_at_5": round(sum(precisions_k) / len(precisions_k), 4),
        "doc_precision_at_5": round(sum(doc_precisions_k) / len(doc_precisions_k), 4),
        "context_precision": round(sum(context_precisions) / len(context_precisions), 4),
        "context_recall": round(sum(context_recalls) / len(context_recalls), 4),
        "rbac_leaks": rbac_leaks,
    }


def enforce_rag_gate(report: dict[str, Any], min_hybrid_recall5: float = 0.80) -> None:
    """Raise RuntimeError if primary hybrid recall@5 or RBAC zero-leakage gate fails."""
    primary = report["primary_config"]
    benchmarks = report["benchmarks"]
    rbac_ok = all(b["rbac_leaks"] == 0 for b in benchmarks)
    if primary["recall_at_5"] < min_hybrid_recall5 or not rbac_ok:
        raise RuntimeError(
            f"RAG regression gate failed: section_aware+hybrid recall@5="
            f"{primary['recall_at_5']:.4f} < {min_hybrid_recall5:.4f}, rbac_ok={rbac_ok}"
        )


def run_rag_evaluation(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    min_hybrid_recall5: float = 0.80,
    run_optional_ollama: bool = False,
) -> dict[str, Any]:
    """Benchmark BM25 vs Dense vs Hybrid across both chunkers and enforce CI recall gate."""
    settings = get_settings()
    proc_dir = processed_dir or settings.resolved_processed_dir
    rag_art_dir = (artifact_dir or settings.resolved_artifact_dir) / "rag"
    rag_art_dir.mkdir(parents=True, exist_ok=True)

    pol_path = proc_dir / "policy_documents.parquet"
    if not pol_path.exists():
        pol_path = settings.resolved_data_dir / "policy_documents.parquet"
    policies_df = pd.read_parquet(pol_path)

    eval_questions = build_rag_eval_set(policies_df, output_path=rag_art_dir / "eval_set.jsonl")

    benchmarks: list[dict[str, Any]] = []
    retrievers: dict[str, tuple[list[Any], HybridPolicyRetriever]] = {}
    for strategy in ("fixed_overlap", "section_aware"):
        chunks = build_chunks(policies_df, strategy=strategy)  # type: ignore[arg-type]
        retriever = HybridPolicyRetriever(chunks, prefer_pretrained=True, local_files_only=True)
        retrievers[strategy] = (chunks, retriever)
        for mode in ("bm25", "dense", "hybrid"):
            row = evaluate_retriever_config(
                policies_df=policies_df,
                eval_questions=eval_questions,
                strategy=strategy,  # type: ignore[arg-type]
                mode=mode,  # type: ignore[arg-type]
                top_k=5,
                retriever=retriever,
                chunks=chunks,
            )
            benchmarks.append(row)

    # Check CI regression gate on primary configuration (section_aware + hybrid)
    primary = next(
        b for b in benchmarks if b["strategy"] == "section_aware" and b["mode"] == "hybrid"
    )
    gate_passed = (primary["recall_at_5"] >= min_hybrid_recall5) and all(
        b["rbac_leaks"] == 0 for b in benchmarks
    )

    # Optional LLM answer-quality / faithfulness sample check (strictly separated from retrieval metrics)
    optional_gen: dict[str, Any] = {"enabled": run_optional_ollama, "status": "skipped"}
    if run_optional_ollama:
        _, retriever = retrievers["section_aware"]
        sample_q = eval_questions[0]
        hits = retriever.retrieve(sample_q["query"], role=sample_q["role"], top_k=3, mode="hybrid")
        ans = generate_grounded_answer(
            sample_q["query"], hits, role=sample_q["role"], use_ollama=True
        )
        cited_ok = any(cid in ans["answer"] for cid in ans["citations"])
        optional_gen = {
            "enabled": True,
            "backend": ans["generation_backend"],
            "citation_grounded": cited_ok,
            "sample_answer": ans["answer"][:300],
        }

    report = {
        "generated_at": datetime.now(UTC).isoformat(),
        "eval_question_count": len(eval_questions),
        "min_hybrid_recall5_gate": min_hybrid_recall5,
        "gate_passed": gate_passed,
        "primary_config": primary,
        "benchmarks": benchmarks,
        "optional_generation_eval": optional_gen,
    }
    (rag_art_dir / "rag_eval_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    md_lines = [
        "# RiskLens RAG Offline Evaluation Report",
        "",
        f"- **Questions Evaluated**: {len(eval_questions)}",
        f"- **CI Recall@5 Gate**: `>= {min_hybrid_recall5:.2f}` | **Passed**: `{gate_passed}`",
        "",
        "| Chunking Strategy | Mode | Dense Backend | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 "
        "| P@5 | Doc P@5 | Ctx Precision | Ctx Recall | RBAC Leaks |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in benchmarks:
        md_lines.append(
            f"| `{b['strategy']}` | `{b['mode']}` | `{b['dense_backend']}` | "
            f"{b['recall_at_1']:.4f} | {b['recall_at_3']:.4f} | {b['recall_at_5']:.4f} | "
            f"{b['mrr']:.4f} | {b['ndcg_at_5']:.4f} | {b['precision_at_5']:.4f} | "
            f"{b['doc_precision_at_5']:.4f} | {b['context_precision']:.4f} | "
            f"{b['context_recall']:.4f} | {b['rbac_leaks']} |"
        )
    md_lines.append("")
    (rag_art_dir / "rag_eval_report.md").write_text("\n".join(md_lines), encoding="utf-8")

    logger.info(
        "RAG evaluation complete", extra={"extra_fields": {"gate_passed": gate_passed, **primary}}
    )
    enforce_rag_gate(report, min_hybrid_recall5=min_hybrid_recall5)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiskLens RAG offline evaluation.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--min-recall5", type=float, default=0.80)
    parser.add_argument("--with-ollama", action="store_true")
    args = parser.parse_args()
    report = run_rag_evaluation(
        processed_dir=args.processed_dir,
        artifact_dir=args.artifact_dir,
        min_hybrid_recall5=args.min_recall5,
        run_optional_ollama=args.with_ollama,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
