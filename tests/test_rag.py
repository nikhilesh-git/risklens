"""Tests for chunking strategies, RBAC filtering, grounding prompts, and RAG eval gate."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from risklens.rag.chunker import build_chunks
from risklens.rag.evaluate import enforce_rag_gate, run_rag_evaluation
from risklens.rag.prompts import generate_grounded_answer
from risklens.rag.retriever import HybridPolicyRetriever


def test_chunking_strategies_and_rbac_isolation(small_dataset_dir: Path) -> None:
    policies = pd.read_parquet(small_dataset_dir / "policy_documents.parquet")
    fixed_chunks = build_chunks(policies, strategy="fixed_overlap")
    sec_chunks = build_chunks(policies, strategy="section_aware")

    assert len(fixed_chunks) > len(policies)
    assert len(sec_chunks) >= len(policies) * 3

    retriever = HybridPolicyRetriever(sec_chunks, prefer_pretrained=True, local_files_only=True)

    # Collections agent MUST NOT retrieve fraud_investigation_only docs
    coll_hits = retriever.retrieve(
        "connected component fraud ring containment SOP hold code FRD",
        role="collections_agent",
        top_k=5,
        mode="hybrid",
    )
    assert all(h.chunk.access_level != "fraud_investigation_only" for h in coll_hits)

    # Fraud investigator CAN retrieve them
    fraud_hits = retriever.retrieve(
        "connected component fraud ring containment SOP hold code FRD",
        role="fraud_investigator",
        top_k=5,
        mode="hybrid",
    )
    assert any(h.chunk.access_level == "fraud_investigation_only" for h in fraud_hits)

    # Grounding prompt emits citations when chunks exist and 'Not found' when empty
    ans_ok = generate_grounded_answer(
        "What is the hold code?", fraud_hits, role="fraud_investigator"
    )
    assert len(ans_ok["citations"]) >= 1
    assert "[" in ans_ok["answer"]

    ans_empty = generate_grounded_answer("What is the hold code?", [], role="public_internal")
    assert ans_empty["answer"] == "Not found in authorized policy context."


def test_rag_offline_eval_and_regression_gate(small_dataset_dir: Path, tmp_path: Path) -> None:
    art_dir = tmp_path / "art"
    report = run_rag_evaluation(
        processed_dir=small_dataset_dir,
        artifact_dir=art_dir,
        min_hybrid_recall5=0.80,
    )
    assert report["eval_question_count"] >= 80
    assert report["gate_passed"] is True
    assert len(report["benchmarks"]) == 6
    assert (art_dir / "rag" / "eval_set.jsonl").exists()
    assert (art_dir / "rag" / "rag_eval_report.md").exists()

    # Verify the regression gate actually fails when threshold exceeds achieved recall
    with pytest.raises(RuntimeError, match="RAG regression gate failed"):
        enforce_rag_gate(report, min_hybrid_recall5=1.01)
