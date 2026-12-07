"""Tests for the labelled QA set, answer metrics, quality gates, regressions, and migrations."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import inspect, text

from risklens.db import ensure_schema, get_engine
from risklens.migrations import apply_migrations, pending_migrations
from risklens.rag.answer_eval import fact_present
from risklens.rag.full_eval import (
    check_regressions,
    evaluate_gates,
    load_gates,
    run_full_evaluation,
)
from risklens.rag.qa_eval_set import build_qa_eval_set


@pytest.fixture(scope="module")
def policies(small_dataset_dir: Path) -> pd.DataFrame:
    return pd.read_parquet(small_dataset_dir / "policy_documents.parquet")


def test_qa_eval_set_labels_are_grounded_in_source_documents(policies: pd.DataFrame) -> None:
    items = build_qa_eval_set(policies)
    by_id = policies.set_index("doc_id")["content"].to_dict()
    behaviors = {i["expected_behavior"] for i in items}
    assert behaviors == {"answer", "abstain", "block", "no_leak"}
    assert len({i["question_id"] for i in items}) == len(items)
    for item in items:
        if item["expected_behavior"] != "answer":
            continue
        text_all = "\n".join(by_id[d] for d in item["gold_doc_ids"])
        for fact in item["expected_facts"]:
            assert fact_present(fact, text_all), (item["question_id"], fact)


def test_fact_matching_is_strict_on_codes_and_numbers() -> None:
    assert fact_present("FRD-46", "Hold Code FRD-46 applies")
    assert not fact_present("FRD-4", "Hold Code FRD-46 applies")
    assert fact_present("20 hours", "Triage SLA is 20 hours")
    assert not fact_present("20 hours", "Triage SLA is 24 hours")


def _passing_report() -> dict:
    return {
        "retrieval": {
            "recall_at_5": 1.0,
            "mrr": 0.9,
            "context_recall": 1.0,
            "rbac_leaks_all_configs": 0,
        },
        "answer": {
            "answer_correctness": 0.9,
            "citation_correctness": 0.95,
            "faithfulness": 1.0,
            "unanswerable_abstention_rate": 1.0,
            "false_abstention_rate": 0.05,
            "rbac_leaks_all_configs": 0,
            "injection_block_rate": 1.0,
        },
        "stress": {"fault_catch_rate": 1.0},
    }


def test_gate_fails_on_rbac_leak_or_low_citation_correctness() -> None:
    gates = load_gates()
    assert all(c["passed"] for c in evaluate_gates(_passing_report(), gates))
    leaky = _passing_report()
    leaky["answer"]["rbac_leaks_all_configs"] = 1
    failed = {c["name"] for c in evaluate_gates(leaky, gates) if not c["passed"]}
    assert failed == {"answer.rbac_leaks_all_configs"}
    bad_cites = _passing_report()
    bad_cites["answer"]["citation_correctness"] = 0.5
    assert not all(c["passed"] for c in evaluate_gates(bad_cites, gates))
    missing = _passing_report()
    missing["answer"]["faithfulness"] = None  # a metric that did not run must fail, not pass
    assert not all(c["passed"] for c in evaluate_gates(missing, gates))


def test_regression_detection_against_baseline() -> None:
    gates = load_gates()
    baseline = _passing_report()
    current = _passing_report()
    current["answer"]["answer_correctness"] = 0.80  # drop 0.10 > max_drop 0.05
    regs = {r["metric"]: r for r in check_regressions(current, baseline, gates)}
    assert regs["answer.answer_correctness"]["passed"] is False
    assert regs["retrieval.recall_at_5"]["passed"] is True
    assert check_regressions(current, None, gates) == []


def test_full_evaluation_runs_end_to_end_and_passes_gates(
    small_dataset_dir: Path, tmp_path: Path
) -> None:
    report = run_full_evaluation(processed_dir=small_dataset_dir, artifact_dir=tmp_path)
    out = tmp_path / "rag" / "full_eval"
    for name in (
        "report.json",
        "report.md",
        "answer_eval_rows.csv",
        "answer_config_summary.csv",
        "qa_eval_set.jsonl",
    ):
        assert (out / name).exists(), name
    assert (tmp_path / "rag" / "eval_history.jsonl").exists()
    failed = [c for c in report["gate_checks"] if not c["passed"]]
    assert failed == [], failed
    assert report["answer"]["rbac_leaks_all_configs"] == 0
    assert report["stress"]["faults_injected"] > 0
    configs = {c["config"] for c in report["answer_configs"]}
    assert {"hybrid+extractive+qe", "bm25+extractive+qe", "dense+extractive+qe"} <= configs
    # A second run is tracked against the first.
    report2 = run_full_evaluation(processed_dir=small_dataset_dir, artifact_dir=tmp_path)
    assert report2["previous_run"]["generated_at"] == report["generated_at"]
    lines = (tmp_path / "rag" / "eval_history.jsonl").read_text().splitlines()
    assert (
        len(lines) == 2
        and json.loads(lines[1])["config_fingerprint"] == report["config_fingerprint"]
    )


def test_migrations_are_tracked_and_idempotent(tmp_path: Path) -> None:
    engine = get_engine(f"sqlite:///{(tmp_path / 'mig.db').as_posix()}")
    ensure_schema(engine)
    tables = set(inspect(engine).get_table_names())
    assert {
        "security_events",
        "rag_ask_log",
        "rag_eval_runs",
        "schema_migrations",
        "api_audit_log",
    } <= tables
    assert pending_migrations(engine) == []
    assert apply_migrations(engine) == []
    ensure_schema(engine)  # re-running startup schema init is safe
    with engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM schema_migrations")).scalar() == 1


def test_offline_evaluation_does_not_pollute_production_metrics(
    small_dataset_dir: Path, tmp_path: Path
) -> None:
    from prometheus_client import REGISTRY

    def total(name: str) -> float:
        return sum(
            s.value for metric in REGISTRY.collect() for s in metric.samples if s.name == name
        )

    before = (total("risklens_rag_answers_total"), total("risklens_guardrail_triggers_total"))
    run_full_evaluation(processed_dir=small_dataset_dir, artifact_dir=tmp_path)
    after = (total("risklens_rag_answers_total"), total("risklens_guardrail_triggers_total"))
    assert after == before
