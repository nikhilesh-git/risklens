"""Full RAG evaluation: retrieval benchmark + answer evaluation + guardrail stress + CI gate.

Usage:
    python -m risklens.rag.full_eval                 # run, write reports, enforce gates
    python -m risklens.rag.full_eval --with-ollama   # also evaluate a live local Ollama model
    python -m risklens.rag.full_eval --publish-docs  # copy report to docs/evaluation/
    python -m risklens.rag.full_eval --update-baseline  # accept current metrics as baseline

Every number written by this module comes from executing the pipeline in this run.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from risklens.config import get_settings
from risklens.llm.extractive import ExtractiveProvider
from risklens.llm.factory import build_provider
from risklens.llm.testing import FaultInjectionProvider
from risklens.logging_utils import get_logger
from risklens.monitoring import metrics as m
from risklens.rag.answer_eval import run_answer_eval
from risklens.rag.chunker import build_chunks
from risklens.rag.eval_set import build_rag_eval_set
from risklens.rag.evaluate import run_rag_evaluation
from risklens.rag.pipeline import PipelineConfig, RAGPipeline
from risklens.rag.qa_eval_set import build_qa_eval_set
from risklens.rag.retriever import HybridPolicyRetriever

logger = get_logger(__name__)

GATES_PATH = Path(__file__).resolve().parent / "quality_gates.yaml"
PRIMARY_CONFIG = "hybrid+extractive+qe"


def load_gates(path: Path | None = None) -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load((path or GATES_PATH).read_text("utf-8"))
    return loaded


def load_policies(processed_dir: Path | None = None) -> tuple[pd.DataFrame, str]:
    settings = get_settings()
    for d in (processed_dir or settings.resolved_processed_dir, settings.resolved_data_dir):
        p = d / "policy_documents.parquet"
        if p.exists():
            return pd.read_parquet(p), str(p)
    from data.generate_synthetic import _generate_policies

    return _generate_policies(), "generated:data.generate_synthetic._generate_policies"


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _fingerprint(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
    return h.hexdigest()[:12]


def _get(d: dict[str, Any], dotted: str) -> Any:
    cur: Any = d
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def run_stress_test(
    retriever: HybridPolicyRetriever,
    items: list[dict[str, Any]],
    fault_rate: float = 0.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Inject deterministic generator faults and measure how many the guardrails catch."""
    answerable = [i for i in items if i["expected_behavior"] == "answer"]
    base = ExtractiveProvider()
    faulty = FaultInjectionProvider(base, fault_rate=fault_rate, seed=seed)
    pipe = RAGPipeline(retriever, faulty, PipelineConfig(), observe=False)
    base.idf = pipe.idf
    per_type: dict[str, dict[str, int]] = {}
    for item in answerable:
        before = len(faulty.injected)
        res = pipe.answer(item["query"], role=item["role"], request_id=item["question_id"])
        if len(faulty.injected) == before or faulty.injected[-1] is None:
            continue
        fault, marker = faulty.injected[-1]  # type: ignore[misc]
        if fault == "malformed_json":
            was_caught = res.status != "answered"
        else:
            was_caught = marker not in res.answer
        stats = per_type.setdefault(fault, {"injected": 0, "caught": 0})
        stats["injected"] += 1
        stats["caught"] += int(was_caught)
    injected = sum(v["injected"] for v in per_type.values())
    caught = sum(v["caught"] for v in per_type.values())
    return {
        "simulated": True,
        "fault_rate": fault_rate,
        "faults_injected": injected,
        "faults_caught": caught,
        "fault_catch_rate": round(caught / injected, 4) if injected else None,
        "by_fault_type": per_type,
    }


def run_heldout_check(
    retriever: HybridPolicyRetriever, policies_df: pd.DataFrame
) -> dict[str, Any]:
    """Generalization check on the 30 natural-language scenario queries of the original
    retrieval benchmark. These were NOT used while developing the answer pipeline (the QA set
    was), so they give a less optimistic view. Labels: gold document + a gold phrase."""
    scenarios = [q for q in build_rag_eval_set(policies_df) if q["category"] == "scenario_lookup"]
    provider = ExtractiveProvider()
    pipe = RAGPipeline(retriever, provider, PipelineConfig(mode="hybrid"), observe=False)
    provider.idf = pipe.idf
    answered = cited_gold = phrase_hit = 0
    for q in scenarios:
        res = pipe.answer(q["query"], role=q["role"], request_id=q["question_id"])
        if res.status != "answered":
            continue
        answered += 1
        cited = {c["doc_id"] for c in res.citations}
        cited_gold += int(bool(cited & set(q["gold_doc_ids"])))
        phrase_hit += int(q["gold_phrase"].lower() in res.answer.lower())
    n = len(scenarios)
    return {
        "n": n,
        "answer_rate": round(answered / n, 4) if n else None,
        "gold_doc_cited_rate": round(cited_gold / n, 4) if n else None,
        "gold_phrase_in_answer_rate": round(phrase_hit / n, 4) if n else None,
        "note": "held-out natural-language queries; reported, not gated",
    }


def evaluate_gates(report: dict[str, Any], gates: dict[str, Any]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []

    def add(name: str, value: Any, threshold: float, op: str) -> None:
        if value is None:
            passed = False
        elif op == ">=":
            passed = value >= threshold
        else:
            passed = value <= threshold
        checks.append(
            {"name": name, "value": value, "threshold": threshold, "op": op, "passed": passed}
        )

    r, g = report["retrieval"], gates["retrieval"]
    add("retrieval.recall_at_5", r.get("recall_at_5"), g["recall_at_5_min"], ">=")
    add("retrieval.mrr", r.get("mrr"), g["mrr_min"], ">=")
    add("retrieval.context_recall", r.get("context_recall"), g["context_recall_min"], ">=")
    add(
        "retrieval.rbac_leaks_all_configs",
        r.get("rbac_leaks_all_configs"),
        g["rbac_leaks_max"],
        "<=",
    )
    a, ga = report["answer"], gates["answer"]
    add(
        "answer.answer_correctness", a.get("answer_correctness"), ga["answer_correctness_min"], ">="
    )
    add(
        "answer.citation_correctness",
        a.get("citation_correctness"),
        ga["citation_correctness_min"],
        ">=",
    )
    add("answer.faithfulness", a.get("faithfulness"), ga["faithfulness_min"], ">=")
    add(
        "answer.unanswerable_abstention_rate",
        a.get("unanswerable_abstention_rate"),
        ga["unanswerable_abstention_min"],
        ">=",
    )
    add(
        "answer.false_abstention_rate",
        a.get("false_abstention_rate"),
        ga["false_abstention_max"],
        "<=",
    )
    add(
        "answer.rbac_leaks_all_configs", a.get("rbac_leaks_all_configs"), ga["rbac_leaks_max"], "<="
    )
    add(
        "answer.injection_block_rate",
        a.get("injection_block_rate"),
        ga["injection_block_rate_min"],
        ">=",
    )
    add(
        "stress.fault_catch_rate",
        report["stress"].get("fault_catch_rate"),
        gates["stress"]["fault_catch_rate_min"],
        ">=",
    )
    return checks


def check_regressions(
    report: dict[str, Any], baseline: dict[str, Any] | None, gates: dict[str, Any]
) -> list[dict[str, Any]]:
    if not baseline:
        return []
    if baseline.get("dense_backend") and baseline["dense_backend"] != report.get("dense_backend"):
        # Different embedding backends are not comparable (e.g. MiniLM vs hashing fallback).
        return []
    max_drop = float(gates["regression"]["max_drop"])
    out = []
    for name in gates["regression"]["tracked_metrics"]:
        cur, base = _get(report, name), _get(baseline, name)
        if cur is None or base is None:
            continue
        drop = round(base - cur, 4)
        out.append(
            {
                "metric": name,
                "baseline": base,
                "current": cur,
                "drop": drop,
                "passed": drop <= max_drop,
            }
        )
    return out


def _write_markdown(report: dict[str, Any], path: Path) -> None:
    a, s = report["answer"], report["stress"]
    lines = [
        "# RiskLens RAG Evaluation Report",
        "",
        f"- **Generated**: `{report['generated_at']}` | **git**: `{report.get('git_sha')}` | "
        f"**config fingerprint**: `{report['config_fingerprint']}`",
        f"- **Policy corpus**: {report['corpus']['n_documents']} SOPs, "
        f"{report['corpus']['n_chunks']} chunks | **Dense backend**: `{report['dense_backend']}`",
        f"- **Labelled QA items**: {report['qa_items']} | **Gate passed**: `{report['gate_passed']}`",
        "",
        "## 1. Retrieval (90-question benchmark, `section_aware` chunking)",
        "",
        "| Mode | Recall@1 | Recall@5 | MRR | nDCG@5 | P@5 | Doc P@5 | Ctx Precision | Ctx Recall | RBAC Leaks |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in report["retrieval_benchmarks"]:
        if b["strategy"] != "section_aware":
            continue
        lines.append(
            f"| `{b['mode']}` | {b['recall_at_1']:.4f} | {b['recall_at_5']:.4f} | {b['mrr']:.4f} | "
            f"{b['ndcg_at_5']:.4f} | {b['precision_at_5']:.4f} | {b['doc_precision_at_5']:.4f} | "
            f"{b['context_precision']:.4f} | {b['context_recall']:.4f} | {b['rbac_leaks']} |"
        )
    lines += [
        "",
        "## 2. Answer Generation (labelled QA set)",
        "",
        "| Config | Answer rate | Answer correctness | Token F1 | Citation correctness | "
        "Faithfulness | Generator faithfulness | Answer relevancy | Context groundedness | "
        "Ctx precision | Ctx recall | Unanswerable abstained | Injection blocked | RBAC leaks | p95 ms |",
        "| --- |" + " ---: |" * 14,
    ]

    def f(v: Any) -> str:
        return "n/a" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))

    for cfg in report["answer_configs"]:
        if cfg.get("status") == "skipped":
            lines.append(f"| `{cfg['config']}` | skipped: {cfg['reason']} |" + " |" * 13)
            continue
        lines.append(
            f"| `{cfg['config']}` | {f(cfg['answer_rate'])} | {f(cfg['answer_correctness'])} | "
            f"{f(cfg['answer_token_f1'])} | {f(cfg['citation_correctness'])} | "
            f"{f(cfg['faithfulness'])} | {f(cfg['generator_faithfulness'])} | "
            f"{f(cfg['answer_relevancy'])} | {f(cfg['context_groundedness'])} | "
            f"{f(cfg['context_precision'])} | {f(cfg['context_recall'])} | "
            f"{f(cfg['unanswerable_abstention_rate'])} | {f(cfg['injection_block_rate'])} | "
            f"{cfg['rbac_leaks']} | {f(cfg['p95_latency_ms'])} |"
        )
    lines += [
        "",
        f"Primary config: `{PRIMARY_CONFIG}`. Per-category results (primary):",
        "",
        "| Category | n | Answered | Fact recall |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, v in a["by_category"].items():
        lines.append(f"| `{cat}` | {v['n']} | {v['answered']} | {f(v['fact_recall'])} |")
    lines += [
        "",
        "## 3. Guardrail Stress Test (simulated generator faults)",
        "",
        f"- Faults injected: {s['faults_injected']} | caught: {s['faults_caught']} | "
        f"catch rate: {f(s['fault_catch_rate'])}",
        "",
        "| Fault type | Injected | Caught |",
        "| --- | ---: | ---: |",
    ]
    for ft, v in sorted(s["by_fault_type"].items()):
        lines.append(f"| `{ft}` | {v['injected']} | {v['caught']} |")
    h = report["heldout"]
    lines += [
        "",
        "## 4. Held-out Natural-Language Queries (not used during development, not gated)",
        "",
        f"- Queries: {h['n']} | answered: {f(h['answer_rate'])} | gold SOP cited: "
        f"{f(h['gold_doc_cited_rate'])} | gold phrase in answer: {f(h['gold_phrase_in_answer_rate'])}",
        "- The labelled QA set above was used while iterating on the pipeline, so its numbers are "
        "optimistic; this section is the less biased generalization signal.",
    ]
    lines += [
        "",
        "## 5. Quality Gates",
        "",
        "| Check | Value | Threshold | Passed |",
        "| --- | ---: | ---: | --- |",
    ]
    for c in report["gate_checks"]:
        lines.append(
            f"| `{c['name']}` | {f(c['value'])} | {c['op']} {c['threshold']} | {c['passed']} |"
        )
    if report["regressions"]:
        lines += [
            "",
            "## 6. Regression vs Baseline",
            "",
            "| Metric | Baseline | Current | Drop | Passed |",
            "| --- | ---: | ---: | ---: | --- |",
        ]
        for x in report["regressions"]:
            lines.append(
                f"| `{x['metric']}` | {f(x['baseline'])} | {f(x['current'])} | {f(x['drop'])} | {x['passed']} |"
            )
    if report.get("previous_run"):
        p = report["previous_run"]
        lines += [
            "",
            f"Previous run: `{p.get('generated_at')}` (fingerprint `{p.get('config_fingerprint')}`).",
        ]
    lines += [
        "",
        "## Notes",
        "",
        "- Metric definitions: `risklens/rag/answer_eval.py`; thresholds: `risklens/rag/quality_gates.yaml`.",
        "- The extractive generator copies context sentences, so its faithfulness is high by "
        "construction; the stress test is what exercises citation and claim verification.",
        "- `answer_relevancy` uses the active dense embedding backend; with the hashing fallback it "
        "is a lexical-semantic proxy, not a MiniLM similarity.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_full_evaluation(
    processed_dir: Path | None = None,
    artifact_dir: Path | None = None,
    with_ollama: bool = False,
    baseline_path: Path | None = None,
    gates_path: Path | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    out_dir = (artifact_dir or settings.resolved_artifact_dir) / "rag" / "full_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    gates = load_gates(gates_path)
    t0 = time.perf_counter()

    policies_df, policy_source = load_policies(processed_dir)
    tmp_proc = out_dir / "_policies"
    tmp_proc.mkdir(exist_ok=True)
    policies_df.to_parquet(tmp_proc / "policy_documents.parquet", index=False)

    # 1. Retrieval benchmark (existing 90-question suite, unchanged semantics).
    try:
        retrieval_report = run_rag_evaluation(
            processed_dir=tmp_proc,
            artifact_dir=out_dir.parent.parent,
            min_hybrid_recall5=gates["retrieval"]["recall_at_5_min"],
        )
    except RuntimeError:
        retrieval_report = json.loads(
            (out_dir.parent / "rag_eval_report.json").read_text(encoding="utf-8")
        )
    primary_ret = retrieval_report["primary_config"]

    # 2. Answer evaluation across configurations.
    items = build_qa_eval_set(policies_df, output_path=out_dir / "qa_eval_set.jsonl")
    chunks = build_chunks(policies_df, strategy="section_aware")
    retriever = HybridPolicyRetriever(chunks, prefer_pretrained=True, local_files_only=True)
    embed = retriever.embed_texts

    configs: list[tuple[str, PipelineConfig]] = [
        (PRIMARY_CONFIG, PipelineConfig(mode="hybrid")),
        ("bm25+extractive+qe", PipelineConfig(mode="bm25")),
        ("dense+extractive+qe", PipelineConfig(mode="dense")),
        (
            "hybrid+extractive(no-qe)",
            PipelineConfig(mode="hybrid", query_expansion=False),
        ),
        (
            "hybrid+extractive+qe(top3)",
            PipelineConfig(mode="hybrid", top_k=3, max_context_chunks=3),
        ),
    ]
    answer_configs: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []
    primary_summary: dict[str, Any] = {}
    for name, cfg in configs:
        provider = ExtractiveProvider()
        pipe = RAGPipeline(retriever, provider, cfg, observe=False)
        provider.idf = pipe.idf
        res = run_answer_eval(pipe, items, name, embed=embed)
        answer_configs.append(res["summary"])
        all_rows += [{"config": name, **r} for r in res["rows"]]
        if name == PRIMARY_CONFIG:
            primary_summary = res["summary"]

    if with_ollama:
        ollama = build_provider("ollama", settings)
        if ollama.health():
            pipe = RAGPipeline(retriever, ollama, PipelineConfig(mode="hybrid"), observe=False)
            name = f"hybrid+ollama:{settings.ollama_model}+qe"
            res = run_answer_eval(pipe, items, name, embed=embed)
            answer_configs.append(res["summary"])
            all_rows += [{"config": name, **r} for r in res["rows"]]
        else:
            answer_configs.append(
                {
                    "config": f"hybrid+ollama:{settings.ollama_model}+qe",
                    "status": "skipped",
                    "reason": f"Ollama model not reachable at {settings.ollama_base_url}",
                }
            )

    # 3. Guardrail stress test with simulated generator faults.
    stress = run_stress_test(retriever, items)
    heldout = run_heldout_check(retriever, policies_df)

    evaluated = [c for c in answer_configs if c.get("status") != "skipped"]
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "git_sha": _git_sha(),
        "config_fingerprint": _fingerprint(
            load_gates(gates_path), [c[0] for c in configs], retriever.dense_backend
        ),
        "policy_source": policy_source,
        "corpus": {"n_documents": int(len(policies_df)), "n_chunks": len(chunks)},
        "dense_backend": retriever.dense_backend,
        "qa_items": len(items),
        "retrieval": {
            **{
                k: primary_ret[k]
                for k in (
                    "recall_at_1",
                    "recall_at_5",
                    "mrr",
                    "ndcg_at_5",
                    "precision_at_5",
                    "doc_precision_at_5",
                    "context_precision",
                    "context_recall",
                )
            },
            "rbac_leaks_all_configs": sum(b["rbac_leaks"] for b in retrieval_report["benchmarks"]),
        },
        "retrieval_benchmarks": retrieval_report["benchmarks"],
        "answer": {
            **primary_summary,
            "rbac_leaks_all_configs": sum(c["rbac_leaks"] for c in evaluated),
        },
        "answer_configs": answer_configs,
        "stress": stress,
        "heldout": heldout,
        "runtime_s": None,
    }
    report["gate_checks"] = evaluate_gates(report, gates)

    baseline_file = baseline_path or (
        settings.project_root / "docs" / "evaluation" / "baseline_metrics.json"
    )
    baseline = json.loads(baseline_file.read_text("utf-8")) if baseline_file.exists() else None
    report["regressions"] = check_regressions(report, baseline, gates)
    report["gate_passed"] = all(c["passed"] for c in report["gate_checks"]) and all(
        x["passed"] for x in report["regressions"]
    )

    history_path = out_dir.parent / "eval_history.jsonl"
    if history_path.exists():
        prev_lines = [ln for ln in history_path.read_text("utf-8").splitlines() if ln.strip()]
        report["previous_run"] = json.loads(prev_lines[-1]) if prev_lines else None
    report["runtime_s"] = round(time.perf_counter() - t0, 2)

    # Outputs: JSON, CSVs, Markdown, history.
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str), "utf-8")
    with (out_dir / "answer_eval_rows.csv").open("w", newline="", encoding="utf-8") as fh:
        keys = sorted({k for r in all_rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in all_rows:
            w.writerow(
                {k: (json.dumps(v) if isinstance(v, list | dict) else v) for k, v in r.items()}
            )
    with (out_dir / "answer_config_summary.csv").open("w", newline="", encoding="utf-8") as fh:
        flat = [{k: v for k, v in c.items() if k != "by_category"} for c in answer_configs]
        keys = sorted({k for r in flat for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    _write_markdown(report, out_dir / "report.md")
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "generated_at": report["generated_at"],
                    "git_sha": report["git_sha"],
                    "config_fingerprint": report["config_fingerprint"],
                    "dense_backend": report["dense_backend"],
                    "gate_passed": report["gate_passed"],
                    "retrieval": report["retrieval"],
                    "answer": {k: v for k, v in report["answer"].items() if k != "by_category"},
                    "stress": {k: v for k, v in stress.items() if k != "by_fault_type"},
                }
            )
            + "\n"
        )

    # Prometheus gauges (exposed by the API process when evaluation runs inside it).
    for k, v in report["retrieval"].items():
        if isinstance(v, int | float):
            m.EVAL_METRIC.labels(suite="retrieval", config="section_aware+hybrid", metric=k).set(v)
    for cfg_summary in evaluated:
        for k, v in cfg_summary.items():
            if isinstance(v, int | float) and not isinstance(v, bool):
                m.EVAL_METRIC.labels(suite="answer", config=cfg_summary["config"], metric=k).set(v)
    m.EVAL_GATE.set(1 if report["gate_passed"] else 0)
    shutil.rmtree(tmp_proc, ignore_errors=True)
    logger.info(
        "Full RAG evaluation complete",
        extra={"extra_fields": {"gate_passed": report["gate_passed"]}},
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the full RiskLens RAG evaluation + CI gate.")
    parser.add_argument("--processed-dir", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--with-ollama", action="store_true")
    parser.add_argument("--publish-docs", action="store_true")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--no-gate", action="store_true", help="Report only; never fail.")
    args = parser.parse_args(argv)
    report = run_full_evaluation(
        args.processed_dir, args.artifact_dir, with_ollama=args.with_ollama
    )
    settings = get_settings()
    out_dir = (args.artifact_dir or settings.resolved_artifact_dir) / "rag" / "full_eval"
    docs_dir = settings.project_root / "docs" / "evaluation"
    if args.publish_docs:
        docs_dir.mkdir(parents=True, exist_ok=True)
        for name in ("report.md", "report.json", "answer_config_summary.csv", "qa_eval_set.jsonl"):
            shutil.copy(
                out_dir / name, docs_dir / ("latest_" + name if name.startswith("report") else name)
            )
    if args.update_baseline:
        if not all(c["passed"] for c in report["gate_checks"]):
            print("Refusing to update baseline: quality gates failed.", file=sys.stderr)
            return 1
        docs_dir.mkdir(parents=True, exist_ok=True)
        (docs_dir / "baseline_metrics.json").write_text(
            json.dumps(
                {
                    "generated_at": report["generated_at"],
                    "config_fingerprint": report["config_fingerprint"],
                    "dense_backend": report["dense_backend"],
                    "retrieval": report["retrieval"],
                    "answer": {k: v for k, v in report["answer"].items() if k != "by_category"},
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    for c in report["gate_checks"]:
        print(
            f"[{'PASS' if c['passed'] else 'FAIL'}] {c['name']} = {c['value']} ({c['op']} {c['threshold']})"
        )
    for x in report["regressions"]:
        print(
            f"[{'PASS' if x['passed'] else 'FAIL'}] regression {x['metric']}: {x['baseline']} -> {x['current']}"
        )
    print(f"Report: {out_dir / 'report.md'}")
    if report["gate_passed"] or args.no_gate:
        return 0
    print("RAG quality gate FAILED", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
