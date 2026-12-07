"""Generate the provisioned Grafana dashboards (JSON) from compact panel specs.

    python -m scripts.build_grafana_dashboards

Writes monitoring/grafana/dashboards/*.json. Every query uses metrics exported by
risklens.monitoring.metrics, so dashboards and code stay in sync.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OUT = Path(__file__).resolve().parents[1] / "monitoring" / "grafana" / "dashboards"
DS = {"type": "prometheus", "uid": "prometheus"}


def panel(
    pid: int,
    title: str,
    exprs: list[tuple[str, str]],
    x: int,
    y: int,
    kind: str = "timeseries",
    unit: str = "short",
    w: int = 12,
    h: int = 8,
) -> dict[str, Any]:
    return {
        "id": pid,
        "type": kind,
        "title": title,
        "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "fieldConfig": {"defaults": {"unit": unit}, "overrides": []},
        "options": {"legend": {"displayMode": "list", "placement": "bottom"}},
        "targets": [
            {"refId": chr(65 + i), "expr": e, "legendFormat": lg, "datasource": DS}
            for i, (e, lg) in enumerate(exprs)
        ],
    }


def dashboard(uid: str, title: str, panels: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "uid": uid,
        "title": title,
        "tags": ["risklens"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "30s",
        "time": {"from": "now-6h", "to": "now"},
        "panels": panels,
    }


def q(metric: str, by: str = "le") -> str:
    return f"histogram_quantile(0.95, sum(rate({metric}_bucket[5m])) by ({by}))"


DASHBOARDS = {
    "rag_performance": dashboard(
        "risklens-rag",
        "RiskLens - RAG Performance",
        [
            panel(
                1,
                "Answer outcomes / s",
                [("sum(rate(risklens_rag_answers_total[5m])) by (status)", "{{status}}")],
                0,
                0,
            ),
            panel(
                2,
                "Abstention rate",
                [
                    (
                        'sum(rate(risklens_rag_answers_total{status="abstained"}[15m])) / '
                        "clamp_min(sum(rate(risklens_rag_answers_total[15m])), 1e-9)",
                        "abstention rate",
                    )
                ],
                12,
                0,
                unit="percentunit",
            ),
            panel(
                3,
                "Retrieval latency p95 by mode",
                [(q("risklens_rag_retrieval_duration_seconds", "le, mode"), "{{mode}}")],
                0,
                8,
                unit="s",
            ),
            panel(
                4,
                "Empty retrievals / s",
                [("rate(risklens_rag_empty_retrieval_total[5m])", "empty")],
                12,
                8,
            ),
            panel(
                5,
                "Abstentions by reason",
                [("sum(rate(risklens_rag_abstentions_total[15m])) by (reason)", "{{reason}}")],
                0,
                16,
            ),
            panel(
                6,
                "Retrieval cache hit ratio",
                [
                    (
                        'sum(rate(risklens_rag_retrieval_cache_total{result="hit"}[15m])) / clamp_min(sum(rate(risklens_rag_retrieval_cache_total[15m])), 1e-9)',
                        "hit ratio",
                    )
                ],
                12,
                16,
                unit="percentunit",
            ),
            panel(
                7,
                "Offline eval: answer metrics (primary)",
                [
                    (
                        'risklens_eval_metric{suite="answer", config="hybrid+extractive+qe", metric=~"answer_correctness|citation_correctness|faithfulness|unanswerable_abstention_rate"}',
                        "{{metric}}",
                    )
                ],
                0,
                24,
                unit="percentunit",
            ),
            panel(
                8,
                "Offline eval: retrieval metrics",
                [
                    (
                        'risklens_eval_metric{suite="retrieval", metric=~"recall_at_5|mrr|ndcg_at_5|context_recall"}',
                        "{{metric}}",
                    )
                ],
                12,
                24,
                unit="percentunit",
            ),
            panel(
                9,
                "Eval gate passed",
                [("risklens_eval_gate_passed", "gate")],
                0,
                32,
                kind="stat",
                w=6,
            ),
        ],
    ),
    "llm_performance": dashboard(
        "risklens-llm",
        "RiskLens - LLM Performance",
        [
            panel(
                1,
                "Generation latency p95 by provider",
                [(q("risklens_llm_generation_duration_seconds", "le, provider"), "{{provider}}")],
                0,
                0,
                unit="s",
            ),
            panel(
                2,
                "Tokens / s",
                [
                    (
                        "sum(rate(risklens_llm_tokens_total[5m])) by (provider, kind)",
                        "{{provider}} {{kind}}",
                    )
                ],
                12,
                0,
            ),
            panel(
                3,
                "LLM errors / s",
                [
                    (
                        "sum(rate(risklens_llm_errors_total[5m])) by (provider, error_type)",
                        "{{provider}} {{error_type}}",
                    )
                ],
                0,
                8,
            ),
            panel(
                4,
                "Fallback answers / s",
                [("rate(risklens_llm_fallback_total[5m])", "fallback")],
                12,
                8,
            ),
            panel(
                5,
                "Citation validation failures / s",
                [
                    (
                        "sum(rate(risklens_citation_validation_failures_total[5m])) by (reason)",
                        "{{reason}}",
                    )
                ],
                0,
                16,
                w=24,
            ),
        ],
    ),
    "guardrails_security": dashboard(
        "risklens-guardrails",
        "RiskLens - Guardrails & Security Events",
        [
            panel(
                1,
                "Guardrail triggers / s",
                [
                    (
                        "sum(rate(risklens_guardrail_triggers_total[5m])) by (guardrail, stage)",
                        "{{guardrail}} ({{stage}})",
                    )
                ],
                0,
                0,
                w=24,
            ),
            panel(
                2,
                "RBAC denials / s",
                [("sum(rate(risklens_rbac_denials_total[5m])) by (reason)", "{{reason}}")],
                0,
                8,
            ),
            panel(
                3,
                "Prompt-injection blocks (24h)",
                [
                    (
                        'sum(increase(risklens_guardrail_triggers_total{guardrail=~"prompt_injection.*"}[24h]))',
                        "blocked",
                    )
                ],
                12,
                8,
                kind="stat",
                w=6,
            ),
            panel(
                4,
                "Post-retrieval RBAC violations (24h) - must be 0",
                [
                    (
                        'sum(increase(risklens_rbac_denials_total{reason="post_retrieval_violation"}[24h]))',
                        "violations",
                    )
                ],
                18,
                8,
                kind="stat",
                w=6,
            ),
            panel(
                5,
                "Sensitive-data masking events / s",
                [
                    (
                        'sum(rate(risklens_guardrail_triggers_total{guardrail="pii_masking"}[5m])) by (stage)',
                        "{{stage}}",
                    )
                ],
                12,
                12,
                h=4,
            ),
        ],
    ),
    "api_health": dashboard(
        "risklens-api",
        "RiskLens - API & Infrastructure Health",
        [
            panel(
                1,
                "Requests / s by endpoint",
                [("sum(rate(risklens_http_requests_total[5m])) by (endpoint)", "{{endpoint}}")],
                0,
                0,
            ),
            panel(
                2,
                "Error rate (5xx)",
                [
                    (
                        'sum(rate(risklens_http_requests_total{status_code=~"5.."}[5m])) / clamp_min(sum(rate(risklens_http_requests_total[5m])), 1e-9)',
                        "5xx ratio",
                    )
                ],
                12,
                0,
                unit="percentunit",
            ),
            panel(
                3,
                "Latency p50 / p95 by endpoint",
                [
                    (
                        q("risklens_http_request_duration_seconds", "le, endpoint"),
                        "p95 {{endpoint}}",
                    ),
                    (
                        "histogram_quantile(0.5, sum(rate(risklens_http_request_duration_seconds_bucket[5m])) by (le, endpoint))",
                        "p50 {{endpoint}}",
                    ),
                ],
                0,
                8,
                unit="s",
                w=24,
            ),
            panel(
                4,
                "Status codes / s",
                [
                    (
                        "sum(rate(risklens_http_requests_total[5m])) by (status_code)",
                        "{{status_code}}",
                    )
                ],
                0,
                16,
            ),
            panel(5, "API target up", [('up{job="risklens-api"}', "up")], 12, 16, kind="stat", w=6),
            panel(
                6,
                "Process resident memory",
                [('process_resident_memory_bytes{job="risklens-api"}', "rss")],
                18,
                16,
                unit="bytes",
                w=6,
            ),
        ],
    ),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, dash in DASHBOARDS.items():
        (OUT / f"{name}.json").write_text(json.dumps(dash, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {OUT / f'{name}.json'}")


if __name__ == "__main__":
    main()
