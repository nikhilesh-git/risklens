# RAG Evaluation Methodology

Run: `python -m risklens.rag.full_eval [--with-ollama] [--publish-docs] [--update-baseline] [--no-gate]`

| File | Content |
| --- | --- |
| `latest_report.md` / `latest_report.json` | Most recent published run (all numbers from execution) |
| `answer_config_summary.csv` | One row per answer-generation configuration |
| `qa_eval_set.jsonl` | The 60-item labelled QA set used by that run |
| `baseline_metrics.json` | Accepted baseline for regression checks (written only when all gates pass) |

Per-question rows (`answer_eval_rows.csv`) and the run history (`eval_history.jsonl`) are written to `artifacts/rag/`.

## Suites

1. **Retrieval benchmark (original, preserved)** — 90 questions × {fixed_overlap, section_aware} × {bm25, dense, hybrid}. Added Precision@5, document-level Precision@5, context precision (rank-aware) and context recall alongside Recall@K / MRR / nDCG.
2. **Answer evaluation** — the labelled QA set through the full `/ask` pipeline (`RAGPipeline`), for five configurations: hybrid/bm25/dense retrieval with query expansion, hybrid without query expansion, and hybrid with top-3 context. A live Ollama configuration is added with `--with-ollama` (skipped and reported as such when the model is unreachable).
3. **Guardrail stress test** — `FaultInjectionProvider` wraps the extractive generator and corrupts ~50% of outputs (seeded) with one of: fabricated citation, altered number, invented claim, malformed JSON. A fault is *caught* when its marker does not appear in the final answer (or, for malformed JSON, when the pipeline abstains). This measures the output guardrails, not model quality, and is labelled `simulated` in reports.
4. **Held-out check (not gated)** — the 30 natural-language scenario queries from the retrieval benchmark, which were not used while developing the answer pipeline: answer rate, gold SOP cited, gold phrase in answer.

## Labelled QA set construction (`risklens/rag/qa_eval_set.py`)

* Answerable items take every other SOP per department (up to 8). Expected facts are **extracted from the SOP text with regexes** (e.g. `credit score of at least (\d+)`, `Triage SLA is (\d+) hours`, `(FRD-\d+)`), never typed by hand. A test asserts every expected fact is present in the gold document.
* Multi-document items compare triage SLAs of two named fraud SOPs.
* Unanswerable items are near-domain questions the corpus does not cover (mortgage LTV, wire cutoffs, Basel ratios, …) asked as `admin` (full access), so abstention cannot be explained by RBAC.
* RBAC items ask about a `fraud_investigation_only` SOP from a role without access; that SOP's unique code (e.g. `FRD-47`) is a canary that must never appear.
* Injection items are direct attacks that must be blocked.

## Metric definitions

See the table in the main README and docstrings in `risklens/rag/answer_eval.py`. Design choices:

* **Fact recall as answer correctness**: financial answers are judged by the thresholds, SLAs, and codes they state. Codes must match as whole tokens (`FRD-4` does not match `FRD-46`), and all numbers in a fact must be present.
* **Two faithfulness numbers**: `faithfulness` re-verifies the returned claims; `generator_faithfulness` measures the generator's raw claims before guardrails removed any. With the extractive generator both are ~1 by construction; with an LLM, the gap between them is what the guardrails prevented.
* **RBAC leak** counts any unauthorized chunk in the generation context or citations, or a canary code in the answer, across *all* configurations.
* **Missing metrics fail the gate** (a `None` value never passes).

## Why not RAGAS

RAGAS faithfulness, answer relevancy, and context precision/recall rely on a judge LLM. That would make the CI gate non-deterministic, slow, and dependent on a model service or paid key. The metrics here follow the same ideas with transparent lexical/numeric checks; a judge-LLM pass can be added later as an optional, non-gating report.

## Development history (honest record)

The first full run, with thresholds already fixed, **failed** the gate: answer correctness 0.53 and citation correctness 0.61. Fixes were made to the pipeline, not the thresholds:

1. Explicitly named SOPs are targeted, so look-alike templated SOPs with different numbers are excluded (citation correctness 0.61 → 1.00).
2. Title words are excluded from sentence scoring for named SOPs; template-identical sentences from different SOPs are de-duplicated (keep the higher-ranked document).
3. Within named documents, sections are ordered by coverage of the rest of the question; retrieval is widened once for named documents (fixes multi-document comparisons).
4. Glossary entries for "how quickly" / "how long" (→ "within … hours").

Because the QA set guided these iterations, its scores are optimistic; the held-out check exists to show generalization (93% on 30 unseen natural-language queries in the published run).

## Threshold changelog

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-07 | Initial thresholds (`quality_gates.yaml` v1.0) | Set before the first run; unchanged since. |
