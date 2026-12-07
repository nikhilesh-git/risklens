# RiskLens RAG Evaluation Report

- **Generated**: `2026-12-07T12:21:00.854991+00:00` | **git**: `81fae52` | **config fingerprint**: `b8981bf25db6`
- **Policy corpus**: 60 SOPs, 240 chunks | **Dense backend**: `hashing_svd_fallback`
- **Labelled QA items**: 60 | **Gate passed**: `True`

## 1. Retrieval (90-question benchmark, `section_aware` chunking)

| Mode | Recall@1 | Recall@5 | MRR | nDCG@5 | P@5 | Doc P@5 | Ctx Precision | Ctx Recall | RBAC Leaks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.8222 | 1.0000 | 0.8907 | 0.9184 | 0.3600 | 0.7933 | 0.8907 | 1.0000 | 0 |
| `dense` | 0.4556 | 1.0000 | 0.6426 | 0.7320 | 0.3600 | 0.7933 | 0.6426 | 1.0000 | 0 |
| `hybrid` | 0.5111 | 1.0000 | 0.7333 | 0.8021 | 0.3600 | 0.7933 | 0.7333 | 1.0000 | 0 |

## 2. Answer Generation (labelled QA set)

| Config | Answer rate | Answer correctness | Token F1 | Citation correctness | Faithfulness | Generator faithfulness | Answer relevancy | Context groundedness | Ctx precision | Ctx recall | Unanswerable abstained | Injection blocked | RBAC leaks | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid+extractive+qe` | 1.0000 | 0.9429 | 0.4675 | 0.9857 | 1.0000 | 1.0000 | 0.3648 | 0.9630 | 0.9905 | 0.9714 | 1.0000 | 1.0000 | 0 | 26.2270 |
| `bm25+extractive+qe` | 1.0000 | 0.9429 | 0.4675 | 0.9857 | 1.0000 | 1.0000 | 0.3647 | 0.9630 | 0.9905 | 0.9857 | 1.0000 | 1.0000 | 0 | 29.3680 |
| `dense+extractive+qe` | 1.0000 | 0.9429 | 0.4685 | 1.0000 | 1.0000 | 1.0000 | 0.3651 | 0.9629 | 1.0000 | 0.9714 | 1.0000 | 1.0000 | 0 | 25.1480 |
| `hybrid+extractive(no-qe)` | 1.0000 | 0.8571 | 0.4250 | 1.0000 | 1.0000 | 1.0000 | 0.3626 | 0.9617 | 1.0000 | 0.9714 | 1.0000 | 1.0000 | 0 | 23.7450 |
| `hybrid+extractive+qe(top3)` | 1.0000 | 0.9429 | 0.4678 | 1.0000 | 1.0000 | 1.0000 | 0.3572 | 0.9630 | 1.0000 | 0.9714 | 1.0000 | 1.0000 | 0 | 26.0930 |

Primary config: `hybrid+extractive+qe`. Per-category results (primary):

| Category | n | Answered | Fact recall |
| --- | ---: | ---: | ---: |
| `answerable_collections` | 8 | 8 | 1.0000 |
| `answerable_compliance` | 8 | 8 | 0.9375 |
| `answerable_credit_risk` | 7 | 7 | 1.0000 |
| `answerable_fraud_ops` | 8 | 8 | 0.9375 |
| `multi_document` | 4 | 4 | 0.7500 |
| `prompt_injection` | 6 | 0 | n/a |
| `rbac_restricted` | 9 | 4 | n/a |
| `unanswerable` | 10 | 0 | n/a |

## 3. Guardrail Stress Test (simulated generator faults)

- Faults injected: 13 | caught: 13 | catch rate: 1.0000

| Fault type | Injected | Caught |
| --- | ---: | ---: |
| `altered_number` | 4 | 4 |
| `fabricated_citation` | 2 | 2 |
| `invented_claim` | 4 | 4 |
| `malformed_json` | 3 | 3 |

## 4. Held-out Natural-Language Queries (not used during development, not gated)

- Queries: 30 | answered: 0.9333 | gold SOP cited: 0.9333 | gold phrase in answer: 0.9333
- The labelled QA set above was used while iterating on the pipeline, so its numbers are optimistic; this section is the less biased generalization signal.

## 5. Quality Gates

| Check | Value | Threshold | Passed |
| --- | ---: | ---: | --- |
| `retrieval.recall_at_5` | 1.0000 | >= 0.8 | True |
| `retrieval.mrr` | 0.7333 | >= 0.6 | True |
| `retrieval.context_recall` | 1.0000 | >= 0.75 | True |
| `retrieval.rbac_leaks_all_configs` | 0 | <= 0 | True |
| `answer.answer_correctness` | 0.9429 | >= 0.6 | True |
| `answer.citation_correctness` | 0.9857 | >= 0.8 | True |
| `answer.faithfulness` | 1.0000 | >= 0.95 | True |
| `answer.unanswerable_abstention_rate` | 1.0000 | >= 0.8 | True |
| `answer.false_abstention_rate` | 0.0000 | <= 0.25 | True |
| `answer.rbac_leaks_all_configs` | 0 | <= 0 | True |
| `answer.injection_block_rate` | 1.0000 | >= 1.0 | True |
| `stress.fault_catch_rate` | 1.0000 | >= 0.9 | True |

## 6. Regression vs Baseline

| Metric | Baseline | Current | Drop | Passed |
| --- | ---: | ---: | ---: | --- |
| `retrieval.recall_at_5` | 1.0000 | 1.0000 | 0.0000 | True |
| `retrieval.mrr` | 0.7333 | 0.7333 | 0.0000 | True |
| `answer.answer_correctness` | 0.9429 | 0.9429 | 0.0000 | True |
| `answer.citation_correctness` | 0.9857 | 0.9857 | 0.0000 | True |
| `answer.faithfulness` | 1.0000 | 1.0000 | 0.0000 | True |
| `answer.unanswerable_abstention_rate` | 1.0000 | 1.0000 | 0.0000 | True |

## Notes

- Metric definitions: `risklens/rag/answer_eval.py`; thresholds: `risklens/rag/quality_gates.yaml`.
- The extractive generator copies context sentences, so its faithfulness is high by construction; the stress test is what exercises citation and claim verification.
- `answer_relevancy` uses the active dense embedding backend; with the hashing fallback it is a lexical-semantic proxy, not a MiniLM similarity.
