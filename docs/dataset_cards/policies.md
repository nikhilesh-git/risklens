# Dataset Card: `policy_documents`

- **Source**: Synthetic multi-section lending, KYC, collections, and fraud SOPs (`data/generate_synthetic.py`)
- **Primary Key**: `doc_id` (`DOC_001` .. `DOC_060`)
- **Grain**: 60 Markdown SOP documents across 4 departments (`credit_risk`, `compliance`, `collections`, `fraud_ops`)
- **Access Control Metadata**: `access_level` in `{public_internal, collections_agent, underwriter, fraud_investigation_only}` enforced at query time in `HybridPolicyRetriever` and `POST /retrieve`.
- **Downstream Usage**: Chunked with `fixed_overlap` and `section_aware` strategies, indexed with BM25 + FAISS, and evaluated against 90 labelled questions (`risklens/rag/evaluate.py`).
