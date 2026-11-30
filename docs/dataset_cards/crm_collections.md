# Dataset Card: `crm_collections`

- **Source**: Synthetic CRM & collections agent interaction logs (`data/generate_synthetic.py`)
- **Primary Key**: `record_id` (`crm_*`)
- **Grain**: One row per inbound/outbound customer interaction (~70k rows at 200k scale)
- **Key Attributes**: `customer_id`, `event_timestamp`, `channel` (`call`, `email`, `chat`, `ticket`), `collections_stage`, `agent_note`
- **Downstream Usage**: 90-day pre-application contact counts & max severity features, plus dense vector embeddings indexed in FAISS (`risklens/embeddings/indexer.py`).
- **Injected Quality Faults**: Null `agent_note`, invalid `event_timestamp`, duplicate `record_id`.
