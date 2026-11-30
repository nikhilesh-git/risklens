# Dataset Card: `credit_bureau_snapshots`

- **Source**: Synthetic bureau pulls (`data/generate_synthetic.py`)
- **Primary Key**: `snapshot_id` (`bur_*`)
- **Grain**: 1–2 point-in-time bureau snapshots per customer (~300k rows at 200k scale)
- **Key Attributes**: `credit_score` [300–850], `num_open_tradelines`, `credit_utilization` [0–1], `delinquency_30d_count`, `delinquency_90d_count`, `inquiries_6m`, `total_debt`
- **Point-in-Time Rule**: Latest snapshot with `snapshot_date <= application_timestamp` via SQL `ROW_NUMBER()`, plus prior snapshot `LAG()` for `delinquency_trend_30d`.
- **Injected Quality Faults**: Out-of-range `credit_score` (`999`), null `credit_score`, duplicate `snapshot_id`.
