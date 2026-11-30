# Dataset Card: `loan_applications`

- **Source**: Synthetic loan applications (`data/generate_synthetic.py`)
- **Primary Key**: `application_id` (`app_*`)
- **Grain**: One row per loan application across `2025-01-01` to `2025-12-31` (~130k rows at 200k scale)
- **Targets**: `default_label` (~6–8% base rate), `fraud_label` (~1–2% base rate)
- **Planted Leakage Trap**: `post_app_recovery_score` is computed from post-application outcomes and intentionally excluded from `registry.yaml`; `risklens/models/leakage.py` blocks training if included.
- **Injected Quality Faults**: Negative `loan_amount`, future `2099-01-01` timestamps, duplicate `application_id`.
