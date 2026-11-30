# Dataset Card: `transactions`

- **Source**: Synthetic card/wallet activity (`data/generate_synthetic.py`)
- **Primary Key**: `tx_id` (`tx_*`)
- **Grain**: One row per transaction (~1.2M rows at 200k customer scale)
- **Key Attributes**: `customer_id`, `tx_timestamp`, `amount`, `merchant_id`, `merchant_category`, `channel`, `device_id`, `geo_region`, `is_international`
- **Point-in-Time Rule**: Feature pipelines strictly filter `tx_timestamp < application_timestamp`.
- **Injected Quality Faults**: Negative `amount`, unparseable `tx_timestamp`, duplicate `tx_id` — quarantined before feature computation.
