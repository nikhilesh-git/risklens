# RiskLens Feature Notes

- **Feature Set**: `risklens_core_v1`
- **Registry Version**: `1.0.0`
- **Feature Count**: 23

> Auto-generated from `risklens/features/registry.yaml`. Do not edit manually.

| Feature | Owner | Source | Window | Dtype | Version | Leakage-Safe Cutoff Rule | Description |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `income_annual` | `credit-risk-data` | `customers` | `static` | `float64` | `1.0` | customer.signup_date <= application_timestamp | Customer stated annual income at onboarding. |
| `loan_amount` | `underwriting-platform` | `loan_applications` | `point_in_time` | `float64` | `1.0` | Captured at application_timestamp submission | Requested loan principal amount in USD. |
| `loan_term_months` | `underwriting-platform` | `loan_applications` | `point_in_time` | `int64` | `1.0` | Captured at application_timestamp submission | Requested repayment term in months. |
| `loan_to_income_ratio` | `credit-risk-data` | `loan_applications, customers` | `point_in_time` | `float64` | `1.0` | Uses only application submission amount and pre-app income | Ratio of requested loan_amount to annual income. |
| `ip_region_mismatch` | `fraud-intelligence` | `loan_applications, customers` | `point_in_time` | `int64` | `1.0` | Evaluated strictly at application_timestamp | Binary flag indicating application ip_region differs from customer home region. |
| `tx_count_30d` | `fraud-intelligence` | `transactions` | `30d` | `int64` | `1.0` | tx_timestamp >= application_timestamp - 30d AND tx_timestamp < application_timestamp | Count of customer transactions in trailing 30 days prior to application. |
| `tx_spend_30d` | `credit-risk-data` | `transactions` | `30d` | `float64` | `1.0` | tx_timestamp >= application_timestamp - 30d AND tx_timestamp < application_timestamp | Total transaction spend in trailing 30 days prior to application. |
| `tx_count_90d` | `fraud-intelligence` | `transactions` | `90d` | `int64` | `1.0` | tx_timestamp >= application_timestamp - 90d AND tx_timestamp < application_timestamp | Count of customer transactions in trailing 90 days prior to application. |
| `tx_spend_90d` | `credit-risk-data` | `transactions` | `90d` | `float64` | `1.0` | tx_timestamp >= application_timestamp - 90d AND tx_timestamp < application_timestamp | Total transaction spend in trailing 90 days prior to application. |
| `tx_velocity_ratio_30d_90d` | `fraud-intelligence` | `transactions` | `30d/90d` | `float64` | `1.0` | tx_timestamp < application_timestamp | 30-day transaction rate relative to 90-day monthly baseline (tx_count_30d / (tx_count_90d / 3)). |
| `tx_high_risk_mcc_ratio_90d` | `credit-risk-data` | `transactions` | `90d` | `float64` | `1.0` | tx_timestamp >= application_timestamp - 90d AND tx_timestamp < application_timestamp | Share of 90-day spend in gambling or crypto_exchange merchant categories. |
| `tx_intl_ratio_90d` | `fraud-intelligence` | `transactions` | `90d` | `float64` | `1.0` | tx_timestamp >= application_timestamp - 90d AND tx_timestamp < application_timestamp | Share of 90-day transactions flagged as international. |
| `tx_distinct_devices_90d` | `fraud-intelligence` | `transactions` | `90d` | `int64` | `1.0` | tx_timestamp >= application_timestamp - 90d AND tx_timestamp < application_timestamp | Distinct device identifiers observed across customer transactions in trailing 90 days. |
| `days_since_last_tx` | `fraud-intelligence` | `transactions` | `unbounded_past` | `float64` | `1.0` | tx_timestamp < application_timestamp | Elapsed days between most recent pre-application transaction and application_timestamp (999 if none). |
| `credit_score` | `credit-risk-data` | `credit_bureau_snapshots` | `latest_asof` | `float64` | `1.0` | snapshot_date <= application_timestamp (latest via ROW_NUMBER) | Most recent bureau credit score observed on or before application_timestamp. |
| `credit_utilization` | `credit-risk-data` | `credit_bureau_snapshots` | `latest_asof` | `float64` | `1.0` | snapshot_date <= application_timestamp (latest via ROW_NUMBER) | Most recent bureau revolving credit utilization ratio prior to application. |
| `delinquency_30d_count` | `credit-risk-data` | `credit_bureau_snapshots` | `latest_asof` | `float64` | `1.0` | snapshot_date <= application_timestamp | Count of 30+ DPD delinquencies on latest pre-application bureau snapshot. |
| `delinquency_90d_count` | `credit-risk-data` | `credit_bureau_snapshots` | `latest_asof` | `float64` | `1.0` | snapshot_date <= application_timestamp | Count of 90+ DPD delinquencies on latest pre-application bureau snapshot. |
| `inquiries_6m` | `credit-risk-data` | `credit_bureau_snapshots` | `latest_asof` | `float64` | `1.0` | snapshot_date <= application_timestamp | Hard credit inquiries in trailing 6 months from latest pre-application bureau snapshot. |
| `debt_to_income_ratio` | `credit-risk-data` | `credit_bureau_snapshots, customers` | `latest_asof` | `float64` | `1.0` | snapshot_date <= application_timestamp | Total bureau debt divided by customer annual income. |
| `delinquency_trend_30d` | `credit-risk-data` | `credit_bureau_snapshots` | `snapshot_delta` | `float64` | `1.0` | Both current and lagged snapshots satisfy snapshot_date <= application_timestamp | Change in 30+ DPD count between latest and previous pre-application bureau snapshots (LAG window). |
| `crm_contact_count_90d` | `collections-analytics` | `crm_collections` | `90d` | `int64` | `1.0` | event_timestamp >= application_timestamp - 90d AND event_timestamp < application_timestamp | Count of CRM/collections interactions in trailing 90 days prior to application. |
| `crm_max_severity_90d` | `collections-analytics` | `crm_collections` | `90d` | `int64` | `1.0` | event_timestamp >= application_timestamp - 90d AND event_timestamp < application_timestamp | Maximum collections severity tier (0=none .. 4=hardship) observed in 90d prior to application. |
