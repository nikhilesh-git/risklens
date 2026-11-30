-- Point-in-time feature engineering query (PostgreSQL 16 native).
-- Computes joins, rolling 30d/90d aggregations, velocity, recency, and window LAG delinquency trends.

WITH bureau_with_trend AS (
    SELECT
        b.customer_id,
        b.snapshot_date::timestamptz AS snapshot_ts,
        b.credit_score,
        b.credit_utilization,
        b.delinquency_30d_count,
        b.delinquency_90d_count,
        b.inquiries_6m,
        b.total_debt,
        COALESCE(
            b.delinquency_30d_count - LAG(b.delinquency_30d_count) OVER (
                PARTITION BY b.customer_id
                ORDER BY b.snapshot_date::timestamptz ASC, b.snapshot_id ASC
            ),
            0.0
        ) AS delinquency_trend_30d
    FROM credit_bureau_snapshots b
),
latest_bureau AS (
    SELECT
        a.application_id,
        bt.credit_score,
        bt.credit_utilization,
        bt.delinquency_30d_count,
        bt.delinquency_90d_count,
        bt.inquiries_6m,
        bt.total_debt,
        bt.delinquency_trend_30d,
        ROW_NUMBER() OVER (
            PARTITION BY a.application_id
            ORDER BY bt.snapshot_ts DESC
        ) AS rn
    FROM loan_applications a
    INNER JOIN bureau_with_trend bt
        ON a.customer_id = bt.customer_id
        AND bt.snapshot_ts <= a.application_timestamp::timestamptz
),
tx_agg AS (
    SELECT
        a.application_id,
        COUNT(CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '30 days'
            THEN 1 END
        ) AS tx_count_30d,
        COALESCE(SUM(CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '30 days'
            THEN t.amount ELSE 0.0 END
        ), 0.0) AS tx_spend_30d,
        COUNT(CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '90 days'
            THEN 1 END
        ) AS tx_count_90d,
        COALESCE(SUM(CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '90 days'
            THEN t.amount ELSE 0.0 END
        ), 0.0) AS tx_spend_90d,
        COALESCE(SUM(CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '90 days'
                 AND t.merchant_category IN ('gambling', 'crypto_exchange')
            THEN t.amount ELSE 0.0 END
        ), 0.0) AS tx_high_risk_spend_90d,
        COALESCE(SUM(CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '90 days'
                 AND t.is_international = 1
            THEN 1 ELSE 0 END
        ), 0) AS tx_intl_count_90d,
        COUNT(DISTINCT CASE
            WHEN t.tx_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '90 days'
            THEN t.device_id END
        ) AS tx_distinct_devices_90d,
        COALESCE(
            EXTRACT(EPOCH FROM (a.application_timestamp::timestamptz - MAX(t.tx_timestamp::timestamptz))) / 86400.0,
            999.0
        ) AS days_since_last_tx
    FROM loan_applications a
    LEFT JOIN transactions t
        ON a.customer_id = t.customer_id
        AND t.tx_timestamp::timestamptz < a.application_timestamp::timestamptz
    GROUP BY a.application_id, a.application_timestamp
),
crm_agg AS (
    SELECT
        a.application_id,
        COUNT(m.record_id) AS crm_contact_count_90d,
        COALESCE(MAX(
            CASE m.collections_stage
                WHEN 'none' THEN 0
                WHEN 'early_reminder' THEN 1
                WHEN 'dpd_30' THEN 2
                WHEN 'dpd_60' THEN 3
                WHEN 'hardship' THEN 4
                ELSE 0
            END
        ), 0) AS crm_max_severity_90d
    FROM loan_applications a
    LEFT JOIN crm_collections m
        ON a.customer_id = m.customer_id
        AND m.event_timestamp::timestamptz >= a.application_timestamp::timestamptz - INTERVAL '90 days'
        AND m.event_timestamp::timestamptz < a.application_timestamp::timestamptz
    GROUP BY a.application_id
)
SELECT
    a.application_id,
    a.customer_id,
    a.application_timestamp,
    a.default_label,
    a.fraud_label,
    c.income_annual,
    a.loan_amount,
    a.loan_term_months,
    a.loan_amount / GREATEST(c.income_annual, 1.0) AS loan_to_income_ratio,
    CASE WHEN a.ip_region <> c.region THEN 1 ELSE 0 END AS ip_region_mismatch,
    COALESCE(tx.tx_count_30d, 0) AS tx_count_30d,
    COALESCE(tx.tx_spend_30d, 0.0) AS tx_spend_30d,
    COALESCE(tx.tx_count_90d, 0) AS tx_count_90d,
    COALESCE(tx.tx_spend_90d, 0.0) AS tx_spend_90d,
    CASE
        WHEN COALESCE(tx.tx_count_90d, 0) = 0 THEN 0.0
        ELSE COALESCE(tx.tx_count_30d, 0) / (tx.tx_count_90d / 3.0)
    END AS tx_velocity_ratio_30d_90d,
    CASE
        WHEN COALESCE(tx.tx_spend_90d, 0.0) <= 0.0 THEN 0.0
        ELSE tx.tx_high_risk_spend_90d / tx.tx_spend_90d
    END AS tx_high_risk_mcc_ratio_90d,
    CASE
        WHEN COALESCE(tx.tx_count_90d, 0) = 0 THEN 0.0
        ELSE (tx.tx_intl_count_90d * 1.0) / tx.tx_count_90d
    END AS tx_intl_ratio_90d,
    COALESCE(tx.tx_distinct_devices_90d, 0) AS tx_distinct_devices_90d,
    COALESCE(tx.days_since_last_tx, 999.0) AS days_since_last_tx,
    COALESCE(lb.credit_score, 650.0) AS credit_score,
    COALESCE(lb.credit_utilization, 0.35) AS credit_utilization,
    COALESCE(lb.delinquency_30d_count, 0.0) AS delinquency_30d_count,
    COALESCE(lb.delinquency_90d_count, 0.0) AS delinquency_90d_count,
    COALESCE(lb.inquiries_6m, 0.0) AS inquiries_6m,
    COALESCE(lb.total_debt, 0.0) / GREATEST(c.income_annual, 1.0) AS debt_to_income_ratio,
    COALESCE(lb.delinquency_trend_30d, 0.0) AS delinquency_trend_30d,
    COALESCE(crm.crm_contact_count_90d, 0) AS crm_contact_count_90d,
    COALESCE(crm.crm_max_severity_90d, 0) AS crm_max_severity_90d
FROM loan_applications a
INNER JOIN customers c
    ON a.customer_id = c.customer_id
LEFT JOIN latest_bureau lb
    ON a.application_id = lb.application_id AND lb.rn = 1
LEFT JOIN tx_agg tx
    ON a.application_id = tx.application_id
LEFT JOIN crm_agg crm
    ON a.application_id = crm.application_id
ORDER BY a.application_timestamp ASC, a.application_id ASC;
