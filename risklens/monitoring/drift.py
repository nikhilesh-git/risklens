"""PSI/KS drift checks, anomaly checks, simulated drifted batch, and HTML/Markdown reports."""

from __future__ import annotations

import argparse
import html
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from risklens.config import get_settings
from risklens.features.doc_generator import get_registered_feature_names
from risklens.logging_utils import get_logger
from risklens.models.split import time_based_split

logger = get_logger(__name__)


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) using expected distribution quantile bins."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    exp_pct = np.clip(exp_counts / max(1, len(exp)), 1e-6, None)
    act_pct = np.clip(act_counts / max(1, len(act)), 1e-6, None)
    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 6)


def compute_ks(expected: np.ndarray, actual: np.ndarray) -> tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and p-value."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0, 1.0
    res = ks_2samp(exp, act)
    return round(float(res.statistic), 6), round(float(res.pvalue), 6)


def check_data_anomalies(df: pd.DataFrame, feature_cols: list[str]) -> list[dict[str, Any]]:
    """Detect missingness spikes and domain-range violations in an inference batch."""
    anomalies: list[dict[str, Any]] = []
    n = len(df)
    if n == 0:
        anomalies.append(
            {"check": "row_count", "severity": "alert", "detail": "Batch is empty (0 rows)"}
        )
        return anomalies

    for col in feature_cols:
        if col not in df.columns:
            anomalies.append(
                {"check": f"missing_col:{col}", "severity": "alert", "detail": "Column absent"}
            )
            continue
        null_rate = float(df[col].isna().mean())
        if null_rate > 0.01:
            anomalies.append(
                {
                    "check": f"null_rate:{col}",
                    "severity": "alert",
                    "detail": f"Null rate {null_rate:.2%} > 1.00%",
                }
            )

    if "credit_score" in df.columns:
        bad_cs = int(((df["credit_score"] < 300) | (df["credit_score"] > 850)).sum())
        if bad_cs > 0:
            anomalies.append(
                {
                    "check": "domain:credit_score",
                    "severity": "alert",
                    "detail": f"{bad_cs} rows outside [300, 850]",
                }
            )

    if "loan_amount" in df.columns:
        bad_la = int((df["loan_amount"] <= 0).sum())
        if bad_la > 0:
            anomalies.append(
                {
                    "check": "domain:loan_amount",
                    "severity": "alert",
                    "detail": f"{bad_la} rows with loan_amount <= 0",
                }
            )
    return anomalies


def simulate_drifted_batch(reference_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Create a realistic macro + fraud-surge drifted batch to verify alert triggering."""
    rng = np.random.default_rng(seed)
    drifted = reference_df.copy()
    drifted["credit_score"] = np.clip(
        drifted["credit_score"] - 65.0 + rng.normal(0, 12, len(drifted)), 300.0, 850.0
    )
    drifted["credit_utilization"] = np.clip(drifted["credit_utilization"] + 0.24, 0.01, 0.99)
    drifted["inquiries_6m"] = drifted["inquiries_6m"] + 2.0
    drifted["tx_count_30d"] = drifted["tx_count_30d"] + 3
    drifted["tx_high_risk_mcc_ratio_90d"] = np.clip(
        drifted["tx_high_risk_mcc_ratio_90d"] * 2.5 + 0.12, 0.0, 1.0
    )
    drifted["loan_amount"] = drifted["loan_amount"] * 1.35
    drifted["loan_to_income_ratio"] = drifted["loan_amount"] / np.maximum(
        drifted["income_annual"], 1.0
    )
    return drifted


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_cols: list[str],
    model_bundle_path: Path | None = None,
    psi_warn: float = 0.10,
    psi_alert: float = 0.25,
    ks_alert: float = 0.15,
) -> dict[str, Any]:
    """Compute per-feature PSI/KS, score distribution drift, and anomaly checks."""
    feature_drift: list[dict[str, Any]] = []
    alert_features: list[str] = []

    for col in feature_cols:
        exp_vals = pd.to_numeric(reference_df[col], errors="coerce").to_numpy(dtype=float)
        act_vals = pd.to_numeric(current_df[col], errors="coerce").to_numpy(dtype=float)
        psi = compute_psi(exp_vals, act_vals)
        ks_stat, ks_p = compute_ks(exp_vals, act_vals)
        if psi >= psi_alert or (ks_stat >= ks_alert and ks_p < 0.01):
            status = "alert"
            alert_features.append(col)
        elif psi >= psi_warn:
            status = "warning"
        else:
            status = "ok"

        feature_drift.append(
            {
                "feature": col,
                "psi": psi,
                "ks_stat": ks_stat,
                "ks_pvalue": ks_p,
                "ref_mean": round(float(np.nanmean(exp_vals)), 4),
                "cur_mean": round(float(np.nanmean(act_vals)), 4),
                "status": status,
            }
        )

    score_drift: dict[str, Any] = {"evaluated": False}
    if model_bundle_path is not None and model_bundle_path.exists():
        with model_bundle_path.open("rb") as f:
            bundle = pickle.load(f)
        m_cols = bundle["feature_cols"]
        ref_scores = bundle["model"].predict_proba(reference_df[m_cols])[:, 1]
        cur_scores = bundle["model"].predict_proba(current_df[m_cols])[:, 1]
        s_psi = compute_psi(ref_scores, cur_scores)
        s_ks, s_p = compute_ks(ref_scores, cur_scores)
        s_status = (
            "alert"
            if (s_psi >= psi_alert or (s_ks >= ks_alert and s_p < 0.01))
            else ("warning" if s_psi >= psi_warn else "ok")
        )
        score_drift = {
            "evaluated": True,
            "model_name": bundle["model_name"],
            "psi": s_psi,
            "ks_stat": s_ks,
            "ks_pvalue": s_p,
            "ref_mean_score": round(float(np.mean(ref_scores)), 5),
            "cur_mean_score": round(float(np.mean(cur_scores)), 5),
            "status": s_status,
        }

    anomalies = check_data_anomalies(current_df, feature_cols)
    alert_triggered = bool(
        alert_features
        or score_drift.get("status") == "alert"
        or any(a["severity"] == "alert" for a in anomalies)
    )

    feature_drift.sort(key=lambda r: r["psi"], reverse=True)
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "ref_rows": int(len(reference_df)),
        "cur_rows": int(len(current_df)),
        "alert_triggered": alert_triggered,
        "alert_feature_count": len(alert_features),
        "alert_features": alert_features,
        "score_drift": score_drift,
        "anomalies": anomalies,
        "feature_drift": feature_drift,
    }


def write_drift_reports(
    report: dict[str, Any], output_dir: Path, prefix: str = "drift_report"
) -> tuple[Path, Path]:
    """Write Markdown and HTML drift monitoring reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / f"{prefix}.md"
    html_path = output_dir / f"{prefix}.html"

    sd = report["score_drift"]
    md_lines = [
        "# RiskLens Drift & Anomaly Monitoring Report",
        "",
        f"- **Generated At**: `{report['generated_at']}`",
        f"- **Reference Rows**: {report['ref_rows']:,} | **Current Rows**: {report['cur_rows']:,}",
        f"- **Alert Triggered**: `{report['alert_triggered']}` ({report['alert_feature_count']} drifted features)",
        "",
        "## Score Distribution Drift",
        "",
    ]
    if sd.get("evaluated"):
        md_lines.append(
            f"- Model `{sd['model_name']}`: PSI=`{sd['psi']:.4f}`, KS=`{sd['ks_stat']:.4f}` "
            f"(p=`{sd['ks_pvalue']:.4g}`), mean score `{sd['ref_mean_score']:.4f}` -> `{sd['cur_mean_score']:.4f}`, "
            f"status=`{sd['status']}`"
        )
    else:
        md_lines.append("- Model score drift not evaluated (no model bundle found).")

    md_lines.extend(
        [
            "",
            "## Feature Drift (Sorted by PSI)",
            "",
            "| Feature | PSI | KS Stat | KS p-value | Ref Mean | Cur Mean | Status |",
            "| --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for r in report["feature_drift"]:
        md_lines.append(
            f"| `{r['feature']}` | {r['psi']:.4f} | {r['ks_stat']:.4f} | {r['ks_pvalue']:.4g} | "
            f"{r['ref_mean']:.4f} | {r['cur_mean']:.4f} | `{r['status']}` |"
        )
    md_lines.append("")
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # Simple clean standalone HTML report
    rows_html = "\n".join(
        f"<tr><td><code>{html.escape(r['feature'])}</code></td>"
        f"<td>{r['psi']:.4f}</td><td>{r['ks_stat']:.4f}</td><td>{r['ks_pvalue']:.4g}</td>"
        f"<td>{r['ref_mean']:.4f}</td><td>{r['cur_mean']:.4f}</td>"
        f"<td><strong>{html.escape(r['status'].upper())}</strong></td></tr>"
        for r in report["feature_drift"]
    )
    score_html = (
        f"<p><strong>Model {html.escape(str(sd['model_name']))}:</strong> PSI={sd['psi']:.4f}, "
        f"KS={sd['ks_stat']:.4f} (p={sd['ks_pvalue']:.4g}), mean {sd['ref_mean_score']:.4f} &rarr; "
        f"{sd['cur_mean_score']:.4f} [<strong>{html.escape(str(sd['status']).upper())}</strong>]</p>"
        if sd.get("evaluated")
        else "<p>Model score drift skipped.</p>"
    )
    html_doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>RiskLens Drift Report</title>
<style>body{{font-family:system-ui,sans-serif;margin:2rem;color:#111}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ddd;padding:6px 10px;text-align:left}}th{{background:#f4f6f8}}</style>
</head><body>
<h1>RiskLens Drift &amp; Anomaly Report</h1>
<p>Alert Triggered: <strong>{report['alert_triggered']}</strong> | Reference rows: {report['ref_rows']} | Current rows: {report['cur_rows']}</p>
<h2>Score Distribution Drift</h2>{score_html}
<h2>Feature Drift</h2>
<table><thead><tr><th>Feature</th><th>PSI</th><th>KS Stat</th><th>KS p-value</th><th>Ref Mean</th><th>Cur Mean</th><th>Status</th></tr></thead>
<tbody>{rows_html}</tbody></table></body></html>"""
    html_path.write_text(html_doc, encoding="utf-8")
    return md_path, html_path


def run_monitoring_pipeline(
    features_path: Path | None = None,
    artifact_dir: Path | None = None,
) -> dict[str, Any]:
    """Run baseline vs simulated-drifted batch comparison and write drift reports."""
    settings = get_settings()
    feat_path = features_path or (settings.resolved_processed_dir / "features_with_graph.parquet")
    if not feat_path.exists():
        feat_path = settings.resolved_processed_dir / "features.parquet"
    art_dir = artifact_dir or settings.resolved_artifact_dir
    mon_dir = art_dir / "monitoring"
    mon_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(feat_path)
    split = time_based_split(df)
    ref_df = split.train
    clean_cur_df = split.test
    drifted_cur_df = simulate_drifted_batch(split.test, seed=settings.seed)

    feature_cols = [c for c in get_registered_feature_names() if c in df.columns]
    bundle_path = art_dir / "models" / "default_lgbm.pkl"

    clean_report = evaluate_drift(ref_df, clean_cur_df, feature_cols, model_bundle_path=bundle_path)
    drifted_report = evaluate_drift(
        ref_df, drifted_cur_df, feature_cols, model_bundle_path=bundle_path
    )

    write_drift_reports(clean_report, mon_dir, prefix="drift_report_clean")
    md_path, html_path = write_drift_reports(drifted_report, mon_dir, prefix="drift_report")

    summary = {
        "clean_batch_alert": clean_report["alert_triggered"],
        "drifted_batch_alert": drifted_report["alert_triggered"],
        "drifted_alert_feature_count": drifted_report["alert_feature_count"],
        "drifted_top_features": drifted_report["feature_drift"][:5],
        "drifted_score_drift": drifted_report["score_drift"],
        "report_md": str(md_path),
        "report_html": str(html_path),
    }
    (mon_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Drift monitoring pipeline complete", extra={"extra_fields": summary})
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RiskLens drift and anomaly monitoring.")
    parser.add_argument("--features-path", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()
    summary = run_monitoring_pipeline(
        features_path=args.features_path, artifact_dir=args.artifact_dir
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
