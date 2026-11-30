"""Automated data leakage detection for RiskLens training pipelines."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

BANNED_LEAKAGE_PREFIXES = ("post_app_", "post_", "recovery_", "outcome_", "chargeoff_", "label_")


class DataLeakageError(RuntimeError):
    """Raised when automated leakage checks detect post-application or target leakage."""


@dataclass
class LeakageFinding:
    feature: str
    reason: str
    metric_value: float | None = None


@dataclass
class LeakageReport:
    passed: bool
    checked_features: int
    findings: list[LeakageFinding] = field(default_factory=list)


def check_for_leakage(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    allowed_features: Iterable[str] | None = None,
    auc_threshold: float = 0.90,
    corr_threshold: float = 0.70,
    strict: bool = True,
) -> LeakageReport:
    """Detect post-application, unregistered, or abnormally target-correlated features."""
    findings: list[LeakageFinding] = []
    allowed_set = set(allowed_features) if allowed_features is not None else None
    y = train_df[target_col].to_numpy(dtype=int)
    pos_count = int((y == 1).sum())
    has_enough_pos = len(np.unique(y)) == 2 and pos_count >= 15

    for col in feature_cols:
        # 1. Explicit post-event naming guard
        lower = col.lower()
        if any(lower.startswith(prefix) for prefix in BANNED_LEAKAGE_PREFIXES):
            findings.append(
                LeakageFinding(
                    feature=col,
                    reason=f"Matches banned post-application prefix ({BANNED_LEAKAGE_PREFIXES})",
                )
            )
            continue

        # 2. Registry allowlist guard
        if allowed_set is not None and col not in allowed_set:
            findings.append(
                LeakageFinding(
                    feature=col,
                    reason="Feature is not registered in approved feature registry allowlist",
                )
            )

        # 3. Statistical univariate AUC & correlation screen (requires >= 15 positives to avoid small-sample noise)
        vals = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if np.std(vals) > 1e-12 and has_enough_pos:
            corr = abs(float(np.corrcoef(vals, y)[0, 1]))
            auc = float(roc_auc_score(y, vals))
            auc_sym = max(auc, 1.0 - auc)
            if corr >= corr_threshold or auc_sym >= auc_threshold:
                findings.append(
                    LeakageFinding(
                        feature=col,
                        reason=(
                            f"Suspicious univariate target separation "
                            f"(auc={auc_sym:.4f}, |corr|={corr:.4f})"
                        ),
                        metric_value=max(auc_sym, corr),
                    )
                )

    report = LeakageReport(
        passed=len(findings) == 0,
        checked_features=len(feature_cols),
        findings=findings,
    )
    if strict and not report.passed:
        details = "; ".join(f"{f.feature}: {f.reason}" for f in findings)
        raise DataLeakageError(f"Automated leakage check failed: {details}")
    return report
