"""Credit risk and fraud evaluation metrics (AUC, PR-AUC, KS, budget precision/recall, calibration)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Kolmogorov-Smirnov statistic: max(TPR - FPR) across thresholds."""
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def precision_recall_at_budget(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    review_budget_frac: float = 0.05,
) -> tuple[float, float]:
    """Compute precision and recall when reviewing the top-k fraction of highest-risk cases."""
    n = len(y_true)
    if n == 0:
        return 0.0, 0.0
    k = max(1, int(round(n * review_budget_frac)))
    top_idx = np.argsort(-y_prob)[:k]
    tp = int(y_true[top_idx].sum())
    precision = tp / float(k)
    total_pos = int(y_true.sum())
    recall = (tp / float(total_pos)) if total_pos > 0 else 0.0
    return float(precision), float(recall)


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            avg_pred = float(y_prob[mask].mean())
            avg_true = float(y_true[mask].mean())
            ece += (cnt / n) * abs(avg_true - avg_pred)
            bins_info.append(
                {
                    "bin_low": round(float(lo), 2),
                    "bin_high": round(float(hi), 2),
                    "count": cnt,
                    "mean_pred": round(avg_pred, 5),
                    "empirical_rate": round(avg_true, 5),
                }
            )
    return float(ece), bins_info


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    review_budget_frac: float = 0.05,
) -> dict[str, Any]:
    """Compute complete classification, ranking, budget, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

    has_two = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_two else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_two else float(y_true.mean())
    ks = compute_ks_statistic(y_true, y_prob)
    prec_b, rec_b = precision_recall_at_budget(
        y_true, y_prob, review_budget_frac=review_budget_frac
    )
    brier = float(brier_score_loss(y_true, y_prob))
    ece, cal_bins = compute_ece(y_true, y_prob, n_bins=10)

    # Also compute sklearn calibration curve summary
    if has_two and len(y_true) >= 20:
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=5, strategy="quantile")
        cal_curve = [
            {"pred": round(float(p), 5), "true": round(float(t), 5)}
            for p, t in zip(prob_pred, prob_true, strict=True)
        ]
    else:
        cal_curve = []

    return {
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(y_true.mean()), 6),
        "roc_auc": round(roc_auc, 5),
        "pr_auc": round(pr_auc, 5),
        "ks_statistic": round(ks, 5),
        "review_budget_frac": review_budget_frac,
        "precision_at_budget": round(prec_b, 5),
        "recall_at_budget": round(rec_b, 5),
        "brier_score": round(brier, 5),
        "ece": round(ece, 5),
        "calibration_bins": cal_bins,
        "calibration_quantile_curve": cal_curve,
    }
