"""LightGBM training, MLflow tracking, model registry transitions, and evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from risklens.config import get_settings
from risklens.features.doc_generator import get_registered_feature_names, load_feature_registry
from risklens.logging_utils import get_logger
from risklens.models.error_analysis import generate_error_analysis
from risklens.models.leakage import check_for_leakage
from risklens.models.metrics import evaluate_predictions
from risklens.models.split import time_based_split

logger = get_logger(__name__)

GRAPH_FEATURE_NAMES = [
    "graph_component_size",
    "graph_customer_degree",
    "graph_shared_device_count",
    "graph_shared_phone_count",
    "graph_shared_address_count",
    "graph_is_ring_member",
]


def _dataframe_sha256(df: pd.DataFrame) -> str:
    """Compute a deterministic hash over row count and schema/sample for data lineage."""
    h = hashlib.sha256()
    h.update(f"rows={len(df)};cols={list(df.columns)}".encode())
    if len(df) > 0:
        sample = df.head(50).to_json(orient="records").encode("utf-8")
        h.update(sample)
    return h.hexdigest()[:16]


def _configure_mlflow(tracking_uri: str | None = None) -> str:
    settings = get_settings()
    uri = tracking_uri or settings.mlflow_tracking_uri
    if uri.startswith("sqlite:///"):
        db_part = Path(uri.removeprefix("sqlite:///"))
        if not db_part.is_absolute():
            db_part = settings.project_root / db_part
        db_part.parent.mkdir(parents=True, exist_ok=True)
        uri = f"sqlite:///{db_part.as_posix()}"
    mlflow.set_tracking_uri(uri)
    return uri


def _transition_model_stage(
    client: MlflowClient,
    model_name: str,
    version: str,
    promote_to_prod: bool,
) -> str:
    """Assign model registry stage/alias cleanly across MLflow 2.x/3.x."""
    client.set_registered_model_alias(model_name, "staging", version)
    stage_label = "Staging"
    if promote_to_prod:
        client.set_registered_model_alias(model_name, "production", version)
        stage_label = "Production"

    # Also attempt legacy transition_model_version_stage if supported by current MLflow version
    if hasattr(client, "transition_model_version_stage"):
        try:
            client.transition_model_version_stage(
                name=model_name,
                version=version,
                stage=stage_label,
                archive_existing_versions=False,
            )
        except Exception:
            pass
    return stage_label


def train_single_target(
    features_df: pd.DataFrame,
    target_col: str,
    model_name: str,
    feature_cols: list[str],
    allowed_features: set[str],
    artifact_dir: Path,
    tracking_uri: str | None = None,
    review_budget_frac: float = 0.05,
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a LightGBM model with strict time split, leakage check, and MLflow logging."""
    uri = _configure_mlflow(tracking_uri)
    registry = load_feature_registry()
    feature_version = str(registry.get("version", "1.0.0"))
    data_hash = _dataframe_sha256(features_df)

    split = time_based_split(features_df, timestamp_col="application_timestamp")
    check_for_leakage(
        train_df=split.train,
        feature_cols=feature_cols,
        target_col=target_col,
        allowed_features=allowed_features,
        strict=True,
    )

    X_train = split.train[feature_cols].astype(float)
    y_train = split.train[target_col].astype(int).to_numpy()
    X_val = split.val[feature_cols].astype(float)
    y_val = split.val[target_col].astype(int).to_numpy()
    X_test = split.test[feature_cols].astype(float)
    y_test = split.test[target_col].astype(int).to_numpy()

    pos_weight = max(1.0, float((y_train == 0).sum() / max(1, (y_train == 1).sum())))
    params: dict[str, Any] = {
        "objective": "binary",
        "n_estimators": 250,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 25,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": round(min(pos_weight, 15.0), 3),
        "random_state": get_settings().seed,
        "n_jobs": 1 if len(X_train) < 10_000 else -1,
        "verbose": -1,
    }
    if extra_params:
        params.update(extra_params)

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )

    val_prob = np.asarray(model.predict_proba(X_val), dtype=float)[:, 1]
    test_prob = np.asarray(model.predict_proba(X_test), dtype=float)[:, 1]
    val_metrics = evaluate_predictions(y_val, val_prob, review_budget_frac=review_budget_frac)
    test_metrics = evaluate_predictions(y_test, test_prob, review_budget_frac=review_budget_frac)

    model_art_dir = artifact_dir / "models"
    model_art_dir.mkdir(parents=True, exist_ok=True)
    error_report = generate_error_analysis(
        test_df=split.test,
        y_prob=test_prob,
        target_col=target_col,
        output_dir=model_art_dir,
        model_name=model_name,
        review_budget_frac=review_budget_frac,
    )

    importances = dict(
        sorted(
            zip(feature_cols, [int(v) for v in model.feature_importances_], strict=True),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )

    # Save local model artifact bundle for API and drift monitoring
    bundle = {
        "model": model,
        "model_name": model_name,
        "target_col": target_col,
        "feature_cols": feature_cols,
        "feature_version": feature_version,
        "data_hash": data_hash,
        "trained_at": datetime.now(UTC).isoformat(),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    bundle_path = model_art_dir / f"{model_name}.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(bundle, f)

    # Also save test predictions for monitoring baseline
    preds_path = model_art_dir / f"{model_name}_test_scores.parquet"
    pd.DataFrame(
        {
            "application_id": split.test["application_id"].values,
            "y_true": y_test,
            "y_prob": test_prob,
        }
    ).to_parquet(preds_path, index=False)

    # MLflow experiment tracking + model registry
    mlflow.set_experiment(f"risklens-{target_col}")
    registered_model_name = f"risklens-{model_name}"
    with mlflow.start_run(
        run_name=f"{model_name}-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"
    ) as run:
        mlflow.log_params(
            {
                **params,
                "feature_count": len(feature_cols),
                "feature_version": feature_version,
                "data_hash": data_hash,
                "train_rows": len(X_train),
                "val_rows": len(X_val),
                "test_rows": len(X_test),
                "train_end": split.train_end,
                "val_end": split.val_end,
            }
        )
        for prefix, m in [("val", val_metrics), ("test", test_metrics)]:
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(f"{prefix}_{k}", float(v))

        imp_path = model_art_dir / f"{model_name}_feature_importance.json"
        imp_path.write_text(json.dumps(importances, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(imp_path))
        mlflow.log_artifact(str(model_art_dir / f"error_analysis_{model_name}.md"))

        log_kwargs: dict[str, Any] = {
            "sk_model": model,
            "artifact_path": "model",
            "registered_model_name": registered_model_name,
            "pip_requirements": ["lightgbm", "scikit-learn"],
        }
        if hasattr(mlflow.sklearn, "SERIALIZATION_FORMAT_CLOUDPICKLE"):
            log_kwargs["serialization_format"] = mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE
        mlflow.sklearn.log_model(**log_kwargs)
        run_id = run.info.run_id

    client = MlflowClient(tracking_uri=uri)
    versions = client.search_model_versions(f"name='{registered_model_name}'")
    latest_version = str(max(int(v.version) for v in versions))
    promote = test_metrics["roc_auc"] >= 0.65
    stage = _transition_model_stage(
        client, registered_model_name, latest_version, promote_to_prod=promote
    )

    summary = {
        "model_name": model_name,
        "target_col": target_col,
        "mlflow_run_id": run_id,
        "registered_model": registered_model_name,
        "model_version": latest_version,
        "registry_stage": stage,
        "feature_version": feature_version,
        "data_hash": data_hash,
        "feature_count": len(feature_cols),
        "val_metrics": {k: v for k, v in val_metrics.items() if isinstance(v, (int, float))},
        "test_metrics": {k: v for k, v in test_metrics.items() if isinstance(v, (int, float))},
        "top_features": list(importances.items())[:8],
        "weakest_segment": (
            error_report["weakest_segments"][0] if error_report["weakest_segments"] else None
        ),
        "bundle_path": str(bundle_path),
    }
    (model_art_dir / f"{model_name}_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Trained and registered model", extra={"extra_fields": summary})
    return summary


def train_all_models(
    features_path: Path | None = None,
    artifact_dir: Path | None = None,
    tracking_uri: str | None = None,
    include_graph_features: bool = False,
) -> dict[str, Any]:
    """Train both default and fraud LightGBM models and log results."""
    settings = get_settings()
    feat_path = features_path or (settings.resolved_processed_dir / "features.parquet")
    art_dir = artifact_dir or settings.resolved_artifact_dir
    df = pd.read_parquet(feat_path)

    base_features = get_registered_feature_names()
    allowed = set(base_features) | set(GRAPH_FEATURE_NAMES)
    active_features = list(base_features)
    if include_graph_features:
        for gf in GRAPH_FEATURE_NAMES:
            if gf in df.columns:
                active_features.append(gf)

    default_res = train_single_target(
        features_df=df,
        target_col="default_label",
        model_name="default_lgbm",
        feature_cols=base_features,
        allowed_features=allowed,
        artifact_dir=art_dir,
        tracking_uri=tracking_uri,
        review_budget_frac=0.10,
    )
    fraud_model_name = "fraud_lgbm_with_graph" if include_graph_features else "fraud_lgbm_baseline"
    fraud_res = train_single_target(
        features_df=df,
        target_col="fraud_label",
        model_name=fraud_model_name,
        feature_cols=active_features,
        allowed_features=allowed,
        artifact_dir=art_dir,
        tracking_uri=tracking_uri,
        review_budget_frac=0.05,
    )
    return {"default": default_res, "fraud": fraud_res}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RiskLens LightGBM models with MLflow.")
    parser.add_argument("--features-path", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=None)
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--include-graph", action="store_true")
    args = parser.parse_args()
    res = train_all_models(
        features_path=args.features_path,
        artifact_dir=args.artifact_dir,
        tracking_uri=args.tracking_uri,
        include_graph_features=args.include_graph,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
