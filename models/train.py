"""Model training pipeline: Optuna time-series tuning, LightGBM vs CatBoost, ONNX export."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import TimeSeriesSplit

from config.settings import get_settings
from db.models import create_db_engine
from features.offline import compute_offline_features, load_and_compute_from_postgres
from features.schemas import FEATURE_COLUMNS
from models.artifacts import save_versioned_artifacts
from models.export_onnx import benchmark_inference, export_lightgbm_to_onnx
from models.metrics import (
    evaluate_predictions,
    optimize_thresholds,
    save_pr_curve_plot,
)

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def _load_featured_splits(
    source: str,
    data_dir: Path,
    impossible_speed_kmh: float,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load transactions and compute causal point-in-time features before splitting."""
    if source == "postgres":
        settings = get_settings()
        engine = create_db_engine(settings.database_url)
        featured = load_and_compute_from_postgres(
            engine=engine,
            split_group=None,
            impossible_speed_kmh=impossible_speed_kmh,
        )
    else:
        tx_path = data_dir / "transactions.parquet"
        if not tx_path.exists():
            raise FileNotFoundError(
                f"Expected {tx_path}. Run `python -m data.ingest` first."
            )
        raw_df = pd.read_parquet(tx_path)
        featured = compute_offline_features(
            raw_df, impossible_speed_kmh=impossible_speed_kmh
        )

    train_df = featured[featured["split_group"] == "train"].reset_index(drop=True)
    val_df = featured[featured["split_group"] == "val"].reset_index(drop=True)
    test_df = featured[featured["split_group"] == "test"].reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    return train_df, val_df, test_df


def _tune_lightgbm_optuna(
    X_train: np.ndarray,
    y_train: np.ndarray,
    scale_pos_weight: float,
    n_trials: int,
    seed: int,
) -> Dict[str, Any]:
    """Run expanding-window TimeSeriesSplit Optuna search optimizing PR-AUC."""
    tscv = TimeSeriesSplit(n_splits=3)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary",
            "metric": "average_precision",
            "boosting_type": "gbdt",
            "n_estimators": trial.suggest_int("n_estimators", 200, 700),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "scale_pos_weight": trial.suggest_float(
                "scale_pos_weight",
                max(1.0, scale_pos_weight * 0.25),
                max(2.0, scale_pos_weight * 1.25),
            ),
            "random_state": seed,
            "n_jobs": -1,
            "verbose": -1,
        }

        fold_scores = []
        for tr_idx, va_idx in tscv.split(X_train):
            y_va_fold = y_train[va_idx]
            if int(np.sum(y_va_fold)) == 0:
                continue
            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train[tr_idx],
                y_train[tr_idx],
                eval_set=[(X_train[va_idx], y_va_fold)],
                callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
            )
            val_probs = model.predict_proba(X_train[va_idx])[:, 1]
            fold_scores.append(float(average_precision_score(y_va_fold, val_probs)))

        return float(np.mean(fold_scores)) if fold_scores else 0.0

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    logger.info("Optuna best CV PR-AUC: %.5f", study.best_value)
    return dict(study.best_params)


def train_pipeline(
    source: str = "parquet",
    data_dir: Path = Path("artifacts/data"),
    output_dir: Path = Path("artifacts/models"),
    version: str = "v1",
    n_trials: int = 20,
    threshold_strategy: str = "cost",
    seed: int = 42,
) -> Dict[str, Any]:
    """Train LightGBM and CatBoost, tune thresholds, export ONNX, and save artifacts."""
    settings = get_settings()
    train_df, val_df, test_df = _load_featured_splits(
        source=source,
        data_dir=data_dir,
        impossible_speed_kmh=settings.impossible_travel_speed_kmh,
    )

    feature_cols = list(FEATURE_COLUMNS)
    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df["is_fraud"].to_numpy(dtype=np.int8)
    X_val = val_df[feature_cols].to_numpy(dtype=np.float64)
    y_val = val_df["is_fraud"].to_numpy(dtype=np.int8)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int8)

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    logger.info(
        "Splits loaded | train=%d (fraud=%d) | val=%d (fraud=%d) | test=%d (fraud=%d)",
        len(train_df),
        n_pos,
        len(val_df),
        int(np.sum(y_val)),
        len(test_df),
        int(np.sum(y_test)),
    )

    # 1. Optuna hyperparameter optimization on chronological CV folds
    best_params = _tune_lightgbm_optuna(
        X_train=X_train,
        y_train=y_train,
        scale_pos_weight=scale_pos_weight,
        n_trials=n_trials,
        seed=seed,
    )

    lgb_model = lgb.LGBMClassifier(
        objective="binary",
        metric="average_precision",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **best_params,
    )
    lgb_model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    # 2. CatBoost comparison model using balanced class weights
    cb_model = CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        eval_metric="PRAUC",
        auto_class_weights="Balanced",
        random_seed=seed,
        verbose=False,
    )
    cb_model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=50,
        verbose=False,
    )

    # 3. Optimize F2 and business-cost thresholds strictly on chronological validation split
    val_probs_lgb = lgb_model.predict_proba(X_val)[:, 1]
    val_probs_cb = cb_model.predict_proba(X_val)[:, 1]

    thr_lgb = optimize_thresholds(
        y_true=y_val,
        y_prob=val_probs_lgb,
        cost_fp=settings.cost_false_positive,
        cost_fn=settings.cost_missed_fraud,
        review_ratio=settings.review_threshold_ratio,
        strategy=threshold_strategy,
    )
    thr_cb = optimize_thresholds(
        y_true=y_val,
        y_prob=val_probs_cb,
        cost_fp=settings.cost_false_positive,
        cost_fn=settings.cost_missed_fraud,
        review_ratio=settings.review_threshold_ratio,
        strategy=threshold_strategy,
    )

    # 4. Evaluate both models on untouched chronological test set
    test_probs_lgb = lgb_model.predict_proba(X_test)[:, 1]
    test_probs_cb = cb_model.predict_proba(X_test)[:, 1]

    test_metrics_lgb = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs_lgb,
        threshold=thr_lgb.threshold_block,
        target_recall=settings.target_recall,
        cost_fp=settings.cost_false_positive,
        cost_fn=settings.cost_missed_fraud,
    )
    test_metrics_cb = evaluate_predictions(
        y_true=y_test,
        y_prob=test_probs_cb,
        threshold=thr_cb.threshold_block,
        target_recall=settings.target_recall,
        cost_fp=settings.cost_false_positive,
        cost_fn=settings.cost_missed_fraud,
    )

    # 5. Export ONNX and benchmark latency vs native LightGBM
    version_dir = output_dir / version
    version_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = version_dir / "model.onnx"
    onnx_bench_dict: Dict[str, Any] = {}
    onnx_enabled = False

    try:
        export_lightgbm_to_onnx(
            lgb_model=lgb_model,
            n_features=len(feature_cols),
            output_path=onnx_path,
        )
        bench = benchmark_inference(
            lgb_model=lgb_model,
            onnx_path=onnx_path,
            sample_X=X_test[: min(256, len(X_test))],
            n_iters=1_000,
        )
        onnx_bench_dict = bench.to_dict()
        onnx_enabled = bench.max_abs_prob_diff < 1e-4
        logger.info(
            "ONNX benchmark | lgbm_p95=%.4f ms | onnx_p95=%.4f ms | speedup=%.2fx | diff=%.2e",
            bench.lgbm_p95_ms,
            bench.onnx_p95_ms,
            bench.speedup_p95,
            bench.max_abs_prob_diff,
        )
    except Exception as exc:
        logger.warning("ONNX export/benchmark skipped: %s", exc)

    # 6. Persist PR curve plot, CatBoost comparison, and versioned LightGBM artifacts
    save_pr_curve_plot(
        model_scores={
            "LightGBM (Primary)": (test_probs_lgb, test_metrics_lgb.pr_auc),
            "CatBoost (Comparison)": (test_probs_cb, test_metrics_cb.pr_auc),
        },
        y_true=y_test,
        output_path=version_dir / "pr_curve.png",
    )
    joblib.dump(cb_model, version_dir / "catboost_comparison.joblib")

    report = {
        "lightgbm_test": test_metrics_lgb.to_dict(),
        "catboost_test": test_metrics_cb.to_dict(),
        "thresholds_val": thr_lgb.to_dict(),
        "catboost_thresholds_val": thr_cb.to_dict(),
        "best_lgbm_params": best_params,
        "onnx_benchmark": onnx_bench_dict,
    }
    save_versioned_artifacts(
        artifact_dir=output_dir,
        version=version,
        model=lgb_model,
        model_type="lightgbm",
        threshold_block=thr_lgb.threshold_block,
        threshold_review=thr_lgb.threshold_review,
        threshold_f2=thr_lgb.threshold_f2,
        threshold_cost=thr_lgb.threshold_cost,
        metrics=report,
        onnx_enabled=onnx_enabled,
    )
    (version_dir / "evaluation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    logger.info(
        "Test Results | LightGBM PR-AUC=%.4f ROC-AUC=%.4f F2=%.4f | CatBoost PR-AUC=%.4f ROC-AUC=%.4f F2=%.4f",
        test_metrics_lgb.pr_auc,
        test_metrics_lgb.roc_auc,
        test_metrics_lgb.f2,
        test_metrics_cb.pr_auc,
        test_metrics_cb.roc_auc,
        test_metrics_cb.f2,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fraud detection models.")
    parser.add_argument("--source", choices=["parquet", "postgres"], default="parquet")
    parser.add_argument("--data-dir", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--version", type=str, default="v1")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument(
        "--threshold-strategy",
        choices=["cost", "f2"],
        default="cost",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    train_pipeline(
        source=args.source,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        version=args.version,
        n_trials=args.n_trials,
        threshold_strategy=args.threshold_strategy,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
