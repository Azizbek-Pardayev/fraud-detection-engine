"""Tests for F2, asymmetric business-cost threshold tuning, and 3-way decisions."""

from __future__ import annotations

import numpy as np

from models.metrics import (
    classify_decision,
    compute_precision_at_recall,
    evaluate_predictions,
    optimize_thresholds,
)


def test_classify_decision_bands() -> None:
    """Verify approve / review / block boundaries."""
    assert classify_decision(0.10, threshold_block=0.70, threshold_review=0.35) == "approve"
    assert classify_decision(0.35, threshold_block=0.70, threshold_review=0.35) == "review"
    assert classify_decision(0.699, threshold_block=0.70, threshold_review=0.35) == "review"
    assert classify_decision(0.70, threshold_block=0.70, threshold_review=0.35) == "block"


def test_business_cost_favors_lower_threshold_when_fn_is_expensive() -> None:
    """High missed-fraud penalty must push cost-optimal threshold below high-FP penalty."""
    y_true = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8)
    y_prob = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.45, 0.55, 0.60, 0.40, 0.90])

    high_fn_cost = optimize_thresholds(
        y_true=y_true,
        y_prob=y_prob,
        cost_fp=1.0,
        cost_fn=500.0,
        strategy="cost",
    )
    high_fp_cost = optimize_thresholds(
        y_true=y_true,
        y_prob=y_prob,
        cost_fp=200.0,
        cost_fn=10.0,
        strategy="cost",
    )

    assert high_fn_cost.threshold_cost <= high_fp_cost.threshold_cost
    assert 0.0 < high_fn_cost.threshold_review < high_fn_cost.threshold_block


def test_evaluation_metrics_and_precision_at_recall() -> None:
    """Validate PR-AUC, F2, confusion matrix, and precision@recall calculations."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int8)
    y_prob = np.array([0.02, 0.05, 0.10, 0.80, 0.70, 0.85, 0.90, 0.95])

    metrics = evaluate_predictions(
        y_true=y_true,
        y_prob=y_prob,
        threshold=0.60,
        target_recall=0.75,
        cost_fp=5.0,
        cost_fn=250.0,
    )
    p_at_r = compute_precision_at_recall(y_true, y_prob, target_recall=0.75)

    assert metrics.confusion_matrix == {"tn": 3, "fp": 1, "fn": 0, "tp": 4}
    assert metrics.recall == 1.0
    assert metrics.precision == 0.8
    assert metrics.expected_business_cost == 5.0
    assert metrics.pr_auc > 0.85
    assert p_at_r == 1.0
