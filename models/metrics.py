"""Evaluation metrics, F2 / business-cost threshold optimization, and PR curve plotting."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Literal, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)

DecisionType = Literal["approve", "review", "block"]


@dataclass(frozen=True)
class EvaluationMetrics:
    """Comprehensive fraud model evaluation metrics for extreme class imbalance."""

    pr_auc: float
    roc_auc: float
    f2: float
    precision: float
    recall: float
    precision_at_target_recall: float
    target_recall: float
    expected_business_cost: float
    threshold: float
    confusion_matrix: Dict[str, int]

    def to_dict(self) -> Dict[str, object]:
        """Serialize metrics to a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ThresholdResult:
    """Optimal thresholds derived on the chronological validation split."""

    threshold_f2: float
    f2_at_threshold_f2: float
    threshold_cost: float
    min_business_cost: float
    threshold_block: float
    threshold_review: float
    cost_false_positive: float
    cost_missed_fraud: float
    strategy: str

    def to_dict(self) -> Dict[str, object]:
        """Serialize threshold configuration to a JSON-safe dictionary."""
        return asdict(self)


def classify_decision(
    fraud_probability: float,
    threshold_block: float,
    threshold_review: float,
) -> DecisionType:
    """Map calibrated fraud probability to approve / review / block decision."""
    if fraud_probability >= threshold_block:
        return "block"
    if fraud_probability >= threshold_review:
        return "review"
    return "approve"


def compute_precision_at_recall(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = 0.85,
) -> float:
    """Return the highest precision achievable while maintaining recall >= target_recall."""
    if len(y_true) == 0 or int(np.sum(y_true)) == 0:
        return 0.0
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    valid = precisions[recalls >= target_recall]
    if len(valid) == 0:
        return 0.0
    return float(np.max(valid))


def compute_business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fp: float = 5.0,
    cost_fn: float = 250.0,
) -> float:
    """Compute total asymmetric fraud cost: FP * cost_fp + FN * cost_fn."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    _ = tn, tp
    return float(fp * cost_fp + fn * cost_fn)


def optimize_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fp: float = 5.0,
    cost_fn: float = 250.0,
    review_ratio: float = 0.5,
    strategy: str = "cost",
) -> ThresholdResult:
    """Find F2-optimal and business-cost-optimal thresholds on validation predictions.

    Why both:
      - F2-score weights recall 4x higher than precision, useful when missed fraud
        is far worse than customer friction.
      - Business-cost optimization directly minimizes FP * cost_fp + FN * cost_fn
        in currency units.
    """
    if strategy not in {"cost", "f2"}:
        raise ValueError(f"Unsupported threshold strategy: {strategy}")

    _, _, pr_thresholds = precision_recall_curve(y_true, y_prob)
    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.99, 99),
                pr_thresholds[np.linspace(0, max(len(pr_thresholds) - 1, 0), min(len(pr_thresholds), 250), dtype=int)]
                if len(pr_thresholds) > 0
                else np.array([0.5]),
            ]
        )
    )
    grid = grid[(grid > 0.0) & (grid < 1.0)]
    if len(grid) == 0:
        grid = np.array([0.5])

    best_f2 = -1.0
    best_f2_thr = 0.5
    best_cost = float("inf")
    best_cost_thr = 0.5

    for thr in grid:
        preds = (y_prob >= thr).astype(np.int8)
        f2_val = float(fbeta_score(y_true, preds, beta=2.0, zero_division=0))
        cost_val = compute_business_cost(y_true, preds, cost_fp=cost_fp, cost_fn=cost_fn)

        if f2_val > best_f2:
            best_f2 = f2_val
            best_f2_thr = float(thr)
        if cost_val < best_cost:
            best_cost = cost_val
            best_cost_thr = float(thr)

    threshold_block = best_cost_thr if strategy == "cost" else best_f2_thr
    threshold_review = float(np.clip(threshold_block * review_ratio, 0.005, threshold_block))

    return ThresholdResult(
        threshold_f2=best_f2_thr,
        f2_at_threshold_f2=best_f2,
        threshold_cost=best_cost_thr,
        min_business_cost=best_cost,
        threshold_block=threshold_block,
        threshold_review=threshold_review,
        cost_false_positive=cost_fp,
        cost_missed_fraud=cost_fn,
        strategy=strategy,
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    target_recall: float = 0.85,
    cost_fp: float = 5.0,
    cost_fn: float = 250.0,
) -> EvaluationMetrics:
    """Compute full suite of imbalanced classification and business-cost metrics."""
    y_pred = (y_prob >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    pr_auc = float(average_precision_score(y_true, y_prob)) if int(np.sum(y_true)) > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) > 1
        else 0.0
    )
    f2 = float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0))
    p_at_r = compute_precision_at_recall(y_true, y_prob, target_recall=target_recall)
    cost = float(fp * cost_fp + fn * cost_fn)

    return EvaluationMetrics(
        pr_auc=pr_auc,
        roc_auc=roc_auc,
        f2=f2,
        precision=precision,
        recall=recall,
        precision_at_target_recall=p_at_r,
        target_recall=target_recall,
        expected_business_cost=cost,
        threshold=float(threshold),
        confusion_matrix={
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    )


def save_pr_curve_plot(
    model_scores: Dict[str, Tuple[np.ndarray, float]],
    y_true: np.ndarray,
    output_path: Path,
) -> Path:
    """Save a Precision-Recall curve plot comparing candidate models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=150)

    baseline = float(np.mean(y_true)) if len(y_true) > 0 else 0.0
    ax.axhline(
        y=baseline,
        color="#64748b",
        linestyle="--",
        linewidth=1.2,
        label=f"Baseline Fraud Rate ({baseline:.4f})",
    )

    palette = ["#0f766e", "#b45309", "#1d4ed8", "#be123c"]
    for idx, (model_name, (y_prob, pr_auc)) in enumerate(model_scores.items()):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ax.plot(
            recall,
            precision,
            linewidth=2.0,
            color=palette[idx % len(palette)],
            label=f"{model_name} (PR-AUC = {pr_auc:.4f})",
        )

    ax.set_title("Precision-Recall Curve on Chronological Test Split", fontsize=12)
    ax.set_xlabel("Recall (Fraud Capture Rate)", fontsize=10)
    ax.set_ylabel("Precision", fontsize=10)
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
