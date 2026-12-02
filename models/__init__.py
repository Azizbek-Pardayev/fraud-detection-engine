"""Modeling, evaluation, threshold optimization, ONNX export, and artifact management."""

from models.artifacts import ModelBundle, ModelMetadata, load_model_bundle, save_versioned_artifacts
from models.export_onnx import OnnxBenchmarkResult, benchmark_inference, export_lightgbm_to_onnx
from models.metrics import (
    EvaluationMetrics,
    ThresholdResult,
    classify_decision,
    compute_precision_at_recall,
    evaluate_predictions,
    optimize_thresholds,
    save_pr_curve_plot,
)

__all__ = [
    "EvaluationMetrics",
    "ModelBundle",
    "ModelMetadata",
    "OnnxBenchmarkResult",
    "ThresholdResult",
    "benchmark_inference",
    "classify_decision",
    "compute_precision_at_recall",
    "evaluate_predictions",
    "export_lightgbm_to_onnx",
    "load_model_bundle",
    "optimize_thresholds",
    "save_pr_curve_plot",
    "save_versioned_artifacts",
]
