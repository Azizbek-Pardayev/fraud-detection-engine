"""Explainability package: SHAP attribution, deterministic templates, and async LLM polishing."""

from explainability.llm_polisher import AsyncCompliancePolisher
from explainability.reason_templates import (
    ComplianceExplanation,
    build_compliance_explanation,
    format_feature_reason,
)
from explainability.shap_explainer import FraudShapExplainer, ShapContribution

__all__ = [
    "AsyncCompliancePolisher",
    "ComplianceExplanation",
    "FraudShapExplainer",
    "ShapContribution",
    "build_compliance_explanation",
    "format_feature_reason",
]
