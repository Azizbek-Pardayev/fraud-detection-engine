"""Fast TreeExplainer SHAP attribution for flagged card transactions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence

import numpy as np
import shap

from features.schemas import FEATURE_COLUMNS


@dataclass(frozen=True)
class ShapContribution:
    """Single feature attribution entry for compliance auditing."""

    feature: str
    value: float
    shap_value: float
    direction: str

    def to_dict(self) -> Dict[str, Any]:
        """Serialize contribution to JSON-safe dictionary."""
        return asdict(self)


class FraudShapExplainer:
    """Thread-safe SHAP TreeExplainer wrapper initialized once at API startup."""

    def __init__(
        self,
        model: Any,
        feature_columns: Sequence[str] = FEATURE_COLUMNS,
    ) -> None:
        self.feature_columns = list(feature_columns)
        # TreeExplainer works directly on the underlying LightGBM booster/estimator.
        target_model = getattr(model, "booster_", model)
        self.explainer = shap.TreeExplainer(target_model)

    @staticmethod
    def _normalize_shap_row(raw_values: Any) -> np.ndarray:
        """Handle list, 2D, and 3D SHAP outputs across LightGBM/SHAP versions."""
        if isinstance(raw_values, list):
            # Binary classifier returning [class_0_array, class_1_array]
            pos_values = np.asarray(raw_values[-1], dtype=np.float64)
            return pos_values[0] if pos_values.ndim == 2 else pos_values

        arr = np.asarray(raw_values, dtype=np.float64)
        if arr.ndim == 3:
            # Shape (1, n_features, 2) -> positive class index 1
            return arr[0, :, -1]
        if arr.ndim == 2:
            return arr[0]
        return arr.ravel()

    def explain_single(
        self,
        feature_row: np.ndarray,
        top_k: int = 5,
    ) -> List[ShapContribution]:
        """Return the top-k SHAP drivers for a single scored transaction.

        Prioritizes risk-increasing contributors (shap_value > 0) so compliance
        analysts immediately see why a transaction was flagged, then fills any
        remaining slots by absolute magnitude.
        """
        row = np.asarray(feature_row, dtype=np.float64)
        if row.ndim == 1:
            row = row.reshape(1, -1)

        raw_shap = self.explainer.shap_values(row)
        shap_vec = self._normalize_shap_row(raw_shap)
        val_vec = row[0]

        contributions = [
            ShapContribution(
                feature=self.feature_columns[idx],
                value=float(val_vec[idx]),
                shap_value=float(shap_vec[idx]),
                direction="increases_risk" if shap_vec[idx] >= 0.0 else "decreases_risk",
            )
            for idx in range(len(self.feature_columns))
        ]

        positive = sorted(
            (c for c in contributions if c.shap_value > 0.0),
            key=lambda c: c.shap_value,
            reverse=True,
        )
        non_positive = sorted(
            (c for c in contributions if c.shap_value <= 0.0),
            key=lambda c: abs(c.shap_value),
            reverse=True,
        )
        ordered = positive + non_positive
        return ordered[:top_k]
