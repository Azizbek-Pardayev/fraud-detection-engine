"""Deterministic compliance template engine converting SHAP drivers to audit notes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional

from explainability.shap_explainer import ShapContribution
from features.schemas import MERCHANT_CATEGORY_TO_ID

ID_TO_MERCHANT_CATEGORY: Dict[int, str] = {
    idx: name for name, idx in MERCHANT_CATEGORY_TO_ID.items()
}


@dataclass(frozen=True)
class ComplianceExplanation:
    """Structured compliance explanation ready for API responses and DB audit."""

    reasons: List[str]
    compliance_note: str
    top_shap_features: List[Dict[str, object]]


def _format_duration(seconds: float) -> str:
    if seconds < 0:
        return "no prior transaction recorded"
    if seconds < 60:
        return f"{int(round(seconds))} seconds ago"
    if seconds < 3_600:
        minutes = max(1, int(round(seconds / 60.0)))
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    hours = seconds / 3_600.0
    return f"{hours:.1f} hours ago"


def format_feature_reason(
    contribution: ShapContribution,
    feature_values: Mapping[str, float],
) -> Optional[str]:
    """Convert a single SHAP feature contribution into a human-readable compliance reason."""
    feat = contribution.feature
    val = contribution.value

    if feat == "amount_to_user_avg_ratio":
        if val >= 1.5:
            return f"Amount is {val:.1f}x above user's average"
        return f"Amount-to-average ratio is {val:.2f}x"

    if feat == "amount_zscore":
        return f"Transaction amount is {val:.1f} standard deviations from user's norm"

    if feat == "amount":
        return f"High transaction amount (${val:,.2f})"

    if feat in {"distance_from_prev_km", "speed_kmh", "impossible_travel_flag"}:
        dist = float(feature_values.get("distance_from_prev_km", 0.0))
        dt_sec = float(feature_values.get("time_since_last_tx_sec", -1.0))
        speed = float(feature_values.get("speed_kmh", 0.0))
        if dt_sec >= 0.0 and dist >= 5.0:
            when = _format_duration(dt_sec)
            if speed >= 800.0:
                return (
                    f"Impossible travel detected: a payment occurred {dist:,.0f} km away "
                    f"{when} ({speed:,.0f} km/h)"
                )
            return f"A prior payment occurred {dist:,.0f} km away {when}"
        if feat == "impossible_travel_flag" and val >= 1.0:
            return "Impossible travel flag triggered across consecutive transactions"
        return None

    if feat == "tx_count_10m":
        if val >= 1.0:
            sum_10m = float(feature_values.get("tx_sum_10m", 0.0))
            return (
                f"Velocity burst: {int(round(val))} transactions (${sum_10m:,.2f}) "
                f"in the last 10 minutes"
            )
        return None

    if feat == "tx_sum_10m":
        if val > 0.0:
            cnt = int(round(feature_values.get("tx_count_10m", 0.0)))
            return f"Rapid 10-minute spend of ${val:,.2f} across {cnt} transaction(s)"
        return None

    if feat == "tx_count_1h":
        if val >= 1.0:
            sum_1h = float(feature_values.get("tx_sum_1h", 0.0))
            return f"Elevated 1-hour frequency: {int(round(val))} transactions (${sum_1h:,.2f})"
        return None

    if feat == "tx_sum_1h":
        if val > 0.0:
            return f"1-hour cumulative spend reached ${val:,.2f}"
        return None

    if feat == "tx_count_24h":
        if val >= 1.0:
            return f"{int(round(val))} transactions recorded in the past 24 hours"
        return None

    if feat == "tx_sum_24h":
        if val > 0.0:
            return f"24-hour cumulative spend reached ${val:,.2f}"
        return None

    if feat == "is_new_device":
        if val >= 0.5:
            return "Transaction originated from an unrecognized device"
        return "Recognized cardholder device"

    if feat == "is_new_country":
        if val >= 0.5:
            return "Transaction occurred in a country not previously seen for this cardholder"
        return "Domestic/previously seen country"

    if feat == "is_new_merchant":
        if val >= 0.5:
            return "First-time interaction with this merchant"
        return "Previously visited merchant"

    if feat == "hour_of_day":
        hour = int(round(val)) % 24
        if 0 <= hour <= 5:
            return f"Unusual late-night activity at {hour:02d}:00 UTC"
        return f"Transaction time at {hour:02d}:00 UTC"

    if feat == "merchant_category_code":
        cat_name = ID_TO_MERCHANT_CATEGORY.get(int(round(val)), "unknown")
        return f"Merchant category '{cat_name}' contributed to risk score"

    if feat == "time_since_last_tx_sec":
        if val < 0:
            return "First observed transaction for this cardholder profile"
        return f"Previous card activity occurred {_format_duration(val)}"

    return f"{feat}={val:.2f}"


def build_compliance_explanation(
    contributions: List[ShapContribution],
    feature_values: Mapping[str, float],
    decision: str,
    fraud_probability: float,
) -> ComplianceExplanation:
    """Assemble deduplicated reason bullets and a formal compliance note."""
    reasons: List[str] = []
    seen = set()

    for contrib in contributions:
        # Focus template reasons on risk-increasing drivers when flagging review/block.
        if decision in {"review", "block"} and contrib.shap_value <= 0.0 and len(reasons) >= 2:
            continue
        rendered = format_feature_reason(contrib, feature_values)
        if rendered and rendered not in seen:
            seen.add(rendered)
            reasons.append(rendered)

    if not reasons:
        reasons.append(
            f"Aggregate risk score ({fraud_probability:.1%}) within normal cardholder baseline"
        )

    joined_reasons = "; ".join(reasons)
    compliance_note = (
        f"Decision={decision.upper()} (P(fraud)={fraud_probability:.2%}). "
        f"Primary risk drivers: {joined_reasons}."
    )

    return ComplianceExplanation(
        reasons=reasons,
        compliance_note=compliance_note,
        top_shap_features=[c.to_dict() for c in contributions],
    )
