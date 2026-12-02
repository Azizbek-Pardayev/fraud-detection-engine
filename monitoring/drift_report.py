"""Evidently data & prediction drift report generator with PostgreSQL audit persistence."""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from sqlalchemy import text

from config.settings import get_settings
from db.models import DriftReport, create_db_engine, get_session_factory, init_schema

logger = logging.getLogger(__name__)

MONITORED_COLUMNS = ["amount", "fraud_probability", "decision"]


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_dir: Path = Path("artifacts/reports"),
    report_name: str = "fraud_drift_report",
    reference_split: str = "val",
    persist_to_db: bool = True,
) -> Dict[str, Any]:
    """Run Evidently DataDriftPreset comparing reference vs current scoring distributions."""
    if reference_df.empty or current_df.empty:
        raise ValueError("Both reference_df and current_df must be non-empty.")

    shared_cols = [c for c in MONITORED_COLUMNS if c in reference_df.columns and c in current_df.columns]
    if not shared_cols:
        raise ValueError("No overlapping monitored columns found between reference and current data.")

    report = Report(metrics=[DataDriftPreset()])
    report.run(
        reference_data=reference_df[shared_cols],
        current_data=current_df[shared_cols],
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    html_path = output_dir / f"{report_name}_{ts_tag}.html"
    json_path = output_dir / f"{report_name}_{ts_tag}.json"

    report.save_html(str(html_path))
    report_dict = report.as_dict()
    json_path.write_text(json.dumps(report_dict, indent=2, default=str), encoding="utf-8")

    # Extract summary drift indicators from DatasetDriftMetric
    metrics_list = report_dict.get("metrics", [])
    drift_result = metrics_list[0].get("result", {}) if metrics_list else {}
    dataset_drift = bool(drift_result.get("dataset_drift", False))
    drift_share = float(drift_result.get("share_of_drifted_columns", 0.0))

    summary = {
        "report_name": report_name,
        "reference_split": reference_split,
        "dataset_drift_detected": dataset_drift,
        "share_of_drifted_columns": drift_share,
        "html_report_path": str(html_path),
        "json_report_path": str(json_path),
        "reference_rows": len(reference_df),
        "current_rows": len(current_df),
    }

    if persist_to_db:
        settings = get_settings()
        engine = create_db_engine(settings.database_url)
        init_schema(engine)
        factory = get_session_factory(engine)
        session = factory()
        try:
            now_utc = datetime.now(timezone.utc)
            window_start = (
                pd.to_datetime(current_df["created_at"], utc=True).min().to_pydatetime()
                if "created_at" in current_df.columns
                else now_utc - timedelta(hours=24)
            )
            window_end = (
                pd.to_datetime(current_df["created_at"], utc=True).max().to_pydatetime()
                if "created_at" in current_df.columns
                else now_utc
            )
            record = DriftReport(
                report_name=report_name,
                reference_split=reference_split,
                current_window_start=window_start,
                current_window_end=window_end,
                dataset_drift_detected=dataset_drift,
                share_of_drifted_columns=drift_share,
                report_path=str(html_path),
                metrics_json=summary,
            )
            session.add(record)
            session.commit()
        finally:
            session.close()
            engine.dispose()

    logger.info(
        "Drift report generated | drift_detected=%s | drifted_share=%.2f | html=%s",
        dataset_drift,
        drift_share,
        html_path,
    )
    return summary


def run_from_postgres(
    hours: int = 24,
    reference_split: str = "val",
    output_dir: Path = Path("artifacts/reports"),
) -> Dict[str, Any]:
    """Fetch reference historical transactions and recent live predictions from PostgreSQL."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    try:
        ref_query = text(
            """
            SELECT
                amount,
                CAST(is_fraud AS DOUBLE PRECISION) AS fraud_probability,
                CASE WHEN is_fraud = 1 THEN 'block' ELSE 'approve' END AS decision
            FROM transactions
            WHERE split_group = :split_group
            ORDER BY event_ts DESC
            LIMIT 50000
            """
        )
        curr_query = text(
            """
            SELECT amount, fraud_probability, decision, created_at
            FROM predictions
            WHERE created_at >= NOW() - (:hours * INTERVAL '1 hour')
            ORDER BY created_at DESC
            LIMIT 50000
            """
        )
        ref_df = pd.read_sql_query(
            ref_query, con=engine, params={"split_group": reference_split}
        )
        curr_df = pd.read_sql_query(curr_query, con=engine, params={"hours": hours})
    finally:
        engine.dispose()

    return generate_drift_report(
        reference_df=ref_df,
        current_df=curr_df,
        output_dir=output_dir,
        reference_split=reference_split,
        persist_to_db=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Evidently fraud drift report.")
    parser.add_argument("--hours", type=int, default=24, help="Lookback hours for live predictions.")
    parser.add_argument("--reference-split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reports"))
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    run_from_postgres(
        hours=args.hours,
        reference_split=args.reference_split,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
