"""CLI pipeline for generating/loading data, persisting Parquet splits, and COPYing into PostgreSQL."""

from __future__ import annotations

import argparse
import io
import logging
from pathlib import Path
from typing import Sequence

import pandas as pd
import psycopg2

from config.settings import get_settings
from data.generator import GeneratedDataset, SyntheticDataGenerator
from data.paysim_loader import load_paysim_dataset
from db.models import create_db_engine, init_schema

logger = logging.getLogger(__name__)


def _copy_dataframe_to_postgres(
    conn: psycopg2.extensions.connection,
    df: pd.DataFrame,
    table_name: str,
    columns: Sequence[str],
    chunk_size: int = 100_000,
) -> None:
    """Bulk-load a DataFrame into PostgreSQL using COPY FROM STDIN in chunks."""
    col_list = ", ".join(columns)
    copy_sql = f"COPY {table_name} ({col_list}) FROM STDIN WITH (FORMAT CSV, NULL '\\N')"

    with conn.cursor() as cursor:
        for start in range(0, len(df), chunk_size):
            chunk = df.iloc[start : start + chunk_size][list(columns)]
            buffer = io.StringIO()
            chunk.to_csv(buffer, index=False, header=False, na_rep="\\N")
            buffer.seek(0)
            cursor.copy_expert(copy_sql, buffer)
    conn.commit()


def load_dataset_to_postgres(
    dataset: GeneratedDataset, reset: bool = True, chunk_size: int = 100_000
) -> None:
    """Initialize PostgreSQL schema and bulk-load users, merchants, and transactions."""
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    init_schema(engine)

    conn = psycopg2.connect(settings.psycopg2_dsn)
    try:
        if reset:
            with conn.cursor() as cursor:
                cursor.execute(
                    "TRUNCATE TABLE explanations, predictions, transactions, merchants, users RESTART IDENTITY CASCADE;"
                )
            conn.commit()

        logger.info("Loading %d users into PostgreSQL...", len(dataset.users))
        _copy_dataframe_to_postgres(
            conn,
            dataset.users,
            "users",
            [
                "user_id",
                "home_country",
                "home_lat",
                "home_lon",
                "avg_amount",
                "std_amount",
                "primary_device_id",
            ],
            chunk_size=chunk_size,
        )

        logger.info("Loading %d merchants into PostgreSQL...", len(dataset.merchants))
        _copy_dataframe_to_postgres(
            conn,
            dataset.merchants,
            "merchants",
            ["merchant_id", "category", "country", "lat", "lon", "risk_tier"],
            chunk_size=chunk_size,
        )

        logger.info(
            "Loading %d transactions into PostgreSQL...", len(dataset.transactions)
        )
        _copy_dataframe_to_postgres(
            conn,
            dataset.transactions,
            "transactions",
            [
                "tx_id",
                "user_id",
                "merchant_id",
                "merchant_category",
                "device_id",
                "country",
                "lat",
                "lon",
                "amount",
                "event_ts",
                "is_fraud",
                "fraud_pattern",
                "split_group",
                "source",
            ],
            chunk_size=chunk_size,
        )
        logger.info("PostgreSQL ingestion completed successfully.")
    finally:
        conn.close()


def save_parquet_splits(dataset: GeneratedDataset, output_dir: Path) -> None:
    """Save reference tables and chronological splits as Parquet files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.users.to_parquet(output_dir / "users.parquet", index=False)
    dataset.merchants.to_parquet(output_dir / "merchants.parquet", index=False)
    dataset.transactions.to_parquet(output_dir / "transactions.parquet", index=False)

    for split_name in ("train", "val", "test"):
        split_df = dataset.transactions[
            dataset.transactions["split_group"] == split_name
        ]
        split_df.to_parquet(output_dir / f"{split_name}.parquet", index=False)
        logger.info(
            "Saved %s split: rows=%d fraud=%d (%.4f%%)",
            split_name,
            len(split_df),
            int(split_df["is_fraud"].sum()),
            100.0 * float(split_df["is_fraud"].mean()) if len(split_df) else 0.0,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic fraud data or load PaySim and ingest into PostgreSQL."
    )
    parser.add_argument(
        "--source",
        choices=["synthetic", "paysim"],
        default="synthetic",
        help="Dataset source to generate or load.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help=(
            "Row limit. Synthetic data defaults to 1,000,000 rows; "
            "PaySim defaults to the full CSV."
        ),
    )
    parser.add_argument("--fraud-rate", type=float, default=0.002, help="Target fraud rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--paysim-path", type=Path, default=None, help="Path to PaySim CSV.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/data"),
        help="Directory for Parquet outputs.",
    )
    parser.add_argument(
        "--load-postgres",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to load generated data into PostgreSQL.",
    )
    parser.add_argument(
        "--reset",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Truncate existing tables before COPY ingestion.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    settings = get_settings()

    if args.source == "synthetic":
        n_rows = args.rows if args.rows is not None else 1_000_000
        logger.info(
            "Generating synthetic dataset: rows=%d fraud_rate=%.4f",
            n_rows,
            args.fraud_rate,
        )
        generator = SyntheticDataGenerator(
            n_rows=n_rows,
            fraud_rate=args.fraud_rate,
            seed=args.seed,
        )
        dataset = generator.generate(
            train_ratio=settings.train_ratio,
            val_ratio=settings.val_ratio,
        )
    else:
        if args.paysim_path is None:
            raise ValueError("--paysim-path is required when --source=paysim")
        logger.info("Loading PaySim dataset from %s...", args.paysim_path)
        dataset = load_paysim_dataset(
            csv_path=args.paysim_path,
            max_rows=args.rows,
            train_ratio=settings.train_ratio,
            val_ratio=settings.val_ratio,
        )

    save_parquet_splits(dataset, args.output_dir)

    if args.load_postgres:
        load_dataset_to_postgres(dataset, reset=args.reset)


if __name__ == "__main__":
    main()
