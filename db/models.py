"""SQLAlchemy ORM models and database session utilities."""

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    SmallInteger,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker
from sqlalchemy.types import JSON

from config.settings import get_settings

# Use JSONB on PostgreSQL and fall back to generic JSON for SQLite unit tests.
JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    """Declarative base for all database tables."""


class User(Base):
    """Cardholder profile table."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    home_country: Mapped[str] = mapped_column(String(8), nullable=False)
    home_lat: Mapped[float] = mapped_column(Float, nullable=False)
    home_lon: Mapped[float] = mapped_column(Float, nullable=False)
    avg_amount: Mapped[float] = mapped_column(Float, nullable=False, default=50.0)
    std_amount: Mapped[float] = mapped_column(Float, nullable=False, default=25.0)
    primary_device_id: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class Merchant(Base):
    """Merchant registry table."""

    __tablename__ = "merchants"

    merchant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False)
    country: Mapped[str] = mapped_column(String(8), nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    risk_tier: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class Transaction(Base):
    """Historical card transaction table used for offline training and evaluation."""

    __tablename__ = "transactions"
    __table_args__ = (
        CheckConstraint("amount > 0", name="ck_transactions_amount_positive"),
        CheckConstraint("is_fraud IN (0, 1)", name="ck_transactions_is_fraud_binary"),
        CheckConstraint(
            "split_group IN ('train', 'val', 'test')",
            name="ck_transactions_split_group",
        ),
        Index("idx_tx_user_ts", "user_id", "event_ts"),
        Index("idx_tx_event_ts", "event_ts"),
        Index("idx_tx_split_ts", "split_group", "event_ts"),
    )

    tx_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("users.user_id"), nullable=False
    )
    merchant_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("merchants.merchant_id"), nullable=False
    )
    merchant_category: Mapped[str] = mapped_column(String(64), nullable=False)
    device_id: Mapped[str] = mapped_column(String(64), nullable=False)
    country: Mapped[str] = mapped_column(String(8), nullable=False)
    lat: Mapped[float] = mapped_column(Float, nullable=False)
    lon: Mapped[float] = mapped_column(Float, nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    event_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    is_fraud: Mapped[int] = mapped_column(SmallInteger, nullable=False, default=0)
    fraud_pattern: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    split_group: Mapped[str] = mapped_column(String(16), nullable=False, default="train")
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="synthetic")


class Prediction(Base):
    """Real-time scoring audit log."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint(
            "decision IN ('approve', 'review', 'block')",
            name="ck_predictions_decision",
        ),
        Index("idx_pred_created_at", "created_at"),
        Index("idx_pred_decision_created", "decision", "created_at"),
        Index("idx_pred_user_created", "user_id", "created_at"),
    )

    tx_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), nullable=False)
    merchant_id: Mapped[str] = mapped_column(String(64), nullable=False)
    amount: Mapped[float] = mapped_column(Float, nullable=False)
    fraud_probability: Mapped[float] = mapped_column(Float, nullable=False)
    decision: Mapped[str] = mapped_column(String(16), nullable=False)
    threshold_used: Mapped[float] = mapped_column(Float, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class Explanation(Base):
    """Compliance explanation and SHAP top-5 attribution record."""

    __tablename__ = "explanations"

    tx_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("predictions.tx_id", ondelete="CASCADE"),
        primary_key=True,
    )
    top_shap_features: Mapped[Any] = mapped_column(JSONType, nullable=False)
    reasons: Mapped[Any] = mapped_column(JSONType, nullable=False)
    compliance_note: Mapped[str] = mapped_column(Text, nullable=False)
    llm_polished_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    polished_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


class DriftReport(Base):
    """Evidently drift report metadata persisted for monitoring history."""

    __tablename__ = "drift_reports"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    report_name: Mapped[str] = mapped_column(String(128), nullable=False)
    reference_split: Mapped[str] = mapped_column(String(16), nullable=False)
    current_window_start: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    current_window_end: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False
    )
    dataset_drift_detected: Mapped[bool] = mapped_column(Boolean, nullable=False)
    share_of_drifted_columns: Mapped[float] = mapped_column(Float, nullable=False)
    report_path: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_json: Mapped[Any] = mapped_column(JSONType, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )


def create_db_engine(database_url: Optional[str] = None) -> Engine:
    """Create a SQLAlchemy Engine with connection pooling and pre-ping health check."""
    url = database_url or get_settings().database_url
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    return create_engine(
        url,
        pool_pre_ping=True,
        pool_size=10 if not url.startswith("sqlite") else 5,
        max_overflow=20 if not url.startswith("sqlite") else 0,
        connect_args=connect_args,
    )


def get_session_factory(engine: Optional[Engine] = None) -> sessionmaker[Session]:
    """Build a SQLAlchemy sessionmaker bound to the provided or default engine."""
    bound_engine = engine or create_db_engine()
    return sessionmaker(bind=bound_engine, autoflush=False, autocommit=False)


def init_schema(engine: Optional[Engine] = None) -> None:
    """Initialize database schema using schema.sql on PostgreSQL or ORM metadata on SQLite."""
    bound_engine = engine or create_db_engine()
    if bound_engine.dialect.name == "postgresql":
        schema_path = Path(__file__).resolve().parent / "schema.sql"
        ddl = schema_path.read_text(encoding="utf-8")
        with bound_engine.begin() as conn:
            # psycopg2's extended query protocol rejects multiple SQL commands
            # in one execute call. The project schema contains plain DDL
            # statements (no procedural blocks), so execute them individually.
            for statement in ddl.split(";"):
                statement = statement.strip()
                if statement:
                    conn.exec_driver_sql(statement)
    else:
        Base.metadata.create_all(bind=bound_engine)


@contextmanager
def get_db_session(
    session_factory: Optional[sessionmaker[Session]] = None,
) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy Session scope."""
    factory = session_factory or get_session_factory()
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
