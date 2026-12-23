from sqlalchemy import (
    CheckConstraint,
    Column,
    DateTime,
    Float,
    Index,
    MetaData,
    String,
    Table,
    Uuid,
    func,
)

metadata = MetaData()
prediction_audit = Table(
    "prediction_audit",
    metadata,
    Column("prediction_id", Uuid, primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("model_version", String(64), nullable=False),
    Column("probability_of_default", Float, nullable=False),
    Column("risk_band", String(10), nullable=False),
    Column("prediction_horizon", String(32), nullable=False),
    Column("latency_ms", Float, nullable=False),
    Column("explanation_status", String(16), nullable=False),
    CheckConstraint("probability_of_default BETWEEN 0 AND 1", name="audit_pd_range"),
    CheckConstraint("risk_band IN ('LOW', 'MEDIUM', 'HIGH')", name="audit_risk_band"),
    CheckConstraint("latency_ms >= 0", name="audit_nonnegative_latency"),
    CheckConstraint(
        "explanation_status IN ('available', 'not_requested', 'unavailable')", name="audit_explanation_status"
    ),
    Index("ix_prediction_audit_created_version", "created_at", "model_version"),
)
