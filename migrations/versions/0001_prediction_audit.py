import sqlalchemy as sa
from alembic import op

revision = "0001_prediction_audit"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "prediction_audit",
        sa.Column("prediction_id", sa.Uuid(), primary_key=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("model_version", sa.String(64), nullable=False),
        sa.Column("probability_of_default", sa.Float(), nullable=False),
        sa.Column("risk_band", sa.String(10), nullable=False),
        sa.Column("prediction_horizon", sa.String(32), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("explanation_status", sa.String(16), nullable=False),
        sa.CheckConstraint("probability_of_default BETWEEN 0 AND 1", name="audit_pd_range"),
        sa.CheckConstraint("risk_band IN ('LOW', 'MEDIUM', 'HIGH')", name="audit_risk_band"),
        sa.CheckConstraint("latency_ms >= 0", name="audit_nonnegative_latency"),
        sa.CheckConstraint(
            "explanation_status IN ('available', 'not_requested', 'unavailable')",
            name="audit_explanation_status",
        ),
    )
    op.create_index(
        "ix_prediction_audit_created_version", "prediction_audit", ["created_at", "model_version"]
    )


def downgrade():
    op.drop_index("ix_prediction_audit_created_version", table_name="prediction_audit")
    op.drop_table("prediction_audit")
