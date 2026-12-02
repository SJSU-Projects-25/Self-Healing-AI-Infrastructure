"""Lease pending runs and persist versioned model prediction results."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0005_inference_worker"
down_revision = "0004_training_progress"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("runs", sa.Column("inference_token", sa.Uuid()))
    op.add_column("runs", sa.Column("inference_lease_until", sa.DateTime(timezone=True)))
    op.add_column(
        "batches",
        sa.Column("processing_attempts", sa.Integer(), nullable=False, server_default="0"),
    )
    op.add_column("batches", sa.Column("processing_error", sa.String(64)))
    for name in ("next_attempt_at", "processed_at"):
        op.add_column("batches", sa.Column(name, sa.DateTime(timezone=True)))
    op.add_column("batches", sa.Column("processing_model_version", sa.String(128)))
    op.create_table(
        "inference_models",
        sa.Column("model_version", sa.String(128), primary_key=True),
        sa.Column("feature_version", sa.String(128), nullable=False),
        sa.Column("manifest_hash", sa.String(64), nullable=False),
        sa.Column("manifest", JSONB(), nullable=False),
        sa.Column(
            "registered_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
    )
    op.create_table(
        "predictions",
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
        ),
        sa.Column("sample_id", sa.String(128), primary_key=True),
        sa.Column(
            "model_version",
            sa.String(128),
            sa.ForeignKey("inference_models.model_version", ondelete="RESTRICT"),
            primary_key=True,
        ),
        sa.Column(
            "first_batch_id",
            sa.Uuid(),
            sa.ForeignKey("batches.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("feature_version", sa.String(128), nullable=False),
        sa.Column("ingest_order", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("collector_session_id", sa.String(128), nullable=False),
        sa.Column("node_id", sa.String(128), nullable=False),
        sa.Column("gpu_index", sa.Integer(), nullable=False),
        sa.Column("measured_at", sa.Float(), nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("reason", sa.String(64)),
        sa.Column("predicted_state", sa.String(32)),
        sa.Column("probabilities", JSONB(none_as_null=True)),
        sa.Column("step_source", sa.String(32)),
        sa.Column("step_observed_at", sa.Float()),
        sa.Column("context_start", sa.Float()),
        sa.Column(
            "processed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_index(
        "ix_predictions_run_time", "predictions", ["run_pk", "measured_at", "sample_id"]
    )
    op.create_index(
        "ix_predictions_stream_time",
        "predictions",
        ["run_pk", "node_id", "gpu_index", "collector_session_id", "measured_at"],
    )


def downgrade():
    op.drop_table("predictions")
    op.drop_table("inference_models")
    # Derived outputs are removed; retain raw batches as pending for regeneration.
    # Stop workers before any schema downgrade.
    op.execute("""UPDATE batches SET processing_status='pending'
        WHERE processing_model_version IS NOT NULL OR processing_status='processing'
           OR processing_error IS NOT NULL""")
    for name in (
        "processing_model_version",
        "processed_at",
        "next_attempt_at",
        "processing_error",
        "processing_attempts",
    ):
        op.drop_column("batches", name)
    op.drop_column("runs", "inference_lease_until")
    op.drop_column("runs", "inference_token")
