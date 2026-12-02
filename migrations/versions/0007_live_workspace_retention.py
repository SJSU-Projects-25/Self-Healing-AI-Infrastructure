"""Preserve incident evidence and summarize ordinary five-minute history."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0007_live_workspace_retention"
down_revision = "0006_incident_lifecycle"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "runs",
        sa.Column("collection_state", sa.String(16), nullable=False, server_default="unknown"),
    )
    op.add_column("runs", sa.Column("collection_ended_at", sa.DateTime(timezone=True)))
    op.add_column("runs", sa.Column("compacted_before", sa.Float()))
    op.add_column("batches", sa.Column("compacted_at", sa.DateTime(timezone=True)))
    op.create_table(
        "metric_rollups",
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
        ),
        sa.Column("node_id", sa.String(128), primary_key=True),
        sa.Column("gpu_index", sa.Integer(), primary_key=True),
        sa.Column("bucket_start", sa.Float(), primary_key=True),
        sa.Column("observations", sa.BigInteger(), nullable=False),
        sa.Column("first_at", sa.Float(), nullable=False),
        sa.Column("last_at", sa.Float(), nullable=False),
        sa.Column("metrics", JSONB(), nullable=False),
        sa.Column("predictions", JSONB(), nullable=False),
    )
    op.create_table(
        "training_rollups",
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
        ),
        sa.Column("node_id", sa.String(128), primary_key=True),
        sa.Column("training_session_id", sa.String(128), primary_key=True),
        sa.Column("rank", sa.Integer(), primary_key=True),
        sa.Column("bucket_start", sa.Float(), primary_key=True),
        sa.Column("observations", sa.BigInteger(), nullable=False),
        sa.Column("valid_count", sa.BigInteger(), nullable=False),
        sa.Column("warmup_count", sa.BigInteger(), nullable=False),
        sa.Column("clock_adjusted_count", sa.BigInteger(), nullable=False),
        sa.Column("sum_ms", sa.Float()),
        sa.Column("min_ms", sa.Float()),
        sa.Column("max_ms", sa.Float()),
        sa.Column("items_processed", sa.BigInteger()),
        sa.Column("first_at", sa.Float(), nullable=False),
        sa.Column("last_at", sa.Float(), nullable=False),
    )
    op.create_table(
        "evidence_windows",
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
        ),
        sa.Column("bucket_start", sa.Float(), primary_key=True),
        sa.Column("reasons", JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )


def downgrade():
    if op.get_bind().scalar(
        sa.text("SELECT EXISTS(SELECT 1 FROM runs WHERE compacted_before IS NOT NULL)")
    ):
        raise RuntimeError("Restore a pre-retention backup before downgrading compacted data")
    for table in ("evidence_windows", "training_rollups", "metric_rollups"):
        op.drop_table(table)
    op.drop_column("batches", "compacted_at")
    for column in ("compacted_before", "collection_ended_at", "collection_state"):
        op.drop_column("runs", column)
