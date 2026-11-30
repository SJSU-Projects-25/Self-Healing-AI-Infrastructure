"""Create publisher credentials, runs, and durable batch inbox.

Revision ID: 0001_ingestion
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_ingestion"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "publisher_credentials",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("cluster_id", sa.String(128), nullable=False),
        sa.Column("token_hash", sa.String(64), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.PrimaryKeyConstraint("id", name="pk_publisher_credentials"),
        sa.UniqueConstraint("token_hash", name="uq_publisher_credentials_token_hash"),
    )
    op.create_table(
        "runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("cluster_id", sa.String(128), nullable=False),
        sa.Column("run_id", sa.String(128), nullable=False),
        sa.Column("job_id", sa.String(128), nullable=False),
        sa.Column("mode", sa.String(8), nullable=False),
        sa.Column("expected_sources", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "last_received_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("mode IN ('live', 'replay')", name=op.f("ck_runs_mode")),
        sa.PrimaryKeyConstraint("id", name="pk_runs"),
        sa.UniqueConstraint("cluster_id", "run_id", name="uq_runs_cluster_run"),
    )
    op.create_table(
        "batches",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_pk", sa.Uuid(), nullable=False),
        sa.Column("publisher_id", sa.Uuid(), nullable=False),
        sa.Column("producer_id", sa.String(128), nullable=False),
        sa.Column("producer_session_id", sa.String(128), nullable=False),
        sa.Column("batch_sequence", sa.BigInteger(), nullable=False),
        sa.Column("payload_hash", sa.String(64), nullable=False),
        sa.Column("payload", postgresql.JSONB(), nullable=False),
        sa.Column("processing_status", sa.String(16), server_default="pending", nullable=False),
        sa.Column(
            "received_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("batch_sequence >= 1", name=op.f("ck_batches_positive_sequence")),
        sa.CheckConstraint("payload_hash ~ '^[0-9a-f]{64}$'", name=op.f("ck_batches_payload_hash")),
        sa.CheckConstraint(
            "processing_status IN ('pending', 'processing', 'completed', 'failed')",
            name=op.f("ck_batches_processing_status"),
        ),
        sa.ForeignKeyConstraint(
            ["run_pk"], ["runs.id"], ondelete="RESTRICT", name="fk_batches_run_pk_runs"
        ),
        sa.ForeignKeyConstraint(
            ["publisher_id"],
            ["publisher_credentials.id"],
            ondelete="RESTRICT",
            name="fk_batches_publisher_id_publisher_credentials",
        ),
        sa.PrimaryKeyConstraint("id", name="pk_batches"),
        sa.UniqueConstraint(
            "run_pk",
            "producer_id",
            "producer_session_id",
            "batch_sequence",
            name="uq_batches_identity",
        ),
    )
    op.create_index("ix_batches_pending_received", "batches", ["processing_status", "received_at"])


def downgrade():
    op.drop_index("ix_batches_pending_received", table_name="batches")
    op.drop_table("batches")
    op.drop_table("runs")
    op.drop_table("publisher_credentials")
