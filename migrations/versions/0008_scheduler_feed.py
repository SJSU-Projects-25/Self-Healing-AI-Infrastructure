"""Separate scheduler observations from GPU/model telemetry."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0008_scheduler_feed"
down_revision = "0007_live_workspace_retention"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "scheduler_buckets",
        sa.Column("cluster_id", sa.String(128), primary_key=True),
        sa.Column("bucket_start", sa.Float(), primary_key=True),
        sa.Column("observed_at", sa.Float(), nullable=False),
        sa.Column(
            "received_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("payload_hash", sa.String(64), nullable=False),
        sa.Column("snapshot", JSONB(), nullable=False),
        sa.Column("statistics", JSONB(), nullable=False),
    )


def downgrade():
    op.drop_table("scheduler_buckets")
