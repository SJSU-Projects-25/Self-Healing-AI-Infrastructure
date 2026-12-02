"""Persist email attempts separately from incident evidence."""

import sqlalchemy as sa
from alembic import op

revision = "0009_email_delivery"
down_revision = "0008_scheduler_feed"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "email_deliveries",
        sa.Column("event_id", sa.Uuid(), sa.ForeignKey("incident_events.id"), primary_key=True),
        sa.Column("recipient", sa.String(254), primary_key=True),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "next_attempt_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("sent_at", sa.DateTime(timezone=True)),
        sa.Column("last_error", sa.String(64)),
        sa.CheckConstraint(
            "status IN ('pending','sent','expired')", name="ck_email_deliveries_status"
        ),
    )


def downgrade():
    op.drop_table("email_deliveries")
