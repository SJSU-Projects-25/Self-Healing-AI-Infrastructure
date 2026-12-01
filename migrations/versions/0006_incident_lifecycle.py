"""Persist incident transitions, incremental checkpoints and acknowledgements."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006_incident_lifecycle"
down_revision = "0005_inference_worker"
branch_labels = None
depends_on = None


def upgrade():
    op.drop_constraint(
        op.f("ck_publisher_credentials_permission"), "publisher_credentials", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_publisher_credentials_permission"),
        "publisher_credentials",
        "permission IN ('publish', 'read', 'operate')",
    )
    op.create_index(
        "ix_predictions_incident_cursor", "predictions", ["run_pk", "model_version", "ingest_order"]
    )
    op.create_table(
        "incident_cursors",
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
        ),
        sa.Column(
            "model_version",
            sa.String(128),
            sa.ForeignKey("inference_models.model_version", ondelete="RESTRICT"),
            primary_key=True,
        ),
        sa.Column("policy_version", sa.String(64), primary_key=True),
        sa.Column("last_ingest_order", sa.BigInteger(), nullable=False, server_default="0"),
    )
    op.create_table(
        "incident_streams",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), nullable=False
        ),
        sa.Column(
            "model_version",
            sa.String(128),
            sa.ForeignKey("inference_models.model_version", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("policy_version", sa.String(64), nullable=False),
        sa.Column("state", JSONB(), nullable=False),
    )
    op.create_index("ix_incident_streams_run_pk", "incident_streams", ["run_pk"])
    op.create_table(
        "incidents",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), nullable=False
        ),
        sa.Column(
            "model_version",
            sa.String(128),
            sa.ForeignKey("inference_models.model_version", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("policy_version", sa.String(64), nullable=False),
        sa.Column("node_id", sa.String(128), nullable=False),
        sa.Column("gpu_index", sa.Integer(), nullable=False),
        sa.Column("collector_session_id", sa.String(128), nullable=False),
        sa.Column("fault", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        *[
            sa.Column(name, sa.Float(), nullable=False)
            for name in ("first_at", "last_at", "last_abnormal_at")
        ],
        sa.Column("confirmed_at", sa.Float()),
        sa.Column("recovered_at", sa.Float()),
        sa.Column("evidence", JSONB(), nullable=False),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True)),
        sa.Column(
            "acknowledged_by",
            sa.Uuid(),
            sa.ForeignKey("publisher_credentials.id", ondelete="RESTRICT"),
        ),
        sa.CheckConstraint(
            "status IN ('suspected','confirmed','recovered','stale','dismissed')",
            name=op.f("ck_incidents_status"),
        ),
    )
    op.create_index("ix_incidents_run_time", "incidents", ["run_pk", "first_at", "id"])
    op.create_table(
        "incident_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "incident_id",
            sa.Uuid(),
            sa.ForeignKey("incidents.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("sequence", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("measured_at", sa.Float(), nullable=False),
        sa.Column(
            "recorded_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("detail", JSONB(), nullable=False),
    )
    op.create_index(
        "ix_incident_events_incident_order", "incident_events", ["incident_id", "sequence"]
    )


def downgrade():
    for table in ("incident_events", "incidents", "incident_streams", "incident_cursors"):
        op.drop_table(table)
    op.drop_index("ix_predictions_incident_cursor", "predictions")
    # Older software cannot use operator credentials. Revoke before normalizing
    # their role; never silently grant an operator token read or publish access.
    op.execute(
        "UPDATE publisher_credentials SET permission='read', revoked_at=COALESCE(revoked_at, now()) WHERE permission='operate'"
    )
    op.drop_constraint(
        op.f("ck_publisher_credentials_permission"), "publisher_credentials", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_publisher_credentials_permission"),
        "publisher_credentials",
        "permission IN ('publish', 'read')",
    )
