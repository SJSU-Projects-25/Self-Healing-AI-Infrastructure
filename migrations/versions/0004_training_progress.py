"""Index unique completed steps separately from sampled telemetry."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004_training_progress"
down_revision = "0003_gpu_context"
branch_labels = None
depends_on = None


def upgrade():
    for name in ("last_progress_order", "progress_count"):
        op.add_column("runs", sa.Column(name, sa.BigInteger(), nullable=False, server_default="0"))
    op.add_column(
        "runs", sa.Column("training_sources", JSONB(), nullable=False, server_default="[]")
    )
    op.create_table(
        "training_steps",
        sa.Column(
            "run_pk", sa.Uuid(), sa.ForeignKey("runs.id", ondelete="RESTRICT"), primary_key=True
        ),
        sa.Column("event_id", sa.String(128), primary_key=True),
        sa.Column(
            "first_batch_id",
            sa.Uuid(),
            sa.ForeignKey("batches.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("ingest_order", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("training_session_id", sa.String(128), nullable=False),
        sa.Column("rank", sa.Integer(), nullable=False),
        sa.Column("node_id", sa.String(128), nullable=False),
        sa.Column("step_sequence", sa.BigInteger(), nullable=False),
        sa.Column("cuda_device_index", sa.Integer(), nullable=False),
        *(
            sa.Column(name, sa.Float(), nullable=False)
            for name in ("started_at", "completed_at", "duration_ms")
        ),
        sa.Column("items_processed", sa.Integer(), nullable=False),
        sa.Column("timing_method", sa.String(40), nullable=False),
        sa.Column("quality", sa.String(24), nullable=False),
        sa.UniqueConstraint(
            "run_pk",
            "training_session_id",
            "rank",
            "step_sequence",
            name="uq_training_steps_sequence",
        ),
    )
    op.create_index(
        "ix_training_steps_run_time", "training_steps", ["run_pk", "completed_at", "event_id"]
    )
    op.create_index(
        "ix_training_steps_run_node_time", "training_steps", ["run_pk", "node_id", "completed_at"]
    )
    names = [
        "event_id",
        "rank",
        "node_id",
        "step_sequence",
        "cuda_device_index",
        "started_at",
        "completed_at",
        "duration_ms",
        "items_processed",
        "timing_method",
        "quality",
    ]
    types = [
        "text",
        "integer",
        "text",
        "bigint",
        "integer",
        "double precision",
        "double precision",
        "double precision",
        "integer",
        "text",
        "text",
    ]
    values = [f"(e->>'{name}')::{kind}" for name, kind in zip(names, types, strict=True)]
    op.execute(f"""
      INSERT INTO training_steps (run_pk,first_batch_id,training_session_id,{",".join(names)})
      SELECT DISTINCT ON (b.run_pk,e->>'event_id') b.run_pk,b.id,b.payload->>'training_session_id',{",".join(values)}
      FROM batches b CROSS JOIN LATERAL jsonb_array_elements(b.payload->'events') e
      WHERE b.payload->>'schema_version'='training-progress-v1'
      ORDER BY b.run_pk,e->>'event_id',b.received_at,b.id
    """)
    op.execute("""
      UPDATE runs r SET
        progress_count=(SELECT count(*) FROM training_steps WHERE run_pk=r.id),
        last_progress_order=coalesce((SELECT max(ingest_order) FROM training_steps WHERE run_pk=r.id),0),
        first_measurement_at=least(first_measurement_at,(SELECT min(completed_at) FROM training_steps WHERE run_pk=r.id)),
        last_measurement_at=greatest(last_measurement_at,(SELECT max(completed_at) FROM training_steps WHERE run_pk=r.id)),
        training_sources=coalesce((
          SELECT jsonb_agg(DISTINCT s||jsonb_build_object('training_session_id',b.payload->>'training_session_id'))
          FROM batches b CROSS JOIN LATERAL jsonb_array_elements(b.payload->'expected_ranks') s
          WHERE b.run_pk=r.id AND b.payload->>'schema_version'='training-progress-v1'
        ),'[]'::jsonb)
    """)


def downgrade():
    op.drop_table("training_steps")
    for name in ("training_sources", "progress_count", "last_progress_order"):
        op.drop_column("runs", name)
