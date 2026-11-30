"""Retain observed GPU identity and capacity without changing historical samples."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0003_gpu_context"
down_revision = "0002_telemetry_queries"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("telemetry_samples", sa.Column("gpu_context", JSONB(none_as_null=True)))
    op.execute("""
        UPDATE telemetry_samples s SET gpu_context = NULLIF(v->'gpu_context', 'null'::jsonb)
        FROM batches b CROSS JOIN LATERAL jsonb_array_elements(b.payload->'samples') v
        WHERE b.id = s.first_batch_id AND v->>'sample_id' = s.sample_id
          AND b.payload->>'schema_version' = 'telemetry-v2'
    """)


def downgrade():
    # V2 device context remains in immutable raw batch payloads for a later upgrade.
    op.drop_column("telemetry_samples", "gpu_context")
