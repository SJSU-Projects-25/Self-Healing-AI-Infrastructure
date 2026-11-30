"""Index existing telemetry samples and separate read credentials from publishers."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002_telemetry_queries"
down_revision = "0001_ingestion"
branch_labels = None
depends_on = None

# Keep this migration independent of future changes to application contracts.
METRICS = [
    "gpu_util_pct",
    "gpu_mem_used_mb",
    "ib_port_xmit_data_delta",
    "ib_port_rcv_data_delta",
    "ib_port_xmit_packets_delta",
    "ib_port_rcv_packets_delta",
    "ib_port_xmit_wait_delta",
    "ib_port_xmit_discards_delta",
    "ib_sq_num_rnr_delta",
    "ib_sq_num_to_delta",
    "ddp_step_time_ms",
    "polling_interval_actual",
    "step_time_observed_at",
]


def upgrade():
    op.add_column(
        "publisher_credentials",
        sa.Column("permission", sa.String(8), server_default="publish", nullable=False),
    )
    op.create_check_constraint(
        op.f("ck_publisher_credentials_permission"),
        "publisher_credentials",
        "permission IN ('publish', 'read')",
    )
    for name in ("sample_count", "batch_count", "last_ingest_order"):
        op.add_column("runs", sa.Column(name, sa.BigInteger(), server_default="0", nullable=False))
    op.add_column(
        "runs", sa.Column("source_progress", JSONB(), server_default="[]", nullable=False)
    )
    op.add_column("runs", sa.Column("first_measurement_at", sa.Float()))
    op.add_column("runs", sa.Column("last_measurement_at", sa.Float()))
    op.create_index("ix_runs_cluster_created", "runs", ["cluster_id", "created_at", "id"])
    op.create_table(
        "telemetry_samples",
        sa.Column("run_pk", sa.Uuid(), nullable=False),
        sa.Column("sample_id", sa.String(128), nullable=False),
        sa.Column("first_batch_id", sa.Uuid(), nullable=False),
        sa.Column("ingest_order", sa.BigInteger(), sa.Identity(), nullable=False),
        sa.Column("collector_session_id", sa.String(128), nullable=False),
        sa.Column("sample_sequence", sa.BigInteger()),
        sa.Column("measured_at", sa.Float(), nullable=False),
        sa.Column("node_id", sa.String(128), nullable=False),
        sa.Column("gpu_index", sa.Integer(), nullable=False),
        *(sa.Column(name, sa.Float()) for name in METRICS),
        sa.Column("quality", JSONB(), nullable=False),
        sa.PrimaryKeyConstraint("run_pk", "sample_id", name="pk_telemetry_samples"),
        sa.ForeignKeyConstraint(
            ["run_pk"], ["runs.id"], ondelete="RESTRICT", name="fk_telemetry_samples_run_pk_runs"
        ),
        sa.ForeignKeyConstraint(
            ["first_batch_id"],
            ["batches.id"],
            ondelete="RESTRICT",
            name="fk_telemetry_samples_first_batch_id_batches",
        ),
        sa.UniqueConstraint(
            "run_pk",
            "collector_session_id",
            "node_id",
            "gpu_index",
            "measured_at",
            name="uq_samples_observation",
        ),
        sa.UniqueConstraint(
            "run_pk",
            "collector_session_id",
            "node_id",
            "gpu_index",
            "sample_sequence",
            name="uq_samples_sequence",
        ),
    )
    op.create_index(
        "ix_samples_run_time", "telemetry_samples", ["run_pk", "measured_at", "sample_id"]
    )
    op.create_index(
        "ix_samples_run_source_time",
        "telemetry_samples",
        ["run_pk", "node_id", "gpu_index", "measured_at", "sample_id"],
    )
    connection = op.get_bind()
    conflicting = connection.scalar(
        sa.text("""
        SELECT count(*) FROM (
          SELECT b.run_pk, s->>'sample_id'
          FROM batches b CROSS JOIN LATERAL jsonb_array_elements(b.payload->'samples') s
          GROUP BY b.run_pk, s->>'sample_id' HAVING count(DISTINCT s) > 1
        ) conflicts
    """)
    )
    if conflicting:
        raise RuntimeError(
            "Conflicting existing sample identities; reconcile raw batches before backfill"
        )
    columns = [
        "run_pk",
        "sample_id",
        "first_batch_id",
        "collector_session_id",
        "sample_sequence",
        "measured_at",
        "node_id",
        "gpu_index",
        *METRICS,
        "quality",
    ]
    values = [
        "b.run_pk",
        "s->>'sample_id'",
        "b.id",
        "s->>'collector_session_id'",
        "(s->>'sample_sequence')::bigint",
        "(s->>'timestamp')::double precision",
        "s->>'node_id'",
        "(s->>'gpu_index')::integer",
        *(f"(s->>'{name}')::double precision" for name in METRICS),
        "s->'quality'",
    ]
    # Duplicate IDs with identical content keep their first batch for provenance.
    connection.execute(
        sa.text(f"""
        INSERT INTO telemetry_samples ({", ".join(columns)})
        SELECT DISTINCT ON (b.run_pk, s->>'sample_id') {", ".join(values)}
        FROM batches b CROSS JOIN LATERAL jsonb_array_elements(b.payload->'samples') s
        ORDER BY b.run_pk, s->>'sample_id', b.received_at, b.id
    """)
    )
    connection.execute(
        sa.text("""
        UPDATE runs r SET
          batch_count=(SELECT count(*) FROM batches WHERE run_pk=r.id),
          sample_count=(SELECT count(*) FROM telemetry_samples WHERE run_pk=r.id),
          last_ingest_order=coalesce((SELECT max(ingest_order) FROM telemetry_samples WHERE run_pk=r.id),0),
          first_measurement_at=(SELECT min(measured_at) FROM telemetry_samples WHERE run_pk=r.id),
          last_measurement_at=(SELECT max(measured_at) FROM telemetry_samples WHERE run_pk=r.id),
          source_progress=coalesce((
            SELECT jsonb_agg(jsonb_build_object('node_id',p.node_id,'gpu_index',p.gpu_index,
              'sample_count',p.n,'last_measurement_at',p.latest) ORDER BY p.node_id,p.gpu_index)
            FROM (SELECT node_id,gpu_index,count(*) n,max(measured_at) latest
                  FROM telemetry_samples WHERE run_pk=r.id GROUP BY node_id,gpu_index) p
          ),'[]'::jsonb)
    """)
    )


def downgrade():
    op.drop_table("telemetry_samples")
    op.drop_index("ix_runs_cluster_created", table_name="runs")
    for name in (
        "sample_count",
        "batch_count",
        "last_ingest_order",
        "source_progress",
        "first_measurement_at",
        "last_measurement_at",
    ):
        op.drop_column("runs", name)
    op.drop_constraint(
        op.f("ck_publisher_credentials_permission"), "publisher_credentials", type_="check"
    )
    # Older application versions treat every credential as a publisher.
    op.execute(
        "UPDATE publisher_credentials SET revoked_at=coalesce(revoked_at,now()) WHERE permission='read'"
    )
    op.drop_column("publisher_credentials", "permission")
