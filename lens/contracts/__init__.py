"""Versioned ingestion contracts shared by producers and the external service."""

from .telemetry import BatchReceipt, TelemetryBatch, parse_batch, parse_json_object

__all__ = ["BatchReceipt", "TelemetryBatch", "parse_batch", "parse_json_object"]
