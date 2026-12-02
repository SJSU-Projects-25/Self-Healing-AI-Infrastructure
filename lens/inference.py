"""Verify the saved bundle and run bounded, explicitly experimental inference."""

import hashlib
import importlib
import json
import math
import platform
from pathlib import Path

from lens.contracts.telemetry import METRICS

ROOT = Path(__file__).resolve().parents[1]


class VerifiedModel:
    def __init__(self, root=ROOT, manifest_path=None):
        import joblib
        import numpy as np
        import pandas as pd
        import sklearn

        self.root = Path(root).resolve()
        body = Path(manifest_path or self.root / "model/serving-manifest.json").read_bytes()
        self.manifest = json.loads(body)
        self.manifest_hash = hashlib.sha256(body).hexdigest()
        manifest = self.manifest
        if (
            manifest.get("schema_version") != "serving-model-v1"
            or manifest.get("stage") != "experimental"
        ):
            raise ValueError("Unsupported serving manifest or release stage")
        for name, expected in manifest["sha256"].items():
            path = (self.root / name).resolve()
            if (
                not path.is_relative_to(self.root)
                or hashlib.sha256(path.read_bytes()).hexdigest() != expected
            ):
                raise ValueError(f"Model bundle checksum mismatch: {name}")
        actual = {
            "python": ".".join(platform.python_version_tuple()[:2]),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        }
        if actual != manifest["runtime"]:
            raise ValueError("Serving runtime differs from the verified bundle")
        # These are trusted, checksummed repository files, never uploaded pickles.
        module = importlib.import_module("model.health_monitor")
        self.model = module.load_health_model(self.root / "model/health_random_forest.joblib")
        if (
            list(self.model.feature_names_in_) != manifest["features"]
            or list(module.HEALTH_FEATURES) != manifest["features"]
        ):
            raise ValueError("Saved model feature schema differs from the serving manifest")
        if self.model.classes_.tolist() != [0, 1, 2] or manifest["classes"] != {
            "0": "healthy",
            "1": "allreduce_pause",
            "2": "ib_contention",
        }:
            raise ValueError("Unexpected model class mapping")
        if self.model.allreduce_pause_threshold != manifest["allreduce_pause_threshold"]:
            raise ValueError("Saved threshold differs from the serving manifest")
        parallel = {
            name: 1
            for name in self.model.get_params()
            if name == "n_jobs" or name.endswith("__n_jobs")
        }
        self.model.set_params(**parallel)
        self.classify = module.classify_rows
        self.model_version = manifest["model_version"]
        self.feature_version = manifest["feature_version"]
        self.policy = manifest["eligibility"]

    def prepare(self, row, *, mode, single_gpu, step=None):
        """Resolve step context only backward; never impute absent critical metrics."""
        result = dict(row)
        result.update(
            timestamp=row["measured_at"], step_source=None, step_observed_at=None, problem=None
        )
        if not single_gpu or row["gpu_index"] < 0:
            result["problem"] = ("unsupported", "single_gpu_scope_required")
            return result
        quality = dict(row["quality"])
        observed = row["step_time_observed_at"]
        if (
            row["ddp_step_time_ms"] is not None
            and quality.get("ddp_step_time_ms") is None
            and observed is not None
            and 0 <= row["measured_at"] - observed <= self.policy["max_step_age_seconds"]
        ):
            result.update(step_source="telemetry", step_observed_at=observed)
        elif (
            mode == "replay"
            and row["ddp_step_time_ms"] is not None
            and quality.get("ddp_step_time_ms") == "legacy_alignment_unknown"
        ):
            result["step_source"] = "legacy_replay_proxy"
            quality.pop("ddp_step_time_ms", None)
        elif (
            step is not None
            and 0
            <= row["measured_at"] - step["completed_at"]
            <= self.policy["max_step_age_seconds"]
        ):
            result.update(
                ddp_step_time_ms=step["duration_ms"],
                step_source="completed_step",
                step_observed_at=step["completed_at"],
            )
            quality.pop("ddp_step_time_ms", None)
        else:
            result["problem"] = ("unavailable", "completed_step_missing_or_stale")
        for name in METRICS:
            value = result[name]
            if value is None or quality.get(name) is not None:
                result["problem"] = result["problem"] or (
                    "unavailable",
                    "missing_or_flagged_" + name,
                )
            elif not math.isfinite(value) or abs(value) > 1e30:
                result["problem"] = ("unsupported", "numeric_range")
        interval = row["polling_interval_actual"]
        if interval is None or not 0 < interval <= self.policy["max_gap_seconds"]:
            result["problem"] = result["problem"] or (
                "unavailable",
                "polling_interval_missing_or_unsupported",
            )
        elif any(
            abs(result[name] / interval) > 1e30
            for name in (
                "ib_port_xmit_wait_delta",
                "ib_port_xmit_data_delta",
                "ib_port_xmit_packets_delta",
            )
            if result[name] is not None
        ):
            result["problem"] = ("unsupported", "numeric_range")
        return result

    def predict_stream(self, rows, *, target_ids, last_measured_at=None):
        import pandas as pd

        outputs, segment = [], []

        def flush():
            if not segment:
                return
            frame = pd.DataFrame(segment)
            eligible = {
                row["sample_id"]
                for row in segment
                if row["sample_id"] in target_ids
                and row["timestamp"] - segment[0]["timestamp"] >= self.policy["history_seconds"]
            }
            classified = self.classify(self.model, frame) if eligible else None
            predictions = (
                {row["sample_id"]: row for row in classified.to_dict("records")}
                if classified is not None
                else {}
            )
            for row in segment:
                if row["sample_id"] not in target_ids:
                    continue
                result = {
                    "sample_id": row["sample_id"],
                    "status": "warming_up",
                    "reason": "need_30s_contiguous_history",
                    "predicted_state": None,
                    "probabilities": None,
                    "step_source": row["step_source"],
                    "step_observed_at": row["step_observed_at"],
                    "context_start": segment[0]["timestamp"],
                }
                if last_measured_at is not None and row["timestamp"] <= last_measured_at:
                    result.update(status="late_data", reason="historical_recomputation_required")
                elif row["sample_id"] in eligible:
                    prediction = predictions[row["sample_id"]]
                    probabilities = {
                        state: float(prediction["probability_" + state])
                        for state in self.manifest["classes"].values()
                    }
                    if (
                        not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
                        or abs(sum(probabilities.values()) - 1) > 1e-6
                    ):
                        raise ValueError("Invalid model probabilities")
                    result.update(
                        status="predicted",
                        reason=None,
                        predicted_state=prediction["predicted_state"],
                        probabilities=probabilities,
                    )
                outputs.append(result)

        previous = None
        for row in rows:
            if row["problem"]:
                flush()
                segment = []
                if row["sample_id"] in target_ids:
                    status, reason = row["problem"]
                    outputs.append(
                        {
                            "sample_id": row["sample_id"],
                            "status": status,
                            "reason": reason,
                            "predicted_state": None,
                            "probabilities": None,
                            "step_source": row["step_source"],
                            "step_observed_at": row["step_observed_at"],
                            "context_start": None,
                        }
                    )
                previous = None
                continue
            if previous is not None and (
                row["timestamp"] - previous["timestamp"] > self.policy["max_gap_seconds"]
                or (
                    row["sample_sequence"] is not None
                    and previous["sample_sequence"] is not None
                    and row["sample_sequence"] != previous["sample_sequence"] + 1
                )
            ):
                flush()
                segment = []
            segment.append(row)
            previous = row
        flush()
        return outputs
