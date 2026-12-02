import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from model.health_monitor import classify_rows, load_health_model

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "model/serving-manifest.json"


@pytest.mark.model
def test_active_model_bundle_matches_its_versioned_serving_manifest():
    # The original manifest remains a historical reference to cd7501b. The active
    # retrained artifact has its own verified version; do not rewrite old hashes.
    manifest = json.loads(MANIFEST.read_text())
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    runtime = manifest["runtime"]
    assert sklearn.__version__ == runtime["scikit_learn"]
    assert np.__version__ == runtime["numpy"]
    assert pd.__version__ == runtime["pandas"]
    assert joblib.__version__ == runtime["joblib"]


@pytest.mark.model
def test_legacy_predictions_on_healthy_and_contention_samples():
    frame = pd.read_csv(ROOT / "tests/fixtures/legacy_health_samples.csv")
    expected = frame.pop("expected_class")
    model = load_health_model(ROOT / "model/health_random_forest.joblib")
    rows = classify_rows(model, frame)
    assert rows["predicted_class"].tolist() == expected.tolist()
    assert rows["predicted_state"].value_counts().to_dict() == {"healthy": 120, "ib_contention": 40}
