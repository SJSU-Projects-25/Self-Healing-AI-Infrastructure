import json
from pathlib import Path

import pytest


@pytest.fixture
def batch_payload():
    return json.loads((Path(__file__).parent / "fixtures/telemetry-v1.json").read_text())


@pytest.fixture
def progress_payload():
    return json.loads((Path(__file__).parent / "fixtures/training-progress-v1.json").read_text())
