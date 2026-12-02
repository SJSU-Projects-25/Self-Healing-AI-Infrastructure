import os
import secrets
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import delete
from sqlalchemy.engine import make_url

from lens.api.app import create_app
from lens.settings import Settings
from lens.storage.database import make_engine
from lens.storage.ingestion import BatchStore
from lens.storage.models import (
    BatchRecord,
    EmailDelivery,
    EvidenceWindow,
    IncidentCursor,
    IncidentEvent,
    IncidentRecord,
    IncidentStream,
    InferenceModel,
    MetricRollup,
    PredictionRecord,
    PublisherCredential,
    Run,
    SampleRecord,
    SchedulerBucket,
    TrainingRollup,
    TrainingStepRecord,
)

ROOT = Path(__file__).resolve().parents[2]


def migration_config(connection):
    config = Config(str(ROOT / "alembic.ini"))
    config.attributes["connection"] = connection
    return config


@pytest.fixture(scope="session")
def database_url():
    value = os.environ.get("LENS_TEST_DATABASE_URL")
    if not value:
        pytest.skip(
            "Set LENS_TEST_DATABASE_URL to a disposable PostgreSQL database ending in _test"
        )
    url = make_url(value)
    if not url.database or not url.database.endswith("_test"):
        pytest.fail("Integration tests require a disposable database whose name ends in _test")
    return value


@pytest.fixture(scope="session")
def migrated_engine(database_url):
    engine = make_engine(Settings(database_url))
    with engine.connect() as connection:
        command.upgrade(migration_config(connection), "head")
    yield engine
    engine.dispose()


@pytest.fixture
def database(migrated_engine):
    def clear():
        with migrated_engine.begin() as connection:
            for model in (
                EmailDelivery,
                SchedulerBucket,
                EvidenceWindow,
                MetricRollup,
                TrainingRollup,
                IncidentEvent,
                IncidentRecord,
                IncidentStream,
                IncidentCursor,
                PredictionRecord,
                TrainingStepRecord,
                SampleRecord,
                BatchRecord,
                Run,
                PublisherCredential,
                InferenceModel,
                IncidentCursor,
                IncidentStream,
                IncidentRecord,
                IncidentEvent,
            ):
                connection.execute(delete(model))

    clear()
    yield migrated_engine
    clear()


@pytest.fixture
def publisher(database):
    token = secrets.token_urlsafe(32)
    store = BatchStore(database)
    credential_id = store.create_publisher("integration test", "sjsu", token)
    return token, credential_id


@pytest.fixture
def api(database, database_url):
    with TestClient(create_app(Settings(database_url))) as client:
        yield client
