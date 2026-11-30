"""Explicit database configuration shared by the API, migrations, and admin CLI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


@dataclass(frozen=True)
class Settings:
    database_url: str = field(repr=False)

    def __post_init__(self) -> None:
        try:
            url = make_url(self.database_url)
        except ArgumentError as error:
            raise ValueError("LENS_DATABASE_URL is not a valid database URL") from error
        if url.drivername != "postgresql+psycopg" or not url.host or not url.database:
            raise ValueError("Use a postgresql+psycopg URL with an explicit host and database")

    @classmethod
    def from_env(cls) -> Settings:
        value = os.environ.get("LENS_DATABASE_URL")
        filename = os.environ.get("LENS_DATABASE_URL_FILE")
        if bool(value) == bool(filename):
            raise ValueError("Set exactly one of LENS_DATABASE_URL or LENS_DATABASE_URL_FILE")
        return cls(Path(filename).read_text().strip() if filename else value)
