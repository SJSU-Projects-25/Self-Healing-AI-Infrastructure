"""Provision and revoke cluster-scoped publisher tokens without printing secrets."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
from pathlib import Path
from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy.exc import SQLAlchemyError

from lens.contracts.telemetry import Identifier
from lens.settings import Settings
from lens.storage.database import make_engine
from lens.storage.ingestion import BatchStore


def write_secret(path: Path, value: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(value + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    except OSError:
        path.unlink(missing_ok=True)
        raise


def init_local_secrets(directory: Path) -> dict:
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    password_file = directory / "postgres_password"
    url_file = directory / "database_url"
    if password_file.exists() or url_file.exists():
        raise ValueError("Database secret files already exist; refusing to overwrite them")
    password = secrets.token_urlsafe(32)
    created = []
    try:
        for path, value in [
            (password_file, password),
            (url_file, f"postgresql+psycopg://lens:{password}@postgres:5432/lens"),
        ]:
            write_secret(path, value)
            created.append(path)
    except OSError:
        for path in created:
            path.unlink()
        raise
    return {"directory": str(directory), "status": "created"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    init = subcommands.add_parser("init-local-secrets")
    init.add_argument("--directory", type=Path, default=Path("secrets"))
    for name in ("create-publisher", "create-reader", "create-operator"):
        create = subcommands.add_parser(name)
        create.add_argument("--name", required=True)
        create.add_argument("--cluster-id", required=True)
        create.add_argument("--token-file", required=True, type=Path)
    revoke = subcommands.add_parser("revoke-publisher", aliases=["revoke-credential"])
    revoke.add_argument("--credential-id", required=True, type=UUID)
    args = parser.parse_args(argv)
    engine = None
    try:
        if args.command == "init-local-secrets":
            result = init_local_secrets(args.directory)
        else:
            engine = make_engine(Settings.from_env())
            store = BatchStore(engine)
            if args.command in ("create-publisher", "create-reader", "create-operator"):
                TypeAdapter(Identifier).validate_python(args.cluster_id)
                if not args.name.strip() or len(args.name) > 128:
                    raise ValueError("Publisher name must contain 1 to 128 characters")
                token = secrets.token_urlsafe(32)
                write_secret(args.token_file, token)
                try:
                    credential_id = store.create_publisher(
                        args.name,
                        args.cluster_id,
                        token,
                        permission={"create-reader": "read", "create-operator": "operate"}.get(
                            args.command, "publish"
                        ),
                    )
                except Exception:
                    args.token_file.unlink()
                    raise
                result = {"credential_id": str(credential_id), "token_file": str(args.token_file)}
            else:
                if not store.revoke_publisher(args.credential_id):
                    raise ValueError("Publisher credential was not found")
                result = {"credential_id": str(args.credential_id), "status": "revoked"}
        print(json.dumps(result))
        return 0
    except SQLAlchemyError:
        print("Database operation failed; check the connection and migrations", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Publisher setup failed: {error}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
