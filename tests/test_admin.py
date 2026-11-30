import stat

import pytest

from lens.admin import init_local_secrets, main, write_secret


def test_local_database_secrets_are_private_and_never_overwritten(tmp_path):
    directory = tmp_path / "secrets"
    result = init_local_secrets(directory)
    password = (directory / "postgres_password").read_text().strip()
    assert len(password) >= 32
    assert password in (directory / "database_url").read_text()
    assert password not in str(result)
    assert stat.S_IMODE((directory / "database_url").stat().st_mode) == 0o600
    with pytest.raises(ValueError, match="refusing to overwrite"):
        init_local_secrets(directory)
    assert (directory / "postgres_password").read_text().strip() == password


def test_secret_writer_does_not_replace_an_existing_token(tmp_path):
    path = tmp_path / "token"
    write_secret(path, "first-token")
    with pytest.raises(FileExistsError):
        write_secret(path, "second-token")
    assert path.read_text().strip() == "first-token"


def test_failed_credential_creation_removes_the_unregistered_token(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv(
        "LENS_DATABASE_URL", "postgresql+psycopg://unused:private@127.0.0.1:1/lens_test"
    )
    monkeypatch.delenv("LENS_DATABASE_URL_FILE", raising=False)
    path = tmp_path / "unregistered-token"
    result = main(
        ["create-publisher", "--name", "test", "--cluster-id", "sjsu", "--token-file", str(path)]
    )
    assert result == 1
    assert not path.exists()
    output = capsys.readouterr()
    assert "private" not in output.out + output.err
