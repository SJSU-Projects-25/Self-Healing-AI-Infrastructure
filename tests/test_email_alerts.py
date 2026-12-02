from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from lens.email_alerts import MailSettings, send_email


def settings(**values):
    return MailSettings(
        host="smtp.example.org",
        sender="lens@example.org",
        recipient="operator@example.org",
        cluster_id="sjsu",
        **values,
    )


def test_email_config_rejects_header_injection_and_partial_auth():
    for values in (dict(username="user"), dict(tls="none"), dict(port=0)):
        with pytest.raises(ValidationError):
            settings(**values)
    for mailbox in ("a@example.org\nBcc: other@example.org", "missing-domain", "a@b, c@d"):
        with pytest.raises((ValidationError, ValueError)):
            MailSettings(
                host="smtp.example.org",
                sender=mailbox,
                recipient="operator@example.org",
                cluster_id="sjsu",
            )


def test_smtp_encrypts_before_auth_and_checks_recipient_refusal(tmp_path):
    password = tmp_path / "password"
    password.write_text("private\n")
    config = settings(username="sender", password_file=password)
    with patch("lens.email_alerts.smtplib.SMTP") as factory:
        smtp = factory.return_value.__enter__.return_value
        smtp.send_message.return_value = {}
        message = MagicMock()
        send_email(config, message)
        assert [call[0] for call in smtp.method_calls] == [
            "ehlo",
            "starttls",
            "ehlo",
            "login",
            "send_message",
        ]
        smtp.login.assert_called_once_with("sender", "private")
        smtp.send_message.return_value = {"operator@example.org": (550, b"refused")}
        with pytest.raises(Exception, match="operator"):
            send_email(config, message)
