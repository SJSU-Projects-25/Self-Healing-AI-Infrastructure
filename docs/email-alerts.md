# Optional email alerts

Email delivery is implemented but **disabled until SMTP credentials are supplied**.
The normal stack does not start the email service. Browser/in-app alerts continue
without it. Email runs separately from ingestion and model processing, so a mail
failure does not block incoming training measurements.

The intended recipient for this development installation is saved privately in
`secrets/email_config.json`. The template is incomplete: replace the SMTP host,
sender and username before enabling it. Never commit the configuration/password
or paste credentials into chat. For Gmail, enable two-step verification and use
an app password if available for that account; do not use the normal account
password. Another TLS SMTP service also works.

Example configuration (substitute your actual values):

```json
{
  "host": "smtp.gmail.com",
  "port": 587,
  "tls": "starttls",
  "username": "your-sender@gmail.com",
  "password_file": "/run/secrets/smtp_password",
  "sender": "your-sender@gmail.com",
  "recipient": "your-recipient@example.org",
  "cluster_id": "sjsu"
}
```

Put the SMTP password in `secrets/smtp_password` using your local editor, and set
both files to mode 0600. Schema `0009_email_delivery` must be applied first;
back up the existing database before upgrading as described in [the live runbook](live-workspace.md).
The optional override mounts both files as Docker secrets:

```bash
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -p lens-local-ingestion -f compose.yaml -f compose.email.yaml \
  --profile email up -d email
```

SMTP uses verified TLS, either STARTTLS on port 587 or `"tls": "tls"` on a
provider's implicit TLS port (commonly 465). Plaintext SMTP is not supported.
The config is read at startup; recreate the service after changing it.

## Delivery behavior and limits

- Only confirmed/recovered incidents from **live** runs in the configured cluster
  are eligible. Suspicions, replay, stale/future events and other clusters do not
  produce new email intents. Both pause and contention incidents can notify.
  Contiguous evidence resuming after a stale interval does not resend the initial
  confirmation email for the same incident.
- New events must have measurement and server event times within five minutes.
  Starting the service does not email an archive of old incidents. If the service
  is down for longer, older unqueued events are skipped.
- PostgreSQL records event/recipient receipts and retry attempts. A single sender
  lock prevents concurrent replicas from sending the same pending event at once.
  Failed attempts back off, up to ten attempts or one hour from the measurement,
  then expire. Error records contain exception classes, not SMTP response text.
- A successful SMTP handoff is recorded as `sent`; this does not prove inbox
  delivery. If the process crashes after SMTP accepts a message but before the
  database commits, a retry can duplicate that email. Stable Message-ID helps
  identify retries but cannot guarantee exactly-once delivery.
- Email contains job/node/model evidence and observation time. It does not claim
  a verified root cause, terminate a job or perform remediation.

Inspect the worker with the same Compose files and `logs --tail=50 email`.
Operator SQL against `email_deliveries` can inspect `status`, `attempts`,
`next_attempt_at`, `sent_at` and `last_error`; avoid printing recipient details
in shared logs. The current incident API's legacy
`external_notifications_enabled: false` field is not an email-service health
check. Real SMTP credentials, an actual inbox check and a provider outage drill
are still required before claiming email delivery is operational.
