"""Server-side API client. Reader credentials never enter browser state."""

import os
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import ValidationError

from lens.contracts.queries import RunDetail, RunPage, SeriesResponse


class DashboardError(RuntimeError):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class TelemetryClient:
    def __init__(self):
        self.base_url = os.environ.get("LENS_API_URL", "http://127.0.0.1:8000").rstrip("/")
        parsed = urlsplit(self.base_url)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise DashboardError("Configure LENS_API_URL with the telemetry API address.")
        try:
            self._token = (
                Path(os.environ.get("LENS_READER_TOKEN_FILE", "secrets/reader_token"))
                .read_text()
                .strip()
            )
        except OSError:
            raise DashboardError(
                "Reader credentials are missing. Follow docs/monitoring.md to connect the dashboard."
            ) from None
        if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", self._token):
            raise DashboardError("The reader credential file is invalid.")

    def _get(self, path, model, **parameters):
        parameters = {key: value for key, value in parameters.items() if value is not None}
        url = self.base_url + "/api/v1/" + path
        if parameters:
            url += "?" + urlencode(parameters)
        request = Request(url, headers={"Authorization": "Bearer " + self._token})
        try:
            with build_opener(NoRedirect).open(request, timeout=10) as response:
                payload = response.read(8 * 1024 * 1024 + 1)
            if len(payload) > 8 * 1024 * 1024:
                raise DashboardError("The API response exceeded the dashboard limit.")
            return model.model_validate_json(payload)
        except HTTPError as error:
            if error.code in (401, 403):
                message = "The API rejected the reader credential. Check its role and revocation."
            elif error.code == 404:
                message = "This run is no longer available. Refresh the run list."
            elif error.code == 422:
                message = (
                    "The API rejected these filters. Select a smaller window or fewer sources."
                )
            else:
                message = "The telemetry API is unavailable. Check the API and database services."
            raise DashboardError(message) from None
        except (URLError, TimeoutError, OSError):
            raise DashboardError(
                "Cannot reach the telemetry API. Check that it is running."
            ) from None
        except ValidationError:
            raise DashboardError("The API response has an unsupported format.") from None

    def runs(self, *, cursor=None):
        return self._get("runs", RunPage, limit=50, cursor=cursor)

    def run(self, run_id):
        return self._get("runs/" + quote(run_id, safe=""), RunDetail)

    def series(self, run_id, **filters):
        return self._get("runs/" + quote(run_id, safe="") + "/series", SeriesResponse, **filters)
