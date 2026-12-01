from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any


class AdapterError(RuntimeError):
    """Raised for external data adapter failures."""


def _redact_url(url: str) -> str:
    parsed = urllib.parse.urlsplit(url)
    query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
    redacted_query = urllib.parse.urlencode([
        (key, "[REDACTED]" if key.lower() in {"apikey", "api_key", "key", "token"} else value)
        for key, value in query
    ])
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, parsed.path, redacted_query, parsed.fragment))


@dataclass(frozen=True)
class HttpJsonClient:
    base_url: str
    timeout: int = 20
    user_agent: str = "sports-edge-engine/0.1"

    def build_url(self, path: str, params: dict[str, Any] | None = None) -> str:
        query = urllib.parse.urlencode({k: v for k, v in (params or {}).items() if v is not None})
        url = self.base_url.rstrip("/") + "/" + path.lstrip("/")
        if query:
            url += "?" + query
        return url

    def get_any_json(self, path: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> Any:
        url = self.build_url(path, params)
        req_headers = {"User-Agent": self.user_agent, "Accept": "application/json"}
        req_headers.update(headers or {})
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            raise AdapterError(f"HTTP {exc.code} from {_redact_url(url)}") from exc
        except urllib.error.URLError as exc:
            raise AdapterError(f"Network error from {_redact_url(url)}: {exc.reason}") from exc
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise AdapterError(f"Invalid JSON from {_redact_url(url)}") from exc

    def get_json(self, path: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> dict[str, Any]:
        data = self.get_any_json(path, params, headers)
        if not isinstance(data, dict):
            raise AdapterError(f"Expected JSON object from {_redact_url(self.build_url(path, params))}")
        return data

    def get_json_list(self, path: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> list[Any]:
        data = self.get_any_json(path, params, headers)
        if not isinstance(data, list):
            raise AdapterError(f"Expected JSON array from {_redact_url(self.build_url(path, params))}")
        return data
