from __future__ import annotations

import json
import logging
import os
import random
import re
import tempfile
import threading
import time
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from boe_rag.config import Settings
from boe_rag.utils import date_to_boe, parse_iso_date, sha256_text

logger = logging.getLogger(__name__)
# e.g. BOE-A-2015-10565; rejects "/", "..", "?" and other URL path injection.
_BOE_ID_RE = re.compile(r"BOE-[A-Z]-\d{4}-\d{1,6}")
# 4xx answers that can succeed on a later attempt; any other 4xx is final.
_RETRYABLE_CLIENT_STATUSES = {408, 425, 429}


class BoeRequestError(RuntimeError):
    """A BOE request failed; ``status_code`` holds the last HTTP status, if any."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class BoeClient:
    """Conservative client for the public BOE open-data endpoints."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.boe_base_url.rstrip("/")
        self._last_request = 0.0
        self._rate_lock = threading.Lock()
        self._client = httpx.Client(
            timeout=settings.boe_request_timeout,
            verify=settings.boe_verify_tls,
            follow_redirects=True,
            headers={
                "User-Agent": settings.boe_user_agent,
                "Accept-Language": "es",
            },
            # Request hooks also run for every redirect hop, so a redirect can
            # never take the client outside the configured BOE host (SSRF).
            event_hooks={"request": [self._check_request_host]},
        )
        settings.raw_dir.mkdir(parents=True, exist_ok=True)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> BoeClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def _origin(url: httpx.URL) -> tuple[str, str, int | None]:
        """Normalized (scheme, host, effective port) of ``url``."""
        scheme = url.scheme.lower()
        port = url.port or {"https": 443, "http": 80}.get(scheme)
        return scheme, (url.host or "").lower(), port

    def _same_origin(self, url: httpx.URL) -> bool:
        # Scheme, host and effective port must all match base_url: a redirect to
        # another port or an https->http downgrade is refused like a foreign host.
        return self._origin(url) == self._origin(httpx.URL(self.base_url))

    def _check_request_host(self, request: httpx.Request) -> None:
        if not self._same_origin(request.url):
            raise httpx.RequestError(
                f"Refusing to fetch non-BOE host: {request.url.scheme}://{request.url.host}"
                f"{'' if request.url.port is None else f':{request.url.port}'}",
                request=request,
            )

    def _validate_url(self, url: str) -> str:
        absolute = urljoin(f"{self.base_url}/", url)
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported URL scheme: {parsed.scheme}")
        if not self._same_origin(httpx.URL(absolute)):
            raise ValueError(f"Refusing to fetch non-BOE host: {parsed.netloc}")
        return absolute

    def _throttle(self) -> None:
        with self._rate_lock:
            interval = self.settings.boe_request_interval_seconds
            elapsed = time.monotonic() - self._last_request
            if elapsed < interval:
                time.sleep(interval - elapsed)
            self._last_request = time.monotonic()

    def _cache_path(self, namespace: str, key: str, suffix: str) -> Path:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in key)
        if len(safe) > 150:
            safe = f"{safe[:80]}-{sha256_text(key)[:16]}"
        path = self.settings.raw_dir / namespace / f"{safe}{suffix}"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def _cache_is_fresh(path: Path, ttl_seconds: float | None) -> bool:
        if not path.exists():
            return False
        if ttl_seconds is None or ttl_seconds < 0:
            return True
        age = max(0.0, time.time() - path.stat().st_mtime)
        return age <= ttl_seconds

    @staticmethod
    def _write_cache(cache_path: Path, content: bytes) -> None:
        """Atomic cache write through a temporary file unique to this write.

        The temporary name used to be fixed (``<cache>.tmp``): two ingestion jobs
        fetching the same sumario at once (MAX_INGESTION_WORKERS > 1, a day job
        overlapping a range job) wrote to the same file, and one could rename the
        other's half-written file into place. Past sumarios are cached with no
        TTL, so a truncated XML stayed there and broke that day until a forced
        re-download.
        """
        fd, temp_name = tempfile.mkstemp(
            dir=cache_path.parent, prefix=f".{cache_path.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(content)
            os.replace(temp_name, cache_path)
        except BaseException:
            Path(temp_name).unlink(missing_ok=True)
            raise

    def _request(
        self,
        url: str,
        *,
        accept: str,
        cache_path: Path | None = None,
        cache_ttl_seconds: float | None = None,
        force: bool = False,
        params: dict[str, Any] | None = None,
    ) -> bytes:
        if (
            cache_path
            and not force
            and self._cache_is_fresh(cache_path, cache_ttl_seconds)
        ):
            return cache_path.read_bytes()

        absolute = self._validate_url(url)
        last_error: Exception | None = None
        for attempt in range(1, self.settings.boe_max_retries + 1):
            try:
                self._throttle()
                response = self._client.get(absolute, params=params, headers={"Accept": accept})
                response.raise_for_status()
                content = response.content
                if cache_path:
                    self._write_cache(cache_path, content)
                return content
            except (httpx.HTTPError, OSError) as exc:
                last_error = exc
                if attempt >= self.settings.boe_max_retries:
                    break
                if isinstance(exc, httpx.HTTPStatusError):
                    code = exc.response.status_code
                    # A 404 (e.g. no sumario on a Sunday) or 403 will not change on
                    # retry: fail fast instead of sleeping through the backoff.
                    if 400 <= code < 500 and code not in _RETRYABLE_CLIENT_STATUSES:
                        break
                delay = min(8.0, (2 ** (attempt - 1)) + random.random())
                logger.warning(
                    "BOE request failed (%s/%s), retrying in %.1fs: %s",
                    attempt,
                    self.settings.boe_max_retries,
                    delay,
                    exc,
                )
                time.sleep(delay)
        status_code = (
            last_error.response.status_code
            if isinstance(last_error, httpx.HTTPStatusError)
            else None
        )
        raise BoeRequestError(
            f"BOE request failed for {absolute}: {last_error}", status_code=status_code
        ) from last_error

    @staticmethod
    def _catalog_query(value: str) -> str:
        """Return the JSON query envelope required by the BOE consolidated API."""
        raw = value.strip()
        if not raw:
            raise ValueError("Catalog query cannot be empty")
        if raw.startswith("{"):
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError("Invalid JSON in consolidated catalog query") from exc
            if not isinstance(payload, dict):
                raise ValueError("Consolidated catalog query JSON must be an object")
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        advanced = any(
            token in raw
            for token in (
                "ambito@codigo:",
                "departamento@codigo:",
                "rango@codigo:",
                "fecha_disposicion:",
                "numero_oficial:",
                "titulo:",
                "fecha_publicacion:",
                "diario_numero:",
                "vigencia_agotada:",
                "estado_consolidacion@codigo:",
                "materia@codigo:",
                "texto:",
            )
        )
        if advanced:
            expression = raw
        else:
            escaped = raw.replace("\\", "\\\\").replace('"', '\\"')
            expression = f'texto:"{escaped}"'
        payload = {
            "query": {"query_string": {"query": expression}, "range": {}},
            "sort": [],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    def get_sumario_xml(self, value: str, *, force: bool = False) -> bytes:
        day = date_to_boe(value)
        cache = self._cache_path("sumarios", day, ".xml")
        parsed_day = parse_iso_date(day)
        cache_ttl = (
            -1.0
            if parsed_day is not None and parsed_day < date.today()
            else self.settings.boe_sumario_cache_ttl_seconds
        )
        return self._request(
            f"/datosabiertos/api/boe/sumario/{day}",
            accept="application/xml",
            cache_path=cache,
            cache_ttl_seconds=cache_ttl,
            force=force,
        )

    def list_consolidated(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        query: str | None = None,
        offset: int = 0,
        limit: int = 50,
        force: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"offset": offset, "limit": limit}
        if from_date:
            params["from"] = date_to_boe(from_date)
        if to_date:
            params["to"] = date_to_boe(to_date)
        if query:
            params["query"] = self._catalog_query(query)
        cache_key = json.dumps(params, sort_keys=True, ensure_ascii=False)
        cache = self._cache_path("consolidated_catalog", cache_key, ".json")
        content = self._request(
            "/datosabiertos/api/legislacion-consolidada",
            accept="application/json",
            cache_path=cache,
            cache_ttl_seconds=self.settings.boe_catalog_cache_ttl_seconds,
            force=force,
            params=params,
        )
        payload = json.loads(content.decode("utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError("Unexpected BOE catalog response")
        return payload

    def get_consolidated_xml(self, document_id: str, *, force: bool = False) -> bytes:
        if not _BOE_ID_RE.fullmatch(document_id):
            raise ValueError(f"Invalid BOE identifier: {document_id}")
        cache = self._cache_path("consolidated", document_id, ".xml")
        return self._request(
            f"/datosabiertos/api/legislacion-consolidada/id/{document_id}",
            accept="application/xml",
            cache_path=cache,
            cache_ttl_seconds=self.settings.boe_consolidated_cache_ttl_seconds,
            force=force,
        )

    def get_original_xml(
        self, source_url: str, document_id: str, *, force: bool = False
    ) -> bytes:
        cache = self._cache_path("original", document_id, ".xml")
        return self._request(
            source_url,
            accept="application/xml,text/xml",
            cache_path=cache,
            force=force,
        )
