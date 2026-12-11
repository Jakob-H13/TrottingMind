"""Polite, cache-aware HTTP client for the ATG Racing Info API."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import Any

import httpx

from src.data.cache import RawJsonCache
from src.data.schemas import CalendarDayResponse, GameResponse, RaceData

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://www.atg.se/services/racinginfo/v1/api"
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class AtgApiError(RuntimeError):
    """Raised when an ATG API request fails after retries."""


class AtgApiClient:
    """HTTP client for ATG's public racinginfo API with rate limiting, retries, and caching."""

    def __init__(
        self,
        *,
        cache: RawJsonCache | None = None,
        base_url: str = DEFAULT_BASE_URL,
        min_request_interval_seconds: float = 0.25,
        timeout_seconds: float = 20.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cache = cache or RawJsonCache()
        self.base_url = base_url.rstrip("/")
        self.min_request_interval_seconds = min_request_interval_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_request_at: float | None = None
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=timeout_seconds,
            headers={
                "User-Agent": "TrottingMind/0.1 (+https://github.com/Jakob-H13/TrottingMind)",
                "Accept": "application/json",
            },
        )

    def __enter__(self) -> AtgApiClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def get_calendar_day(self, day: date, *, use_cache: bool = True) -> CalendarDayResponse:
        """Fetch daily calendar of tracks and games for ``day``."""
        cache_path = self.cache.calendar_path(day)
        payload = self.cache.load(cache_path) if use_cache else None
        if payload is None:
            payload = self._get_json(f"/calendar/day/{day.isoformat()}")
            self.cache.save(cache_path, payload, overwrite=not use_cache)
        return CalendarDayResponse.model_validate(payload)

    def get_game(self, game_id: str, *, use_cache: bool = True) -> GameResponse:
        """Fetch full game card and results for ``game_id``."""
        cache_path = self.cache.game_path(game_id)
        payload = self.cache.load(cache_path) if use_cache else None
        if payload is None:
            payload = self._get_json(f"/games/{game_id}")
            self.cache.save(cache_path, payload, overwrite=not use_cache)
        return GameResponse.model_validate(payload)

    def get_race(self, race_id: str, *, use_cache: bool = True) -> RaceData:
        """Fetch full race card and results for ``race_id``."""
        cache_path = self.cache.race_path(race_id)
        payload = self.cache.load(cache_path) if use_cache else None
        if payload is None:
            payload = self._get_json(f"/races/{race_id}")
            self.cache.save(cache_path, payload, overwrite=not use_cache)
        return RaceData.model_validate(payload)

    def snapshot_game(
        self,
        game_id: str,
        *,
        snapshot_time: datetime | None = None,
    ) -> tuple[GameResponse, str]:
        """Fetch live game data and persist a timestamped pre-race snapshot."""
        payload = self._get_json(f"/games/{game_id}")
        path = self.cache.snapshot_path(game_id, snapshot_time=snapshot_time)
        saved_path = self.cache.save(path, payload, overwrite=True)
        return GameResponse.model_validate(payload), str(saved_path)

    def _throttle(self) -> None:
        if self._last_request_at is None or self.min_request_interval_seconds <= 0:
            self._last_request_at = self._clock()
            return
        elapsed = self._clock() - self._last_request_at
        remaining = self.min_request_interval_seconds - elapsed
        if remaining > 0:
            self._sleep(remaining)
        self._last_request_at = self._clock()

    def _get_json(self, endpoint: str) -> dict[str, Any]:
        url = f"{self.base_url}{endpoint}"
        last_error: Exception | None = None

        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                response = self._client.get(url)
            except httpx.TransportError as exc:
                last_error = exc
                if attempt < self.max_retries:
                    delay = self.backoff_base_seconds * (2**attempt)
                    logger.warning(
                        "Transport error on %s (attempt %d/%d): %s; retrying in %.2fs",
                        endpoint,
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                        delay,
                    )
                    self._sleep(delay)
                    continue
                raise AtgApiError(f"ATG API transport error for {endpoint}: {exc}") from exc

            if response.status_code == 200:
                data = response.json()
                if not isinstance(data, dict):
                    raise AtgApiError(f"Expected JSON object from {endpoint}, got {type(data)}")
                return data

            if response.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                delay = self.backoff_base_seconds * (2**attempt)
                logger.warning(
                    "HTTP %d on %s (attempt %d/%d); retrying in %.2fs",
                    response.status_code,
                    endpoint,
                    attempt + 1,
                    self.max_retries + 1,
                    delay,
                )
                self._sleep(delay)
                continue

            raise AtgApiError(f"ATG API returned HTTP {response.status_code} for {endpoint}")

        raise AtgApiError(f"ATG API request failed for {endpoint}: {last_error}")
