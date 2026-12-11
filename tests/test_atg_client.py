"""Tests for AtgApiClient caching, rate limiting, retries, and pre-race snapshots."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import httpx
import pytest

from src.data.atg_client import AtgApiClient, AtgApiError
from src.data.cache import RawJsonCache


def test_client_caches_calendar_response(tmp_path: Path) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"date": "2025-11-15", "tracks": [], "games": {}})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = RawJsonCache(tmp_path / "raw")
    client = AtgApiClient(
        cache=cache,
        http_client=http_client,
        min_request_interval_seconds=0.0,
    )

    first = client.get_calendar_day(date(2025, 11, 15))
    second = client.get_calendar_day(date(2025, 11, 15))

    assert first.date == "2025-11-15"
    assert second.date == "2025-11-15"
    assert calls == 1
    assert cache.calendar_path(date(2025, 11, 15)).exists()


def test_client_retries_on_429_and_enforces_rate_limit(tmp_path: Path) -> None:
    attempts = 0
    sleeps: list[float] = []
    now = 100.0

    def fake_clock() -> float:
        return now

    def fake_sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return httpx.Response(
            200, json={"id": "2025-11-15_14_1", "date": "2025-11-15", "number": 1}
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AtgApiClient(
        cache=RawJsonCache(tmp_path / "raw"),
        http_client=http_client,
        min_request_interval_seconds=0.25,
        backoff_base_seconds=0.5,
        sleep_fn=fake_sleep,
        clock_fn=fake_clock,
    )

    race = client.get_race("2025-11-15_14_1")
    assert race.id == "2025-11-15_14_1"
    assert attempts == 2
    assert sleeps[0] == pytest.approx(0.5)


def test_client_raises_on_non_retryable_status(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "not found"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AtgApiClient(
        cache=RawJsonCache(tmp_path / "raw"),
        http_client=http_client,
        min_request_interval_seconds=0.0,
    )

    with pytest.raises(AtgApiError, match="HTTP 404"):
        client.get_game("V85_missing")


def test_snapshot_game_persists_timestamped_file(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"id": "V85_2025-11-15_14_3", "type": "V85", "races": []},
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = RawJsonCache(tmp_path / "raw")
    client = AtgApiClient(
        cache=cache,
        http_client=http_client,
        min_request_interval_seconds=0.0,
    )

    ts = datetime(2025, 11, 15, 14, 30, 0, tzinfo=UTC)
    game, saved_path = client.snapshot_game("V85_2025-11-15_14_3", snapshot_time=ts)

    assert game.id == "V85_2025-11-15_14_3"
    assert Path(saved_path).name == "20251115T143000Z.json"
    assert Path(saved_path).exists()
