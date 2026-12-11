"""Tests for Parquet/DuckDB storage and historical ingestion orchestration."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from src.data.atg_client import AtgApiClient
from src.data.cache import RawJsonCache
from src.data.ingest import (
    fetch_upcoming_game_snapshot,
    ingest_date_range,
    list_games_for_date,
    rebuild_from_cache,
)
from src.data.schemas import RaceData
from src.data.storage import RaceDataStore, flatten_race_to_frames


def _sample_race(
    race_id: str, number: int, *, sport: str = "trot", with_v85: bool = False
) -> dict[str, Any]:
    pools_1: dict[str, Any] = {"vinnare": {"odds": 250}, "plats": {"minOdds": 120, "maxOdds": 130}}
    pools_2: dict[str, Any] = {"vinnare": {"odds": 680}, "plats": {"minOdds": 210, "maxOdds": 240}}
    if with_v85:
        pools_1["V85"] = {"betDistribution": 4200}
        pools_2["V85"] = {"betDistribution": 1500}

    return {
        "id": race_id,
        "name": f"Race {number}",
        "date": "2025-11-15",
        "number": number,
        "distance": 2140,
        "startMethod": "auto",
        "prize": "Pris: 100.000-50.000 kr.",
        "sport": sport,
        "status": "results",
        "track": {"id": 14, "name": "Eskilstuna", "countryCode": "SE", "condition": "light"},
        "starts": [
            {
                "number": 1,
                "postPosition": 1,
                "distance": 2140,
                "horse": {"id": 101, "name": "Alpha", "age": 4, "sex": "gelding", "money": 300000},
                "driver": {"id": 10, "firstName": "Örjan", "lastName": "Kihlström"},
                "result": {
                    "place": 1,
                    "finishOrder": 1,
                    "kmTime": {"minutes": 1, "seconds": 13, "tenths": 2},
                    "finalOdds": 2.5,
                },
                "pools": pools_1,
            },
            {
                "number": 2,
                "postPosition": 2,
                "distance": 2140,
                "horse": {"id": 102, "name": "Beta", "age": 5, "sex": "mare", "money": 250000},
                "driver": {"id": 11, "firstName": "Magnus", "lastName": "Djuse"},
                "result": {
                    "place": 2,
                    "finishOrder": 2,
                    "kmTime": {"minutes": 1, "seconds": 13, "tenths": 5},
                    "finalOdds": 6.8,
                },
                "pools": pools_2,
            },
        ],
    }


def test_ingest_date_range_stores_parquet_deduplicates_and_queries_duckdb(tmp_path: Path) -> None:
    calendar_payload = {
        "date": "2025-11-15",
        "tracks": [
            {
                "id": 14,
                "name": "Eskilstuna",
                "sport": "trot",
                "countryCode": "SE",
                "races": [
                    {"id": "2025-11-15_14_1", "number": 1, "status": "results"},
                    {"id": "2025-11-15_14_3", "number": 3, "status": "results"},
                ],
            },
            {
                "id": 99,
                "name": "Bro Park",
                "sport": "gallop",
                "countryCode": "SE",
                "races": [{"id": "2025-11-15_99_1", "number": 1, "status": "results"}],
            },
        ],
        "games": {
            "V85": [
                {
                    "id": "V85_2025-11-15_14_3",
                    "status": "results",
                    "tracks": [14],
                    "races": ["2025-11-15_14_3"],
                }
            ]
        },
    }

    routes: dict[str, dict[str, Any]] = {
        "/calendar/day/2025-11-15": calendar_payload,
        "/games/V85_2025-11-15_14_3": {
            "id": "V85_2025-11-15_14_3",
            "type": "V85",
            "races": [_sample_race("2025-11-15_14_3", 3, with_v85=True)],
        },
        "/races/2025-11-15_14_1": _sample_race("2025-11-15_14_1", 1, with_v85=False),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/services/racinginfo/v1/api")
        if path in routes:
            return httpx.Response(200, json=routes[path])
        return httpx.Response(404, json={"error": f"unexpected path {path}"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AtgApiClient(
        cache=RawJsonCache(tmp_path / "raw"),
        http_client=http_client,
        min_request_interval_seconds=0.0,
    )
    store = RaceDataStore(tmp_path / "processed")

    summary = ingest_date_range(
        date(2025, 11, 15),
        date(2025, 11, 15),
        client=client,
        store=store,
    )

    assert summary.days_processed == 1
    assert summary.games_fetched == 1
    assert summary.races_ingested == 2
    assert summary.starts_ingested == 4
    assert summary.total_races_stored == 2
    assert summary.total_starts_stored == 4

    # Re-running ingestion must deduplicate cleanly without inflating row counts.
    rerun = ingest_date_range(
        date(2025, 11, 15),
        date(2025, 11, 15),
        client=client,
        store=store,
    )
    assert rerun.total_races_stored == 2
    assert rerun.total_starts_stored == 4

    # Verify V85 race retained pool metadata while non-pool race was also stored.
    result = store.query(
        """
        SELECT r.race_id, r.game_type, s.start_number, s.bet_distribution_pct, s.is_winner
        FROM races r
        JOIN starts s ON r.race_id = s.race_id
        WHERE s.is_winner = TRUE
        ORDER BY r.race_id
        """
    )
    assert result.height == 2
    rows = result.to_dicts()
    assert rows[0]["race_id"] == "2025-11-15_14_1"
    assert rows[0]["game_type"] is None
    assert rows[0]["bet_distribution_pct"] is None
    assert rows[1]["race_id"] == "2025-11-15_14_3"
    assert rows[1]["game_type"] == "V85"
    assert rows[1]["bet_distribution_pct"] == 42.0

    # Verify leg_number is persisted for pool games and null for non-pool races.
    stored_races = store.load_races().sort("race_id").to_dicts()
    assert stored_races[0]["leg_number"] is None
    assert stored_races[1]["leg_number"] == 1

    # Verify upcoming game listing and live snapshot persistence.
    upcoming = list_games_for_date(date(2025, 11, 15), client=client, use_cache=False)
    assert len(upcoming) == 1
    assert upcoming[0].game_id == "V85_2025-11-15_14_3"
    assert upcoming[0].track_names == ("Eskilstuna",)

    snap_races, snap_starts, snap_path = fetch_upcoming_game_snapshot(
        "V85_2025-11-15_14_3", client=client
    )
    assert Path(snap_path).exists()
    assert snap_races["leg_number"].to_list() == [1]
    assert snap_starts.height == 2


def test_store_load_aligns_legacy_parquet_without_leg_number(tmp_path: Path) -> None:
    import polars as pl

    store = RaceDataStore(tmp_path / "processed")
    store.processed_dir.mkdir(parents=True, exist_ok=True)
    # Write a legacy Parquet file missing leg_number.
    legacy = pl.DataFrame({"race_id": ["2025-11-15_14_5"], "race_date": ["2025-11-15"]})
    legacy.write_parquet(store.races_path)

    loaded = store.load_races()
    assert "leg_number" in loaded.columns
    assert loaded["leg_number"].to_list() == [None]


def test_ingest_date_range_supports_progress_and_stop(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/services/racinginfo/v1/api/calendar/day/"):
            return httpx.Response(
                200, json={"date": request.url.path.rsplit("/", 1)[-1], "tracks": [], "games": {}}
            )
        return httpx.Response(404, json={"error": "not found"})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = AtgApiClient(
        cache=RawJsonCache(tmp_path / "raw"),
        http_client=http_client,
        min_request_interval_seconds=0.0,
    )
    store = RaceDataStore(tmp_path / "processed")
    progress_calls: list[tuple[int, int, date]] = []

    def on_progress(day_idx: int, total_days: int, day: date, _r: int, _s: int) -> None:
        progress_calls.append((day_idx, total_days, day))

    summary = ingest_date_range(
        date(2025, 11, 15),
        date(2025, 11, 17),
        client=client,
        store=store,
        on_progress=on_progress,
        should_stop=lambda: len(progress_calls) >= 1,
    )

    assert summary.days_processed == 1
    assert progress_calls == [(1, 3, date(2025, 11, 15))]


def test_write_parquet_atomic_retries_transient_permission_error(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    import polars as pl

    from src.data.storage import _write_parquet_atomic

    target = tmp_path / "starts.parquet"
    frame = pl.DataFrame({"race_id": ["2025-11-15_14_1"], "start_number": [1]})

    original_replace = Path.replace
    attempts = {"count": 0}

    def flaky_replace(self: Path, dest: Path) -> Path:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise PermissionError("simulated WinError 5")
        return original_replace(self, dest)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    _write_parquet_atomic(frame, target, max_retries=5, retry_delay=0.0)

    assert attempts["count"] == 3
    assert target.exists()
    assert not target.with_suffix(".parquet.tmp").exists()
    assert pl.read_parquet(target).height == 1


def test_store_concurrent_reads_and_upserts(tmp_path: Path) -> None:
    import threading

    from src.data.schemas import RaceData
    from src.data.storage import flatten_race_to_frames

    processed_dir = tmp_path / "processed"
    writer_store = RaceDataStore(processed_dir)
    reader_store = RaceDataStore(processed_dir)
    errors: list[BaseException] = []
    done = threading.Event()

    def reader() -> None:
        try:
            while not done.is_set():
                reader_store.load_races()
                reader_store.load_starts()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        for num in range(1, 20):
            race = RaceData.model_validate(_sample_race(f"2025-11-15_14_{num}", num))
            r_df, s_df = flatten_race_to_frames(race)
            writer_store.upsert_frames(r_df, s_df)
    finally:
        done.set()
        thread.join(timeout=5.0)

    assert not errors
    assert reader_store.load_races().height == 19


def test_unplaced_starters_in_finished_race_are_labelled_as_losers() -> None:
    payload = _sample_race("2025-11-15_14_1", 1)
    # ATG lists no placing for a disqualified starter, only its closing odds.
    payload["starts"].append(
        {
            "number": 3,
            "distance": 2140,
            "horse": {"id": 103, "name": "Gamma", "age": 6},
            "result": {"disqualified": True, "finalOdds": 2.2},
        }
    )
    payload["starts"].append(
        {"number": 4, "distance": 2140, "scratched": True, "horse": {"id": 104, "name": "Delta"}}
    )
    _, starts = flatten_race_to_frames(RaceData.model_validate(payload))
    assert starts.sort("start_number")["is_winner"].to_list() == [True, False, False, None]

    upcoming = _sample_race("2025-11-16_14_1", 1)
    for start in upcoming["starts"]:
        start.pop("result")
    _, upcoming_starts = flatten_race_to_frames(RaceData.model_validate(upcoming))
    assert upcoming_starts["is_winner"].to_list() == [None, None]


def test_flatten_extracts_prerace_statistics_for_the_race_year() -> None:
    payload = _sample_race("2025-11-15_14_1", 1)
    payload["starts"][0]["horse"]["homeTrack"] = {"id": 14, "name": "Eskilstuna"}
    payload["starts"][0]["horse"]["statistics"] = {
        "years": {
            "2024": {"starts": 10, "earnings": 5_000_000, "placement": {"1": 2, "2": 1, "3": 0}},
            "2025": {"starts": 4, "earnings": 12_345_600, "placement": {"1": 3, "2": 0, "3": 1}},
        },
        "life": {
            "starts": 20,
            "earnings": 30_000_000,
            "placement": {"1": 6, "2": 2, "3": 2},
            "records": [
                {
                    "startMethod": "auto",
                    "distance": "medium",
                    "time": {"minutes": 1, "seconds": 13, "tenths": 0},
                },
                {
                    "startMethod": "auto",
                    "distance": "medium",
                    "time": {"minutes": 1, "seconds": 12, "tenths": 4},
                },
                {
                    "startMethod": "volte",
                    "distance": "long",
                    "time": {"minutes": 1, "seconds": 15, "tenths": 1},
                },
            ],
        },
        "lastFiveStarts": {"averageOdds": 1114},
    }
    payload["starts"][0]["driver"]["statistics"] = {
        "years": {"2025": {"starts": 900, "earnings": 100, "placement": {"1": 120}}}
    }

    _, starts = flatten_race_to_frames(RaceData.model_validate(payload))
    row = starts.filter(pl.col("start_number") == 1).to_dicts()[0]

    assert (row["horse_life_starts"], row["horse_life_wins"]) == (20, 6)
    assert row["horse_life_earnings_sek"] == 300_000  # ATG reports öre
    assert (row["horse_year_starts"], row["horse_year_wins"]) == (4, 3)
    assert (row["horse_prev_year_starts"], row["horse_prev_year_wins"]) == (10, 2)
    assert row["horse_last5_avg_odds"] == 11.14
    assert row["horse_record_auto_medium_seconds"] == 72.4
    assert row["horse_record_volte_long_seconds"] == 75.1
    assert row["horse_record_auto_short_seconds"] is None
    assert row["horse_home_track_id"] == 14
    assert (row["driver_year_starts"], row["driver_year_wins"]) == (900, 120)
    assert row["driver_prev_year_starts"] is None


def test_rebuild_from_cache_repopulates_store_without_api_calls(tmp_path: Path) -> None:
    cache = RawJsonCache(tmp_path / "raw")
    cache.save(
        cache.calendar_path(date(2025, 11, 15)),
        {
            "date": "2025-11-15",
            "tracks": [
                {
                    "id": 14,
                    "name": "Eskilstuna",
                    "sport": "trot",
                    "races": [
                        {"id": "2025-11-15_14_1", "number": 1},
                        {"id": "2025-11-15_14_2", "number": 2},
                        {"id": "2025-11-15_14_3", "number": 3},
                    ],
                }
            ],
            "games": {
                "V85": [{"id": "V85_2025-11-15_14_3", "tracks": [14], "races": ["2025-11-15_14_3"]}]
            },
        },
    )
    cache.save(
        cache.game_path("V85_2025-11-15_14_3"),
        {
            "id": "V85_2025-11-15_14_3",
            "type": "V85",
            "races": [_sample_race("2025-11-15_14_3", 3, with_v85=True)],
        },
    )
    cache.save(cache.race_path("2025-11-15_14_1"), _sample_race("2025-11-15_14_1", 1))
    # Race 2 is deliberately missing from the cache and must be skipped, not fetched.

    store = RaceDataStore(tmp_path / "processed")
    summary = rebuild_from_cache(cache=cache, store=store)

    assert (summary.races_ingested, summary.starts_ingested) == (2, 4)
    races = store.load_races().sort("race_id")
    assert races["race_id"].to_list() == ["2025-11-15_14_1", "2025-11-15_14_3"]
    assert races["game_type"].to_list() == [None, "V85"]
