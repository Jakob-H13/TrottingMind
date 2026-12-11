"""Historical race ingestion orchestration from ATG API to local storage."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from src.data.atg_client import AtgApiClient
from src.data.cache import RawJsonCache
from src.data.schemas import CalendarDayResponse, GameResponse, RaceData
from src.data.storage import (
    RaceDataStore,
    empty_starts_frame,
    flatten_game_to_frames,
    flatten_race_to_frames,
)

logger = logging.getLogger(__name__)

# Priority order for pool games so races appearing in multiple pools inherit
# the primary multi-race pool metadata and bet distribution.
DEFAULT_POOL_GAME_TYPES: tuple[str, ...] = ("V75", "V85", "V86", "V64", "V65", "GS75")


@dataclass(frozen=True)
class UpcomingGameInfo:
    """Summary metadata for a pool game available on a calendar date."""

    game_id: str
    game_type: str
    race_date: str
    scheduled_start_time: str | None
    track_names: tuple[str, ...]


def list_games_for_date(
    day: date,
    *,
    client: AtgApiClient,
    game_types: Sequence[str] | None = None,
    use_cache: bool = False,
) -> list[UpcomingGameInfo]:
    """List trotting pool games scheduled on ``day`` directly from the ATG calendar."""
    target_types = tuple(game_types) if game_types is not None else DEFAULT_POOL_GAME_TYPES
    calendar = client.get_calendar_day(day, use_cache=use_cache)
    trot_tracks = {track.id: track.name for track in calendar.tracks if track.sport == "trot"}

    games: list[UpcomingGameInfo] = []
    for game_type in target_types:
        for entry in calendar.games.get(game_type, []):
            if entry.tracks and not any(tid in trot_tracks for tid in entry.tracks):
                continue
            names = tuple(trot_tracks[tid] for tid in entry.tracks if trot_tracks.get(tid))
            games.append(
                UpcomingGameInfo(
                    game_id=entry.id,
                    game_type=game_type,
                    race_date=day.isoformat(),
                    scheduled_start_time=entry.scheduled_start_time or entry.start_time,
                    track_names=names,
                )
            )
    return games


def fetch_upcoming_game_snapshot(
    game_id: str,
    *,
    client: AtgApiClient,
) -> tuple[pl.DataFrame, pl.DataFrame, str]:
    """Fetch live upcoming game data from ATG and save a timestamped pre-race snapshot."""
    game, snapshot_path = client.snapshot_game(game_id)
    races_df, starts_df = flatten_game_to_frames(game)
    return races_df, starts_df, snapshot_path


@dataclass(frozen=True)
class IngestionSummary:
    """Counts produced by a historical ingestion run."""

    days_processed: int
    games_fetched: int
    races_ingested: int
    starts_ingested: int
    total_races_stored: int
    total_starts_stored: int


def _flatten_calendar_day(
    calendar: CalendarDayResponse,
    *,
    get_game: Callable[[str], GameResponse | None],
    get_race: Callable[[str], RaceData | None],
    game_types: Sequence[str],
    include_all_trot_races: bool,
) -> tuple[int, list[pl.DataFrame], list[pl.DataFrame]]:
    """Flatten one calendar day into ``(num_games, race_frames, start_frames)``.

    Pool games are processed first, in ``game_types`` priority order, so races appearing
    in several pools inherit the primary pool's metadata and bet distribution. Loaders
    returning ``None`` (payload unavailable) are skipped.
    """
    trot_tracks = [track for track in calendar.tracks if track.sport == "trot"]
    trot_track_ids = {track.id for track in trot_tracks}

    race_frames: list[pl.DataFrame] = []
    start_frames: list[pl.DataFrame] = []
    seen_race_ids: set[str] = set()
    num_games = 0

    for game_type in game_types:
        for game_entry in calendar.games.get(game_type, []):
            if game_entry.tracks and not any(tid in trot_track_ids for tid in game_entry.tracks):
                continue
            game = get_game(game_entry.id)
            if game is None:
                continue
            num_games += 1
            resolved_type = game.resolved_game_type()
            for leg_number, race in enumerate(game.races, start=1):
                if race.id in seen_race_ids:
                    continue
                if race.sport and race.sport != "trot":
                    continue
                r_df, s_df = flatten_race_to_frames(
                    race,
                    game_id=game.id,
                    game_type=resolved_type,
                    leg_number=leg_number,
                )
                race_frames.append(r_df)
                start_frames.append(s_df)
                seen_race_ids.add(race.id)

    if include_all_trot_races:
        for track in trot_tracks:
            for race_entry in track.races:
                if race_entry.id in seen_race_ids:
                    continue
                race = get_race(race_entry.id)
                if race is None:
                    continue
                if race.sport and race.sport != "trot":
                    continue
                r_df, s_df = flatten_race_to_frames(race)
                race_frames.append(r_df)
                start_frames.append(s_df)
                seen_race_ids.add(race.id)

    return num_games, race_frames, start_frames


def rebuild_from_cache(
    *,
    cache: RawJsonCache,
    store: RaceDataStore,
    game_types: Sequence[str] | None = None,
    include_all_trot_races: bool = True,
) -> IngestionSummary:
    """Re-flatten every cached calendar day into ``store`` without any API calls.

    Use after the structured schema changes so existing raw payloads populate the new
    columns. Days, games, or races missing from the raw cache are skipped.
    """
    target_game_types = tuple(game_types) if game_types is not None else DEFAULT_POOL_GAME_TYPES

    def load_game(game_id: str) -> GameResponse | None:
        payload = cache.load(cache.game_path(game_id))
        return GameResponse.model_validate(payload) if payload is not None else None

    def load_race(race_id: str) -> RaceData | None:
        payload = cache.load(cache.race_path(race_id))
        return RaceData.model_validate(payload) if payload is not None else None

    calendar_dir = cache.root_dir / "calendar"
    calendar_paths = sorted(calendar_dir.glob("*.json")) if calendar_dir.exists() else []

    games_fetched = 0
    race_frames: list[pl.DataFrame] = []
    start_frames: list[pl.DataFrame] = []
    for path in calendar_paths:
        payload = cache.load(path)
        if payload is None:
            continue
        day_games, day_races, day_starts = _flatten_calendar_day(
            CalendarDayResponse.model_validate(payload),
            get_game=load_game,
            get_race=load_race,
            game_types=target_game_types,
            include_all_trot_races=include_all_trot_races,
        )
        games_fetched += day_games
        race_frames.extend(day_races)
        start_frames.extend(day_starts)

    if not race_frames:
        return IngestionSummary(
            days_processed=len(calendar_paths),
            games_fetched=games_fetched,
            races_ingested=0,
            starts_ingested=0,
            total_races_stored=store.load_races().height,
            total_starts_stored=store.load_starts().height,
        )

    races_batch = pl.concat(race_frames, how="vertical")
    starts_batch = pl.concat(start_frames, how="vertical") if start_frames else empty_starts_frame()
    total_races, total_starts = store.upsert_frames(races_batch, starts_batch)
    logger.info(
        "Rebuilt %d races and %d starts from %d cached days",
        races_batch.height,
        starts_batch.height,
        len(calendar_paths),
    )
    return IngestionSummary(
        days_processed=len(calendar_paths),
        games_fetched=games_fetched,
        races_ingested=races_batch.height,
        starts_ingested=starts_batch.height,
        total_races_stored=total_races,
        total_starts_stored=total_starts,
    )


def iter_dates(start_date: date, end_date: date) -> list[date]:
    """Return inclusive chronological list of dates from ``start_date`` to ``end_date``."""
    if end_date < start_date:
        raise ValueError("end_date must be on or after start_date")
    span = (end_date - start_date).days + 1
    return [start_date + timedelta(days=offset) for offset in range(span)]


def ingest_date_range(
    start_date: date,
    end_date: date,
    *,
    client: AtgApiClient,
    store: RaceDataStore,
    game_types: Sequence[str] | None = None,
    include_all_trot_races: bool = True,
    use_cache: bool = True,
    on_progress: Callable[[int, int, date, int, int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> IngestionSummary:
    """Ingest historical trotting races for ``[start_date, end_date]`` into ``store``.

    Pool games (e.g. V75, V85, V86, V64, GS75) are fetched first so races retain
    their ``game_type`` and ``bet_distribution_pct``. When ``include_all_trot_races``
    is ``True``, remaining trotting races on the day's tracks are also fetched via
    ``/races/{race_id}`` so training data stays game-type agnostic.
    """
    target_game_types = tuple(game_types) if game_types is not None else DEFAULT_POOL_GAME_TYPES
    days = iter_dates(start_date, end_date)
    total_days = len(days)

    days_processed = 0
    games_fetched = 0
    races_ingested = 0
    starts_ingested = 0
    total_races_stored = store.load_races().height
    total_starts_stored = store.load_starts().height

    for day_idx, day in enumerate(days, start=1):
        if should_stop is not None and should_stop():
            break
        calendar = client.get_calendar_day(day, use_cache=use_cache)
        day_games, day_race_frames, day_start_frames = _flatten_calendar_day(
            calendar,
            get_game=lambda game_id: client.get_game(game_id, use_cache=use_cache),
            get_race=lambda race_id: client.get_race(race_id, use_cache=use_cache),
            game_types=target_game_types,
            include_all_trot_races=include_all_trot_races,
        )
        games_fetched += day_games

        if day_race_frames:
            races_batch = pl.concat(day_race_frames, how="vertical")
            starts_batch = (
                pl.concat(day_start_frames, how="vertical")
                if day_start_frames
                else empty_starts_frame()
            )
            races_ingested += races_batch.height
            starts_ingested += starts_batch.height
            total_races_stored, total_starts_stored = store.upsert_frames(
                races_batch,
                starts_batch,
            )
            logger.info(
                "Ingested %s: %d races, %d starts",
                day.isoformat(),
                races_batch.height,
                starts_batch.height,
            )
        else:
            logger.info("No trotting races found for %s", day.isoformat())

        days_processed = day_idx
        if on_progress is not None:
            on_progress(day_idx, total_days, day, total_races_stored, total_starts_stored)

    return IngestionSummary(
        days_processed=days_processed,
        games_fetched=games_fetched,
        races_ingested=races_ingested,
        starts_ingested=starts_ingested,
        total_races_stored=total_races_stored,
        total_starts_stored=total_starts_stored,
    )
