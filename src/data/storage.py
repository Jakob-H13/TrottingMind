"""Structured Parquet and DuckDB storage for trotting races and starts."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from src.data.schemas import GameResponse, PeriodStatistics, RaceData

logger = logging.getLogger(__name__)

_STORE_LOCKS_GUARD = threading.Lock()
_STORE_LOCKS: dict[Path, threading.RLock] = {}


def _get_store_lock(processed_dir: Path) -> threading.RLock:
    """Return a process-wide reentrant lock for ``processed_dir``."""
    key = processed_dir.resolve()
    with _STORE_LOCKS_GUARD:
        lock = _STORE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _STORE_LOCKS[key] = lock
        return lock


RACES_SCHEMA: dict[str, pl.DataType] = {
    "race_id": pl.String(),
    "game_id": pl.String(),
    "game_type": pl.String(),
    "leg_number": pl.Int64(),
    "race_date": pl.String(),
    "race_number": pl.Int64(),
    "race_name": pl.String(),
    "sport": pl.String(),
    "status": pl.String(),
    "distance": pl.Int64(),
    "start_method": pl.String(),
    "scheduled_start_time": pl.String(),
    "start_time": pl.String(),
    "track_id": pl.Int64(),
    "track_name": pl.String(),
    "track_country": pl.String(),
    "track_condition": pl.String(),
    "prize_text": pl.String(),
    "first_prize_sek": pl.Int64(),
    "race_terms": pl.String(),
    "max_money_sek": pl.Int64(),
    "is_spartrappa": pl.Boolean(),
    "num_starts": pl.Int64(),
}

# Pre-race statistics snapshots reported by ATG (verified to exclude the race itself).
_PERIOD_STATS: tuple[str, ...] = ("starts", "wins", "seconds", "thirds", "earnings_sek")
_HORSE_PERIODS: tuple[str, ...] = ("life", "year", "prev_year")
_PERSON_PERIODS: tuple[str, ...] = ("year", "prev_year")
RECORD_START_METHODS: tuple[str, ...] = ("auto", "volte")
RECORD_DISTANCE_CLASSES: tuple[str, ...] = ("short", "medium", "long")

STARTS_SCHEMA: dict[str, pl.DataType] = {
    "race_id": pl.String(),
    "game_id": pl.String(),
    "game_type": pl.String(),
    "leg_number": pl.Int64(),
    "race_date": pl.String(),
    "start_number": pl.Int64(),
    "post_position": pl.Int64(),
    "distance": pl.Int64(),
    "scratched": pl.Boolean(),
    "horse_id": pl.Int64(),
    "horse_name": pl.String(),
    "horse_age": pl.Int64(),
    "horse_sex": pl.String(),
    "horse_money_sek": pl.Int64(),
    "horse_record_seconds": pl.Float64(),
    "horse_record_code": pl.String(),
    "shoes_reported": pl.Boolean(),
    "front_shoe": pl.Boolean(),
    "front_shoe_changed": pl.Boolean(),
    "back_shoe": pl.Boolean(),
    "back_shoe_changed": pl.Boolean(),
    "sulky_reported": pl.Boolean(),
    "sulky_type_code": pl.String(),
    "sulky_type_changed": pl.Boolean(),
    "driver_id": pl.Int64(),
    "driver_name": pl.String(),
    "driver_license": pl.String(),
    "trainer_id": pl.Int64(),
    "trainer_name": pl.String(),
    "trainer_license": pl.String(),
    "win_odds": pl.Float64(),
    "place_min_odds": pl.Float64(),
    "place_max_odds": pl.Float64(),
    "bet_distribution_pct": pl.Float64(),
    "place": pl.Int64(),
    "finish_order": pl.Int64(),
    "km_time_seconds": pl.Float64(),
    "km_time_code": pl.String(),
    "galloped": pl.Boolean(),
    "disqualified": pl.Boolean(),
    "prize_money_sek": pl.Int64(),
    "final_odds": pl.Float64(),
    "is_winner": pl.Boolean(),
    **{f"horse_{period}_{stat}": pl.Int64() for period in _HORSE_PERIODS for stat in _PERIOD_STATS},
    "horse_start_points": pl.Int64(),
    "horse_last5_avg_odds": pl.Float64(),
    **{
        f"horse_record_{method}_{dist}_seconds": pl.Float64()
        for method in RECORD_START_METHODS
        for dist in RECORD_DISTANCE_CLASSES
    },
    "horse_home_track_id": pl.Int64(),
    **{
        f"{person}_{period}_{stat}": pl.Int64()
        for person in ("driver", "trainer")
        for period in _PERSON_PERIODS
        for stat in _PERIOD_STATS
    },
    "driver_home_track_id": pl.Int64(),
    "trainer_home_track_id": pl.Int64(),
}


def empty_races_frame() -> pl.DataFrame:
    """Return an empty races DataFrame with the canonical schema."""
    return pl.DataFrame(schema=RACES_SCHEMA)


def empty_starts_frame() -> pl.DataFrame:
    """Return an empty starts DataFrame with the canonical schema."""
    return pl.DataFrame(schema=STARTS_SCHEMA)


def flatten_race_to_frames(
    race: RaceData,
    *,
    game_id: str | None = None,
    game_type: str | None = None,
    leg_number: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Convert a validated ``RaceData`` into ``(races_df, starts_df)``."""
    race_row = _race_to_row(race, game_id=game_id, game_type=game_type, leg_number=leg_number)
    start_rows = _starts_to_rows(race, game_id=game_id, game_type=game_type, leg_number=leg_number)
    races_df = pl.DataFrame([race_row], schema=RACES_SCHEMA)
    starts_df = (
        pl.DataFrame(start_rows, schema=STARTS_SCHEMA) if start_rows else empty_starts_frame()
    )
    return races_df, starts_df


def flatten_game_to_frames(game: GameResponse) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Convert a validated ``GameResponse`` into ``(races_df, starts_df)``."""
    game_type = game.resolved_game_type()
    race_rows: list[dict[str, Any]] = []
    start_rows: list[dict[str, Any]] = []
    for leg_number, race in enumerate(game.races, start=1):
        race_rows.append(
            _race_to_row(race, game_id=game.id, game_type=game_type, leg_number=leg_number)
        )
        start_rows.extend(
            _starts_to_rows(race, game_id=game.id, game_type=game_type, leg_number=leg_number)
        )

    races_df = pl.DataFrame(race_rows, schema=RACES_SCHEMA) if race_rows else empty_races_frame()
    starts_df = (
        pl.DataFrame(start_rows, schema=STARTS_SCHEMA) if start_rows else empty_starts_frame()
    )
    return races_df, starts_df


class RaceDataStore:
    """Parquet-backed dataset store with deduplicated upserts and DuckDB querying."""

    def __init__(self, processed_dir: Path = Path("data/processed")) -> None:
        self.processed_dir = processed_dir
        self._lock = _get_store_lock(processed_dir)

    @property
    def races_path(self) -> Path:
        return self.processed_dir / "races.parquet"

    @property
    def starts_path(self) -> Path:
        return self.processed_dir / "starts.parquet"

    def load_races(self) -> pl.DataFrame:
        with self._lock:
            if not self.races_path.exists():
                return empty_races_frame()
            return _align_to_schema(pl.read_parquet(self.races_path), RACES_SCHEMA)

    def load_starts(self) -> pl.DataFrame:
        with self._lock:
            if not self.starts_path.exists():
                return empty_starts_frame()
            return _align_to_schema(pl.read_parquet(self.starts_path), STARTS_SCHEMA)

    def upsert_frames(self, races_df: pl.DataFrame, starts_df: pl.DataFrame) -> tuple[int, int]:
        """Merge new race and start rows into Parquet datasets, deduplicating by primary key.

        Returns the total ``(num_races, num_starts)`` stored after the upsert.
        """
        with self._lock:
            self.processed_dir.mkdir(parents=True, exist_ok=True)

            merged_races = _merge_dedup(
                existing=self.load_races(),
                incoming=races_df,
                key_cols=["race_id"],
                sort_cols=["race_date", "race_id"],
            )
            merged_starts = _merge_dedup(
                existing=self.load_starts(),
                incoming=starts_df,
                key_cols=["race_id", "start_number"],
                sort_cols=["race_date", "race_id", "start_number"],
            )

            _write_parquet_atomic(merged_races, self.races_path)
            _write_parquet_atomic(merged_starts, self.starts_path)
            logger.debug(
                "Upserted Parquet store: %d races, %d starts",
                merged_races.height,
                merged_starts.height,
            )
            return merged_races.height, merged_starts.height

    def query(self, sql: str) -> pl.DataFrame:
        """Run a read-only DuckDB SQL query against ``races`` and ``starts`` views."""
        with self._lock, duckdb.connect(database=":memory:") as conn:
            self._register_parquet_view(conn, "races", self.races_path, RACES_SCHEMA)
            self._register_parquet_view(conn, "starts", self.starts_path, STARTS_SCHEMA)
            cursor = conn.execute(sql)
            description = cursor.description or []
            columns = [col[0] for col in description]
            rows = cursor.fetchall()
            if not rows:
                return pl.DataFrame(schema={col: pl.Null() for col in columns})
            return pl.DataFrame(rows, schema=columns, orient="row")

    @staticmethod
    def _register_parquet_view(
        conn: duckdb.DuckDBPyConnection,
        view_name: str,
        parquet_path: Path,
        schema: dict[str, pl.DataType],
    ) -> None:
        if parquet_path.exists():
            escaped = parquet_path.as_posix().replace("'", "''")
            conn.execute(f"CREATE VIEW {view_name} AS SELECT * FROM read_parquet('{escaped}')")
        else:
            cols = ", ".join(
                f"NULL::{_polars_to_duckdb_type(dtype)} AS {name}" for name, dtype in schema.items()
            )
            conn.execute(f"CREATE VIEW {view_name} AS SELECT {cols} WHERE FALSE")


def _polars_to_duckdb_type(dtype: pl.DataType) -> str:
    if dtype == pl.Int64():
        return "BIGINT"
    if dtype == pl.Float64():
        return "DOUBLE"
    if dtype == pl.Boolean():
        return "BOOLEAN"
    return "VARCHAR"


def _merge_dedup(
    *,
    existing: pl.DataFrame,
    incoming: pl.DataFrame,
    key_cols: list[str],
    sort_cols: list[str],
) -> pl.DataFrame:
    if incoming.height == 0:
        return existing
    combined = incoming if existing.height == 0 else pl.concat([existing, incoming], how="vertical")
    return combined.unique(subset=key_cols, keep="last", maintain_order=True).sort(sort_cols)


def _write_parquet_atomic(
    frame: pl.DataFrame,
    path: Path,
    *,
    max_retries: int = 10,
    retry_delay: float = 0.05,
) -> None:
    """Write ``frame`` atomically, retrying transient Windows ``PermissionError`` locks."""
    tmp_path = path.with_suffix(".parquet.tmp")
    frame.write_parquet(tmp_path)
    for attempt in range(max_retries):
        try:
            tmp_path.replace(path)
            return
        except PermissionError:
            if attempt == max_retries - 1:
                tmp_path.unlink(missing_ok=True)
                raise
            time.sleep(retry_delay * (attempt + 1))


def _align_to_schema(frame: pl.DataFrame, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """Ensure loaded Parquet frames contain all canonical columns in order."""
    missing = [
        pl.lit(None, dtype=dtype).alias(col)
        for col, dtype in schema.items()
        if col not in frame.columns
    ]
    if missing:
        frame = frame.with_columns(missing)
    return frame.select(list(schema.keys()))


def _race_to_row(
    race: RaceData,
    *,
    game_id: str | None,
    game_type: str | None,
    leg_number: int | None = None,
) -> dict[str, Any]:
    track = race.track
    return {
        "race_id": race.id,
        "game_id": game_id,
        "game_type": game_type,
        "leg_number": leg_number,
        "race_date": race.date,
        "race_number": race.number,
        "race_name": race.name,
        "sport": race.sport,
        "status": race.status,
        "distance": race.distance,
        "start_method": race.start_method,
        "scheduled_start_time": race.scheduled_start_time,
        "start_time": race.start_time,
        "track_id": track.id if track else None,
        "track_name": track.name if track else None,
        "track_country": track.country_code if track else None,
        "track_condition": track.condition if track else None,
        "prize_text": race.prize,
        "first_prize_sek": race.first_prize_sek(),
        "race_terms": " | ".join(race.terms) if race.terms else None,
        "max_money_sek": race.max_money_sek(),
        "is_spartrappa": race.is_spartrappa(),
        "num_starts": len(race.starts),
    }


def _starts_to_rows(
    race: RaceData,
    *,
    game_id: str | None,
    game_type: str | None,
    leg_number: int | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    race_year = _race_year(race.date)
    # A finished race lists no placing for disqualified or unplaced starters; they still
    # ran and lost, so they must be labelled as non-winners rather than dropped.
    race_has_winner = any(s.result is not None and s.result.place == 1 for s in race.starts)
    for start in race.starts:
        horse = start.horse
        shoes = horse.shoes if horse else None
        sulky = horse.sulky if horse else None
        record = horse.record if horse else None
        trainer = horse.trainer if horse else None
        driver = start.driver
        result = start.result
        place_min, place_max = start.place_odds()
        scratched = bool(start.scratched or start.out)
        is_winner: bool | None = None
        if result is not None and (result.place is not None or result.finish_order is not None):
            is_winner = result.place == 1
        elif race_has_winner and not scratched:
            is_winner = False

        horse_stats = horse.statistics if horse else None
        horse_years = horse_stats.years if horse_stats else {}
        life = horse_stats.life if horse_stats else None
        last_five = horse_stats.last_five_starts if horse_stats else None
        driver_years = driver.statistics.years if driver and driver.statistics else {}
        trainer_years = trainer.statistics.years if trainer and trainer.statistics else {}

        rows.append(
            {
                "race_id": race.id,
                "game_id": game_id,
                "game_type": game_type,
                "leg_number": leg_number,
                "race_date": race.date,
                "start_number": start.number,
                "post_position": start.post_position,
                "distance": start.distance,
                "scratched": scratched,
                "horse_id": horse.id if horse else None,
                "horse_name": horse.name if horse else None,
                "horse_age": horse.age if horse else None,
                "horse_sex": horse.sex if horse else None,
                "horse_money_sek": horse.money if horse else None,
                "horse_record_seconds": (
                    record.time.to_seconds() if record and record.time else None
                ),
                "horse_record_code": record.code if record else None,
                "shoes_reported": shoes.reported if shoes else None,
                "front_shoe": shoes.front.has_shoe if shoes and shoes.front else None,
                "front_shoe_changed": shoes.front.changed if shoes and shoes.front else None,
                "back_shoe": shoes.back.has_shoe if shoes and shoes.back else None,
                "back_shoe_changed": shoes.back.changed if shoes and shoes.back else None,
                "sulky_reported": sulky.reported if sulky else None,
                "sulky_type_code": sulky.type.code if sulky and sulky.type else None,
                "sulky_type_changed": sulky.type.changed if sulky and sulky.type else None,
                "driver_id": driver.id if driver else None,
                "driver_name": driver.full_name if driver else None,
                "driver_license": driver.license if driver else None,
                "trainer_id": trainer.id if trainer else None,
                "trainer_name": trainer.full_name if trainer else None,
                "trainer_license": trainer.license if trainer else None,
                "win_odds": start.win_odds(),
                "place_min_odds": place_min,
                "place_max_odds": place_max,
                "bet_distribution_pct": start.bet_distribution_pct(game_type=game_type),
                "place": result.place if result else None,
                "finish_order": result.finish_order if result else None,
                "km_time_seconds": (
                    result.km_time.to_seconds() if result and result.km_time else None
                ),
                "km_time_code": result.km_time.code if result and result.km_time else None,
                "galloped": result.galloped if result else None,
                "disqualified": result.disqualified if result else None,
                "prize_money_sek": result.prize_money if result else None,
                "final_odds": result.final_odds if result else None,
                "is_winner": is_winner,
                **_period_columns("horse_life", life),
                **_period_columns("horse_year", _year_stats(horse_years, race_year)),
                **_period_columns("horse_prev_year", _year_stats(horse_years, race_year, -1)),
                "horse_start_points": life.start_points if life else None,
                "horse_last5_avg_odds": (
                    round(last_five.average_odds / 100.0, 2)
                    if last_five and last_five.average_odds
                    else None
                ),
                **{
                    f"horse_record_{method}_{dist}_seconds": (
                        life.best_record_seconds(start_method=method, distance=dist)
                        if life
                        else None
                    )
                    for method in RECORD_START_METHODS
                    for dist in RECORD_DISTANCE_CLASSES
                },
                "horse_home_track_id": (
                    horse.home_track.id if horse and horse.home_track else None
                ),
                **_period_columns("driver_year", _year_stats(driver_years, race_year)),
                **_period_columns("driver_prev_year", _year_stats(driver_years, race_year, -1)),
                **_period_columns("trainer_year", _year_stats(trainer_years, race_year)),
                **_period_columns("trainer_prev_year", _year_stats(trainer_years, race_year, -1)),
                "driver_home_track_id": (
                    driver.home_track.id if driver and driver.home_track else None
                ),
                "trainer_home_track_id": (
                    trainer.home_track.id if trainer and trainer.home_track else None
                ),
            }
        )
    return rows


def _race_year(race_date: str) -> int | None:
    head = race_date[:4]
    return int(head) if head.isdigit() else None


def _year_stats(
    years: dict[str, PeriodStatistics],
    race_year: int | None,
    offset: int = 0,
) -> PeriodStatistics | None:
    """Return statistics for the race's calendar year shifted by ``offset`` years."""
    if race_year is None:
        return None
    return years.get(str(race_year + offset))


def _period_columns(prefix: str, stats: PeriodStatistics | None) -> dict[str, int | None]:
    if stats is None:
        return {f"{prefix}_{stat}": None for stat in _PERIOD_STATS}
    return {
        f"{prefix}_starts": stats.starts,
        f"{prefix}_wins": stats.placed(1),
        f"{prefix}_seconds": stats.placed(2),
        f"{prefix}_thirds": stats.placed(3),
        f"{prefix}_earnings_sek": stats.earnings_sek(),
    }
