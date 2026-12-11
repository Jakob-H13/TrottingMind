"""Leakage-free feature engineering pipeline for trotting races."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

FEATURE_COLUMNS: tuple[str, ...] = (
    "feat_log_implied_prob",
    "feat_bet_dist_prob",
    "feat_post_position",
    "feat_distance_handicap",
    "feat_field_size",
    "feat_log_first_prize",
    "feat_is_auto_start",
    "feat_horse_age",
    "feat_log_horse_money",
    "feat_horse_money_zscore",
    "feat_horse_record_diff",
    "feat_barefoot_front",
    "feat_barefoot_back",
    "feat_shoe_changed",
    "feat_american_sulky",
    "feat_sulky_changed",
    "feat_horse_prior_starts",
    "feat_horse_win_rate",
    "feat_horse_top3_rate",
    "feat_horse_gallop_rate",
    "feat_horse_avg_km_time",
    "feat_days_since_last_race",
    "feat_driver_win_rate",
    "feat_driver_top3_rate",
    "feat_trainer_win_rate",
    "feat_trainer_top3_rate",
)


@dataclass(frozen=True)
class FeatureConfig:
    """Configurable lookback windows and smoothing parameters for feature engineering."""

    horse_recent_races: int = 5
    horse_lookback_days: int | None = 365
    driver_lookback_days: int = 365
    trainer_lookback_days: int = 365
    prior_strength: float = 5.0
    default_win_prior: float = 0.08
    default_top3_prior: float = 0.25
    default_gallop_prior: float = 0.15


@dataclass(frozen=True)
class _HistoryEntry:
    race_date: date
    is_winner: int
    is_top3: int
    galloped: int
    km_time_seconds: float | None


def build_features(
    starts: pl.DataFrame,
    races: pl.DataFrame | None = None,
    *,
    config: FeatureConfig | None = None,
) -> pl.DataFrame:
    """Compute strictly leakage-free pre-race and historical features for ``starts``.

    All historical horse, driver, and trainer statistics for a race on ``race_date``
    are computed exclusively from completed non-scratched starts with
    ``prior_race_date < race_date`` within the configured lookback windows.
    """
    cfg = config or FeatureConfig()
    if starts.height == 0:
        return starts.with_columns(
            [pl.lit(None, dtype=pl.Float64()).alias(c) for c in FEATURE_COLUMNS]
        )

    df = starts
    if races is not None and races.height > 0:
        race_cols = [
            col
            for col in (
                "race_id",
                "first_prize_sek",
                "start_method",
                "scheduled_start_time",
                "race_number",
                "leg_number",
            )
            if col in races.columns and (col == "race_id" or col not in df.columns)
        ]
        if len(race_cols) > 1:
            df = df.join(
                races.select(race_cols).unique(subset=["race_id"]), on="race_id", how="left"
            )

    df = _add_prerace_features(df)
    df = _add_historical_features(df, cfg)
    return df


def _add_prerace_features(starts: pl.DataFrame) -> pl.DataFrame:
    """Add market, draw, race-context, and equipment features known before post time."""
    is_active = ~pl.col("scratched").fill_null(False)

    # Normalized implied win probability from win_odds (falling back to final_odds for
    # non-pool /races/{id} rows stored before schema fallback, then uniform over active starters).
    effective_odds = (
        pl.when(pl.col("win_odds").is_finite() & (pl.col("win_odds") > 0.0))
        .then(pl.col("win_odds").cast(pl.Float64))
        .when(pl.col("final_odds").is_finite() & (pl.col("final_odds") > 0.0))
        .then(pl.col("final_odds").cast(pl.Float64))
        .otherwise(None)
        if "final_odds" in starts.columns
        else pl.col("win_odds").cast(pl.Float64)
    )
    raw_implied = (
        pl.when(is_active & effective_odds.is_finite() & (effective_odds > 0.0))
        .then(1.0 / effective_odds)
        .otherwise(0.0)
    )
    raw_bet_dist = (
        pl.when(
            is_active
            & pl.col("bet_distribution_pct").is_finite()
            & (pl.col("bet_distribution_pct") > 0.0)
        )
        .then(pl.col("bet_distribution_pct").cast(pl.Float64))
        .otherwise(0.0)
    )

    first_prize_expr = (
        pl.col("first_prize_sek").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p()
        if "first_prize_sek" in starts.columns
        else pl.lit(0.0, dtype=pl.Float64())
    )
    auto_start_expr = (
        (pl.col("start_method") == "auto").fill_null(False).cast(pl.Float64)
        if "start_method" in starts.columns
        else pl.lit(0.0, dtype=pl.Float64())
    )

    def _opt_col(name: str, default: float = 0.0) -> pl.Expr:
        if name in starts.columns:
            return pl.col(name).cast(pl.Float64).fill_null(default)
        return pl.lit(default, dtype=pl.Float64())

    def _opt_bool_eq(name: str, expected: bool) -> pl.Expr:
        if name in starts.columns:
            return (pl.col(name) == expected).fill_null(False).cast(pl.Float64)
        return pl.lit(0.0, dtype=pl.Float64())

    shoe_changed_expr = (
        (
            pl.col("front_shoe_changed").fill_null(False)
            if "front_shoe_changed" in starts.columns
            else pl.lit(False)
        )
        | (
            pl.col("back_shoe_changed").fill_null(False)
            if "back_shoe_changed" in starts.columns
            else pl.lit(False)
        )
    ).cast(pl.Float64)
    american_sulky_expr = (
        (pl.col("sulky_type_code") == "AM").fill_null(False).cast(pl.Float64)
        if "sulky_type_code" in starts.columns
        else pl.lit(0.0, dtype=pl.Float64())
    )

    horse_money_log = (
        pl.col("horse_money_sek").cast(pl.Float64).fill_null(0.0).clip(lower_bound=0.0).log1p()
        if "horse_money_sek" in starts.columns
        else pl.lit(0.0, dtype=pl.Float64())
    )
    horse_record_expr = (
        pl.col("horse_record_seconds").cast(pl.Float64)
        if "horse_record_seconds" in starts.columns
        else pl.lit(None, dtype=pl.Float64())
    )
    distance_expr = (
        pl.col("distance").cast(pl.Float64)
        if "distance" in starts.columns
        else pl.lit(2140.0, dtype=pl.Float64())
    )

    enriched = (
        starts.with_columns(
            is_active.alias("_active"),
            raw_implied.alias("_raw_imp"),
            raw_bet_dist.alias("_raw_dist"),
            horse_money_log.alias("feat_log_horse_money"),
            horse_record_expr.alias("_rec_sec"),
            distance_expr.alias("_dist_m"),
        )
        .with_columns(
            pl.col("_active").cast(pl.Float64).sum().over("race_id").alias("feat_field_size"),
            pl.col("_raw_imp").sum().over("race_id").alias("_imp_sum"),
            pl.col("_raw_dist").sum().over("race_id").alias("_dist_sum"),
            pl.col("_dist_m").min().over("race_id").alias("_min_dist"),
            pl.col("feat_log_horse_money").mean().over("race_id").alias("_money_mean"),
            pl.col("feat_log_horse_money").std().over("race_id").alias("_money_std"),
            pl.col("_rec_sec").median().over("race_id").alias("_rec_median"),
        )
        .with_columns(
            pl.when(pl.col("_imp_sum") > 0.0)
            .then(pl.col("_raw_imp") / pl.col("_imp_sum"))
            .when(pl.col("feat_field_size") > 0.0)
            .then(1.0 / pl.col("feat_field_size"))
            .otherwise(0.0)
            .alias("_implied_prob")
        )
        .with_columns(
            pl.col("_implied_prob").clip(lower_bound=1e-6).log().alias("feat_log_implied_prob"),
            pl.when(pl.col("_dist_sum") > 0.0)
            .then(pl.col("_raw_dist") / pl.col("_dist_sum"))
            .otherwise(pl.col("_implied_prob"))
            .alias("feat_bet_dist_prob"),
            _opt_col("post_position", default=0.0).alias("feat_post_position"),
            (pl.col("_dist_m") - pl.col("_min_dist"))
            .fill_null(0.0)
            .alias("feat_distance_handicap"),
            first_prize_expr.alias("feat_log_first_prize"),
            auto_start_expr.alias("feat_is_auto_start"),
            _opt_col("horse_age", default=5.0).alias("feat_horse_age"),
            pl.when(pl.col("_money_std").is_finite() & (pl.col("_money_std") > 1e-9))
            .then((pl.col("feat_log_horse_money") - pl.col("_money_mean")) / pl.col("_money_std"))
            .otherwise(0.0)
            .alias("feat_horse_money_zscore"),
            (pl.col("_rec_sec") - pl.col("_rec_median"))
            .fill_null(0.0)
            .alias("feat_horse_record_diff"),
            _opt_bool_eq("front_shoe", False).alias("feat_barefoot_front"),
            _opt_bool_eq("back_shoe", False).alias("feat_barefoot_back"),
            shoe_changed_expr.alias("feat_shoe_changed"),
            american_sulky_expr.alias("feat_american_sulky"),
            _opt_bool_eq("sulky_type_changed", True).alias("feat_sulky_changed"),
        )
        .drop(
            [
                "_active",
                "_raw_imp",
                "_raw_dist",
                "_rec_sec",
                "_dist_m",
                "_imp_sum",
                "_dist_sum",
                "_min_dist",
                "_money_mean",
                "_money_std",
                "_rec_median",
                "_implied_prob",
            ]
        )
    )
    return enriched


def _add_historical_features(starts: pl.DataFrame, cfg: FeatureConfig) -> pl.DataFrame:
    """Compute strictly past horse/driver/trainer form features day by day."""
    indexed = starts.with_row_index("_orig_idx").sort(["race_date", "race_id", "start_number"])
    n = indexed.height

    race_dates = [date.fromisoformat(d) for d in indexed["race_date"].to_list()]
    scratched_list = (
        indexed["scratched"].fill_null(False).to_list()
        if "scratched" in indexed.columns
        else [False] * n
    )
    horse_ids = indexed["horse_id"].to_list() if "horse_id" in indexed.columns else [None] * n
    driver_ids = indexed["driver_id"].to_list() if "driver_id" in indexed.columns else [None] * n
    trainer_ids = indexed["trainer_id"].to_list() if "trainer_id" in indexed.columns else [None] * n
    is_winners = indexed["is_winner"].to_list() if "is_winner" in indexed.columns else [None] * n
    places = indexed["place"].to_list() if "place" in indexed.columns else [None] * n
    gallopeds = indexed["galloped"].to_list() if "galloped" in indexed.columns else [None] * n
    km_times = (
        indexed["km_time_seconds"].to_list() if "km_time_seconds" in indexed.columns else [None] * n
    )

    horse_prior_starts = np.zeros(n, dtype=np.float64)
    horse_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    horse_top3_rate = np.full(n, cfg.default_top3_prior, dtype=np.float64)
    horse_gallop_rate = np.full(n, cfg.default_gallop_prior, dtype=np.float64)
    horse_avg_km_time = np.full(n, 75.0, dtype=np.float64)
    days_since_last = np.full(n, 60.0, dtype=np.float64)
    driver_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    driver_top3_rate = np.full(n, cfg.default_top3_prior, dtype=np.float64)
    trainer_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    trainer_top3_rate = np.full(n, cfg.default_top3_prior, dtype=np.float64)

    horse_hist: dict[int, deque[_HistoryEntry]] = defaultdict(deque)
    driver_hist: dict[int, deque[_HistoryEntry]] = defaultdict(deque)
    trainer_hist: dict[int, deque[_HistoryEntry]] = defaultdict(deque)

    idx = 0
    while idx < n:
        current_day = race_dates[idx]
        day_end = idx
        while day_end < n and race_dates[day_end] == current_day:
            day_end += 1

        # Pass 1: compute features strictly from history prior to current_day.
        for row_i in range(idx, day_end):
            hid = horse_ids[row_i]
            if hid is not None:
                hist = horse_hist.get(int(hid))
                if hist:
                    _prune_by_days(hist, current_day, cfg.horse_lookback_days)
                    recent = (
                        list(hist)[-cfg.horse_recent_races :]
                        if cfg.horse_recent_races > 0
                        else list(hist)
                    )
                    if recent:
                        count = len(recent)
                        horse_prior_starts[row_i] = float(count)
                        wins = sum(e.is_winner for e in recent)
                        top3s = sum(e.is_top3 for e in recent)
                        gallops = sum(e.galloped for e in recent)
                        horse_win_rate[row_i] = _smoothed_rate(
                            wins, count, cfg.default_win_prior, cfg.prior_strength
                        )
                        horse_top3_rate[row_i] = _smoothed_rate(
                            top3s, count, cfg.default_top3_prior, cfg.prior_strength
                        )
                        horse_gallop_rate[row_i] = _smoothed_rate(
                            gallops, count, cfg.default_gallop_prior, cfg.prior_strength
                        )
                        valid_times = [
                            e.km_time_seconds
                            for e in recent
                            if e.km_time_seconds is not None and math.isfinite(e.km_time_seconds)
                        ]
                        if valid_times:
                            horse_avg_km_time[row_i] = float(sum(valid_times) / len(valid_times))
                        days_since_last[row_i] = float((current_day - recent[-1].race_date).days)

            did = driver_ids[row_i]
            if did is not None:
                d_hist = driver_hist.get(int(did))
                if d_hist:
                    _prune_by_days(d_hist, current_day, cfg.driver_lookback_days)
                    if d_hist:
                        count = len(d_hist)
                        driver_win_rate[row_i] = _smoothed_rate(
                            sum(e.is_winner for e in d_hist),
                            count,
                            cfg.default_win_prior,
                            cfg.prior_strength,
                        )
                        driver_top3_rate[row_i] = _smoothed_rate(
                            sum(e.is_top3 for e in d_hist),
                            count,
                            cfg.default_top3_prior,
                            cfg.prior_strength,
                        )

            tid = trainer_ids[row_i]
            if tid is not None:
                t_hist = trainer_hist.get(int(tid))
                if t_hist:
                    _prune_by_days(t_hist, current_day, cfg.trainer_lookback_days)
                    if t_hist:
                        count = len(t_hist)
                        trainer_win_rate[row_i] = _smoothed_rate(
                            sum(e.is_winner for e in t_hist),
                            count,
                            cfg.default_win_prior,
                            cfg.prior_strength,
                        )
                        trainer_top3_rate[row_i] = _smoothed_rate(
                            sum(e.is_top3 for e in t_hist),
                            count,
                            cfg.default_top3_prior,
                            cfg.prior_strength,
                        )

        # Pass 2: record completed non-scratched results from current_day for future days only.
        for row_i in range(idx, day_end):
            if scratched_list[row_i] or is_winners[row_i] is None:
                continue
            place_val = places[row_i]
            km_val = km_times[row_i]
            entry = _HistoryEntry(
                race_date=current_day,
                is_winner=1 if bool(is_winners[row_i]) else 0,
                is_top3=1 if (place_val is not None and 1 <= int(place_val) <= 3) else 0,
                galloped=1 if bool(gallopeds[row_i]) else 0,
                km_time_seconds=float(km_val) if km_val is not None else None,
            )
            hid = horse_ids[row_i]
            if hid is not None:
                horse_hist[int(hid)].append(entry)
            did = driver_ids[row_i]
            if did is not None:
                driver_hist[int(did)].append(entry)
            tid = trainer_ids[row_i]
            if tid is not None:
                trainer_hist[int(tid)].append(entry)

        idx = day_end

    with_hist = indexed.with_columns(
        pl.Series("feat_horse_prior_starts", horse_prior_starts),
        pl.Series("feat_horse_win_rate", horse_win_rate),
        pl.Series("feat_horse_top3_rate", horse_top3_rate),
        pl.Series("feat_horse_gallop_rate", horse_gallop_rate),
        pl.Series("feat_horse_avg_km_time", horse_avg_km_time),
        pl.Series("feat_days_since_last_race", days_since_last),
        pl.Series("feat_driver_win_rate", driver_win_rate),
        pl.Series("feat_driver_top3_rate", driver_top3_rate),
        pl.Series("feat_trainer_win_rate", trainer_win_rate),
        pl.Series("feat_trainer_top3_rate", trainer_top3_rate),
    )
    return with_hist.sort("_orig_idx").drop("_orig_idx")


def _prune_by_days(
    history: deque[_HistoryEntry],
    current_day: date,
    lookback_days: int | None,
) -> None:
    if lookback_days is None:
        return
    while history and (current_day - history[0].race_date).days > lookback_days:
        history.popleft()


def _smoothed_rate(successes: int, total: int, prior: float, strength: float) -> float:
    return (successes + strength * prior) / (total + strength)
