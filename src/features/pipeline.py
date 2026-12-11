"""Leakage-free feature engineering pipeline for trotting races.

Features come from three sources, all known before post time:

- the race card and ATG's pre-race statistics snapshot (horse, driver, trainer),
- crowd opinion (win odds and marking-bet distribution),
- form derived from strictly earlier races in the local dataset.

Unknown values are left null so models can treat "missing" explicitly instead of
confusing it with a real value.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np
import polars as pl

from src.features.ratings import (
    RATING_FEATURES,
    VOLTE_TO_AUTO_SECONDS,
    RatingConfig,
    add_strength_ratings,
    distance_to_2140_offset,
)

MarketInfo = Literal["all", "bet_distribution", "none"]

# Win-odds features. Historical rows hold *closing* odds; long before post time the
# win pool is too thin for these to be reliable.
ODDS_FEATURES: tuple[str, ...] = (
    "feat_log_implied_prob",
    "feat_log_implied_fav_ratio",
    "feat_bet_dist_vs_odds",
)
# Crowd features that stay usable before a pool game's deadline: the marking-bet
# distribution, with win odds standing in only for races outside any pool game.
PRE_DEADLINE_CROWD_FEATURES: tuple[str, ...] = (
    "feat_log_bet_dist_prob",
    "feat_log_odds_prob_no_pool",
    "feat_log_crowd_fav_ratio",
)
CONTEXT_FEATURES: tuple[str, ...] = (
    "feat_field_size",
    "feat_is_auto_start",
    "feat_race_distance",
    "feat_log_first_prize",
    "feat_has_bet_dist",
    "feat_is_major_pool",
    "feat_is_coldblood",
    "feat_is_mare_race",
    "feat_track_heavy_or_dead",
    "feat_is_barefoot_ban_season",
    "feat_race_month_sin",
    "feat_race_month_cos",
    "feat_is_se",
    "feat_is_no",
    "feat_is_fr",
)
CARD_FEATURES: tuple[str, ...] = (
    "feat_post_position",
    "feat_is_spring_post",
    "feat_is_back_row",
    "feat_is_rail_post",
    "feat_distance_handicap",
    "feat_horse_age",
    "feat_is_mare",
    "feat_is_stallion",
    "feat_log_horse_money",
    "feat_horse_money_zscore",
    "feat_money_to_prop_limit",
    "feat_horse_record",
    "feat_horse_record_diff",
    "feat_cond_record",
    "feat_barefoot_front",
    "feat_barefoot_back",
    "feat_shoe_changed",
    "feat_american_sulky",
    "feat_sulky_changed",
    "feat_horse_home_track",
    "feat_driver_home_track",
    "feat_trainer_home_track",
    "feat_driver_is_pro",
)
STATISTICS_FEATURES: tuple[str, ...] = (
    "feat_life_starts_log",
    "feat_life_win_rate",
    "feat_life_top3_rate",
    "feat_log_earnings_per_start",
    "feat_recent_starts_log",
    "feat_recent_win_rate",
    "feat_recent_top3_rate",
    "feat_recent_log_earnings_per_start",
    "feat_log_last5_avg_odds",
    "feat_driver_stat_starts_log",
    "feat_driver_stat_win_rate",
    "feat_driver_stat_top3_rate",
    "feat_driver_stat_log_earnings_per_start",
    "feat_trainer_stat_starts_log",
    "feat_trainer_stat_win_rate",
    "feat_trainer_stat_top3_rate",
)
HISTORY_FEATURES: tuple[str, ...] = (
    "feat_horse_prior_starts",
    "feat_horse_win_rate",
    "feat_horse_top3_rate",
    "feat_horse_gallop_rate",
    "feat_horse_dq_rate",
    "feat_galloped_last_race",
    "feat_horse_avg_km_time",
    "feat_horse_avg_rel_km_time",
    "feat_horse_avg_finish_pct",
    "feat_horse_recent_finish_trend",
    "feat_horse_cond_win_rate",
    "feat_horse_cond_top3_rate",
    "feat_class_change_log_prize",
    "feat_horse_avg_log_implied",
    "feat_horse_market_resid",
    "feat_days_since_last_race",
    "feat_driver_changed",
    "feat_driver_elo_delta",
    "feat_driver_horse_starts",
    "feat_driver_horse_win_rate",
    "feat_driver_win_rate",
    "feat_driver_top3_rate",
    "feat_driver_market_resid",
    "feat_trainer_win_rate",
    "feat_trainer_top3_rate",
    "feat_trainer_market_resid",
    "feat_trainer_short_win_rate",
    "feat_trainer_short_top3_rate",
    "feat_post_win_rate",
    "feat_post_market_resid",
    "feat_track_post_win_rate",
    "feat_track_post_market_resid",
)
# Features that also get a race-relative version (value minus the race mean over
# active starters), which tree models cannot derive from a single row.
RELATIVE_BASES: tuple[str, ...] = (
    "feat_horse_age",
    "feat_log_horse_money",
    "feat_money_to_prop_limit",
    "feat_cond_record",
    "feat_life_win_rate",
    "feat_life_top3_rate",
    "feat_log_earnings_per_start",
    "feat_recent_win_rate",
    "feat_recent_top3_rate",
    "feat_recent_log_earnings_per_start",
    "feat_log_last5_avg_odds",
    "feat_driver_stat_win_rate",
    "feat_trainer_stat_win_rate",
    "feat_horse_win_rate",
    "feat_horse_dq_rate",
    "feat_horse_cond_win_rate",
    "feat_class_change_log_prize",
    "feat_horse_avg_rel_km_time",
    "feat_horse_avg_finish_pct",
    "feat_horse_avg_log_implied",
    "feat_days_since_last_race",
    "feat_driver_elo_delta",
    "feat_driver_horse_win_rate",
    "feat_trainer_short_win_rate",
    "feat_horse_time_rating",
    "feat_driver_time_rating",
    "feat_trainer_time_rating",
    "feat_horse_elo_rating",
    "feat_driver_elo_rating",
    "feat_trainer_elo_rating",
    "feat_log_start_points",
    "feat_conv_km_time",
    "feat_conv_record_time",
    "feat_track_post_win_rate",
)
RELATIVE_FEATURES: tuple[str, ...] = tuple(f"{name}_rel" for name in RELATIVE_BASES)
TIME_MODEL_FEATURES: tuple[str, ...] = (
    "feat_conv_km_time",
    "feat_conv_record_time",
    "feat_handicap_penalty_sec",
    "feat_log_start_points",
    "feat_first_barefoot_all",
    "feat_trainer_changed",
    "feat_won_last_race",
    "feat_poor_last_race",
    "feat_is_spartrappa",
)

_NON_MARKET_FEATURES: tuple[str, ...] = (
    *CONTEXT_FEATURES,
    *CARD_FEATURES,
    *STATISTICS_FEATURES,
    *HISTORY_FEATURES,
    *RATING_FEATURES,
    *TIME_MODEL_FEATURES,
)
FEATURE_COLUMNS: tuple[str, ...] = (
    *ODDS_FEATURES,
    *PRE_DEADLINE_CROWD_FEATURES,
    *_NON_MARKET_FEATURES,
    *RELATIVE_FEATURES,
)


def feature_columns(
    market: MarketInfo = "all",
    *,
    include_relative: bool = True,
) -> tuple[str, ...]:
    """Return the feature set for a given level of crowd information.

    - ``"all"``: win odds and marking-bet distribution (closing-odds analysis).
    - ``"bet_distribution"``: marking-bet distribution only, for building a system
      before the deadline when win odds are not yet meaningful.
    - ``"none"``: no crowd information at all.
    """
    if market == "all":
        crowd: tuple[str, ...] = (*ODDS_FEATURES, "feat_log_bet_dist_prob")
    elif market == "bet_distribution":
        crowd = PRE_DEADLINE_CROWD_FEATURES
    elif market == "none":
        crowd = ()
    else:
        raise ValueError(f"Unknown market information level: {market}")
    relative = RELATIVE_FEATURES if include_relative else ()
    return (*crowd, *_NON_MARKET_FEATURES, *relative)


@dataclass(frozen=True)
class FeatureConfig:
    """Configurable lookback windows and smoothing parameters for feature engineering."""

    horse_recent_races: int = 5
    horse_lookback_days: int | None = 365
    driver_lookback_days: int = 365
    trainer_lookback_days: int = 365
    trainer_short_lookback_days: int = 30
    prior_strength: float = 5.0
    person_prior_strength: float = 30.0
    trainer_short_prior_strength: float = 10.0
    cond_prior_strength: float = 5.0
    driver_horse_prior_strength: float = 5.0
    post_prior_strength: float = 50.0
    track_post_prior_strength: float = 25.0
    default_win_prior: float = 0.08
    default_top3_prior: float = 0.25
    default_gallop_prior: float = 0.15
    default_dq_prior: float = 0.05
    conv_km_recency_weight: float = 1.4
    short_distance_below_m: int = 2000
    long_distance_from_m: int = 2600
    min_bet_distribution_pct: float = 0.005


_STAT_PERIOD_FIELDS: tuple[str, ...] = ("starts", "wins", "seconds", "thirds", "earnings_sek")
_RECORD_COLUMNS: tuple[str, ...] = tuple(
    f"horse_record_{method}_{dist}_seconds"
    for method in ("auto", "volte")
    for dist in ("short", "medium", "long")
)
# Raw input columns the pipeline reads; missing ones are treated as entirely null.
_INPUT_COLUMNS: dict[str, pl.DataType] = {
    "start_number": pl.Int64(),
    "post_position": pl.Int64(),
    "distance": pl.Int64(),
    "scratched": pl.Boolean(),
    "game_type": pl.String(),
    "horse_id": pl.Int64(),
    "horse_name": pl.String(),
    "horse_age": pl.Int64(),
    "horse_sex": pl.String(),
    "horse_money_sek": pl.Int64(),
    "horse_record_seconds": pl.Float64(),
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
    "win_odds": pl.Float64(),
    "final_odds": pl.Float64(),
    "bet_distribution_pct": pl.Float64(),
    "place": pl.Int64(),
    "finish_order": pl.Int64(),
    "km_time_seconds": pl.Float64(),
    "galloped": pl.Boolean(),
    "disqualified": pl.Boolean(),
    "is_winner": pl.Boolean(),
    "horse_start_points": pl.Int64(),
    "horse_last5_avg_odds": pl.Float64(),
    "horse_home_track_id": pl.Int64(),
    "driver_home_track_id": pl.Int64(),
    "trainer_home_track_id": pl.Int64(),
    "first_prize_sek": pl.Int64(),
    "max_money_sek": pl.Int64(),
    "start_method": pl.String(),
    "track_id": pl.Int64(),
    "track_country": pl.String(),
    "track_condition": pl.String(),
    "race_name": pl.String(),
    "is_spartrappa": pl.Boolean(),
    **{
        f"{entity}_{period}_{field}": pl.Int64()
        for entity, periods in (
            ("horse", ("life", "year", "prev_year")),
            ("driver", ("year", "prev_year")),
            ("trainer", ("year", "prev_year")),
        )
        for period in periods
        for field in _STAT_PERIOD_FIELDS
    },
    **{name: pl.Float64() for name in _RECORD_COLUMNS},
}
_RACE_JOIN_COLUMNS: tuple[str, ...] = (
    "first_prize_sek",
    "max_money_sek",
    "start_method",
    "track_id",
    "track_country",
    "track_condition",
    "race_name",
    "is_spartrappa",
    "scheduled_start_time",
    "race_number",
    "leg_number",
)
# ATG encodes non-finishers with large finish-order codes; real positions are small.
_MAX_VALID_FINISH_ORDER = 30
_MIN_KM_TIME_SECONDS = 55.0
_MAX_KM_TIME_SECONDS = 200.0


def handicap_penalty_per_20m(race_distance_m: float) -> float:
    """Extra km-time seconds required per 20m handicap at ``race_distance_m``."""
    if race_distance_m < 1900.0:
        return 0.9
    if race_distance_m < 2400.0:
        return 0.7
    if race_distance_m < 2900.0:
        return 0.6
    return 0.5


def build_features(
    starts: pl.DataFrame,
    races: pl.DataFrame | None = None,
    *,
    config: FeatureConfig | None = None,
    rating_config: RatingConfig | None = None,
) -> pl.DataFrame:
    """Compute strictly leakage-free pre-race and historical features for ``starts``.

    All form statistics for a race on ``race_date`` are computed exclusively from
    completed non-scratched starts with ``prior_race_date < race_date`` within the
    configured lookback windows.
    """
    cfg = config or FeatureConfig()
    rcfg = rating_config or RatingConfig()
    if starts.height == 0:
        return starts.with_columns(
            [pl.lit(None, dtype=pl.Float64()).alias(c) for c in FEATURE_COLUMNS]
        )

    df = starts
    if races is not None and races.height > 0:
        race_cols = [
            col for col in _RACE_JOIN_COLUMNS if col in races.columns and col not in df.columns
        ]
        if race_cols:
            df = df.join(
                races.select(["race_id", *race_cols]).unique(subset=["race_id"]),
                on="race_id",
                how="left",
            )

    placeholders = [name for name in _INPUT_COLUMNS if name not in df.columns]
    df = df.with_columns(
        [pl.lit(None, dtype=_INPUT_COLUMNS[name]).alias(name) for name in placeholders]
    )

    df = _add_prerace_features(df, cfg)
    df = add_strength_ratings(df, rcfg)
    df = _add_historical_features(df, cfg)
    df = _add_relative_features(df)
    return df.drop([*placeholders, "_active", "_implied_prob"])


def _positive(expr: pl.Expr) -> pl.Expr:
    return expr.is_finite() & (expr > 0.0)


def _smoothed_rate_expr(
    successes: pl.Expr, total: pl.Expr, prior: float, strength: float
) -> pl.Expr:
    """Shrink ``successes / total`` towards ``prior``; null when ``total`` is unknown."""
    total_f = total.cast(pl.Float64)
    # Foreign statistics occasionally report more placings than starts.
    capped = pl.min_horizontal(successes.fill_null(0).cast(pl.Float64), total_f)
    return (capped + strength * prior) / (total_f + strength)


def _log_earnings_per_start(earnings: pl.Expr, starts: pl.Expr) -> pl.Expr:
    return (
        pl.when(starts > 0)
        .then((earnings.fill_null(0).cast(pl.Float64) / starts.cast(pl.Float64)).log1p())
        .otherwise(None)
    )


def _plausible_km_time(expr: pl.Expr) -> pl.Expr:
    """Null out kilometer times outside the physically plausible range for trotters."""
    seconds = expr.cast(pl.Float64)
    return (
        pl.when((seconds > _MIN_KM_TIME_SECONDS) & (seconds < _MAX_KM_TIME_SECONDS))
        .then(seconds)
        .otherwise(None)
    )


def _two_year_sum(entity: str, field: str) -> pl.Expr:
    """Sum the current and previous calendar year; null when neither is reported."""
    current = pl.col(f"{entity}_year_{field}")
    previous = pl.col(f"{entity}_prev_year_{field}")
    return (
        pl.when(current.is_null() & previous.is_null())
        .then(None)
        .otherwise(current.fill_null(0) + previous.fill_null(0))
    )


def _top3(wins: pl.Expr, seconds: pl.Expr, thirds: pl.Expr) -> pl.Expr:
    return wins.fill_null(0) + seconds.fill_null(0) + thirds.fill_null(0)


def _person_features(entity: str, cfg: FeatureConfig) -> list[pl.Expr]:
    starts = _two_year_sum(entity, "starts")
    wins = _two_year_sum(entity, "wins")
    top3 = _top3(wins, _two_year_sum(entity, "seconds"), _two_year_sum(entity, "thirds"))
    return [
        starts.cast(pl.Float64).log1p().alias(f"feat_{entity}_stat_starts_log"),
        _smoothed_rate_expr(wins, starts, cfg.default_win_prior, cfg.person_prior_strength).alias(
            f"feat_{entity}_stat_win_rate"
        ),
        _smoothed_rate_expr(top3, starts, cfg.default_top3_prior, cfg.person_prior_strength).alias(
            f"feat_{entity}_stat_top3_rate"
        ),
    ]


def _distance_bucket(distance_m: float, cfg: FeatureConfig) -> int:
    """Categorize race distance as short (0), medium (1), or long (2)."""
    if distance_m < cfg.short_distance_below_m:
        return 0
    if distance_m >= cfg.long_distance_from_m:
        return 2
    return 1


def _add_prerace_features(starts: pl.DataFrame, cfg: FeatureConfig) -> pl.DataFrame:
    """Add crowd, race-context, race-card, and ATG statistics features."""
    is_active = ~pl.col("scratched").fill_null(False)

    win_odds = pl.col("win_odds").cast(pl.Float64)
    final_odds = pl.col("final_odds").cast(pl.Float64)
    # Non-pool /races/{id} rows stored before the schema fallback only carry final_odds.
    effective_odds = (
        pl.when(_positive(win_odds))
        .then(win_odds)
        .when(_positive(final_odds))
        .then(final_odds)
        .otherwise(None)
    )
    bet_dist = pl.col("bet_distribution_pct").cast(pl.Float64)

    is_auto = (pl.col("start_method") == "auto").fill_null(False)
    is_short = pl.col("feat_race_distance") < cfg.short_distance_below_m
    is_long = pl.col("feat_race_distance") >= cfg.long_distance_from_m

    def record_for(method: str) -> pl.Expr:
        return (
            pl.when(is_short)
            .then(pl.col(f"horse_record_{method}_short_seconds"))
            .when(is_long)
            .then(pl.col(f"horse_record_{method}_long_seconds"))
            .otherwise(pl.col(f"horse_record_{method}_medium_seconds"))
        )

    life_starts = pl.col("horse_life_starts")
    recent_starts = _two_year_sum("horse", "starts")
    recent_wins = _two_year_sum("horse", "wins")
    last5_odds = pl.col("horse_last5_avg_odds")
    log_money = pl.col("feat_log_horse_money")
    record = _plausible_km_time(pl.col("horse_record_seconds"))
    race_name_lower = pl.col("race_name").fill_null("").str.to_lowercase()
    track_cond_lower = pl.col("track_condition").fill_null("").str.to_lowercase()
    track_country_upper = pl.col("track_country").fill_null("").str.to_uppercase()
    race_month = pl.col("race_date").str.slice(5, 2).cast(pl.Int64, strict=False)
    shoes_known = pl.col("shoes_reported").fill_null(True)
    sulky_known = pl.col("sulky_reported").fill_null(True)
    driver_lic_lower = pl.col("driver_license").str.strip_chars().str.to_lowercase()

    return (
        starts.with_columns(
            is_active.alias("_active"),
            pl.when(is_active & effective_odds.is_not_null())
            .then(1.0 / effective_odds)
            .otherwise(None)
            .alias("_raw_imp"),
            pl.when(is_active & _positive(bet_dist))
            .then(bet_dist)
            .otherwise(None)
            .alias("_raw_dist"),
            pl.col("horse_money_sek")
            .cast(pl.Float64)
            .clip(lower_bound=0.0)
            .log1p()
            .alias("feat_log_horse_money"),
            pl.col("distance").cast(pl.Float64).min().over("race_id").alias("feat_race_distance"),
        )
        .with_columns(
            is_active.cast(pl.Float64).sum().over("race_id").alias("feat_field_size"),
            pl.col("_raw_imp").sum().over("race_id").alias("_imp_sum"),
            pl.col("_raw_dist").sum().over("race_id").alias("_dist_race_sum"),
        )
        .with_columns(
            (pl.col("_dist_race_sum") > 0.0).fill_null(False).alias("_has_dist"),
            # Horses rounded down to 0 % still carry a small real chance.
            pl.when(pl.col("_active") & (pl.col("_dist_race_sum") > 0.0))
            .then(pl.col("_raw_dist").fill_null(0.0).clip(lower_bound=cfg.min_bet_distribution_pct))
            .otherwise(None)
            .alias("_floored_dist"),
            pl.when(~pl.col("_active"))
            .then(None)
            .when(pl.col("_imp_sum") > 0.0)
            .then(pl.col("_raw_imp").fill_null(0.0) / pl.col("_imp_sum"))
            .when(pl.col("feat_field_size") > 0.0)
            .then(1.0 / pl.col("feat_field_size"))
            .otherwise(None)
            .alias("_implied_prob"),
        )
        .with_columns(
            pl.col("_implied_prob").clip(lower_bound=1e-6).log().alias("feat_log_implied_prob"),
            (pl.col("_floored_dist") / pl.col("_floored_dist").sum().over("race_id"))
            .log()
            .alias("feat_log_bet_dist_prob"),
        )
        .with_columns(
            (
                pl.col("feat_log_implied_prob")
                - pl.col("feat_log_implied_prob").max().over("race_id")
            ).alias("feat_log_implied_fav_ratio"),
            (pl.col("feat_log_bet_dist_prob") - pl.col("feat_log_implied_prob")).alias(
                "feat_bet_dist_vs_odds"
            ),
            pl.when(pl.col("_has_dist"))
            .then(None)
            .otherwise(pl.col("feat_log_implied_prob"))
            .alias("feat_log_odds_prob_no_pool"),
            pl.coalesce("feat_log_bet_dist_prob", "feat_log_implied_prob").alias("_log_crowd"),
            pl.col("_has_dist").cast(pl.Float64).alias("feat_has_bet_dist"),
            pl.col("game_type")
            .fill_null("")
            .str.to_uppercase()
            .is_in(["V75", "V85", "V86", "GS75"])
            .cast(pl.Float64)
            .alias("feat_is_major_pool"),
            pl.col("is_spartrappa").fill_null(False).cast(pl.Float64).alias("feat_is_spartrappa"),
            (
                race_name_lower.str.contains("kallblod")
                | (record.median().over("race_id") >= 84.0).fill_null(False)
            )
            .cast(pl.Float64)
            .alias("feat_is_coldblood"),
            (
                race_name_lower.str.contains("sto")
                | (
                    (pl.col("horse_sex") == "mare").filter(pl.col("_active")).all().over("race_id")
                ).fill_null(False)
            )
            .cast(pl.Float64)
            .alias("feat_is_mare_race"),
            track_cond_lower.is_in(["dead", "heavy", "winter"])
            .cast(pl.Float64)
            .alias("feat_track_heavy_or_dead"),
            ((track_country_upper == "SE") & race_month.is_in([12, 1, 2]))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_is_barefoot_ban_season"),
            (race_month.cast(pl.Float64) * (2.0 * np.pi / 12.0)).sin().alias("feat_race_month_sin"),
            (race_month.cast(pl.Float64) * (2.0 * np.pi / 12.0)).cos().alias("feat_race_month_cos"),
            (track_country_upper == "SE").cast(pl.Float64).alias("feat_is_se"),
            (track_country_upper == "NO").cast(pl.Float64).alias("feat_is_no"),
            (track_country_upper == "FR").cast(pl.Float64).alias("feat_is_fr"),
            is_auto.cast(pl.Float64).alias("feat_is_auto_start"),
            pl.col("first_prize_sek")
            .cast(pl.Float64)
            .clip(lower_bound=0.0)
            .log1p()
            .alias("feat_log_first_prize"),
            pl.col("post_position").cast(pl.Float64).alias("feat_post_position"),
            (~is_auto & pl.col("post_position").is_in([6, 7]))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_is_spring_post"),
            (is_auto & (pl.col("post_position") >= 9))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_is_back_row"),
            (pl.col("post_position") == 1)
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_is_rail_post"),
            (pl.col("distance").cast(pl.Float64) - pl.col("feat_race_distance"))
            .fill_null(0.0)
            .alias("feat_distance_handicap"),
            pl.when(pl.col("horse_age") > 0)
            .then(pl.col("horse_age").cast(pl.Float64))
            .otherwise(None)
            .alias("feat_horse_age"),
            (pl.col("horse_sex") == "mare").fill_null(False).cast(pl.Float64).alias("feat_is_mare"),
            (pl.col("horse_sex") == "stallion")
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_is_stallion"),
            (
                (log_money - log_money.mean().over("race_id")) / log_money.std().over("race_id")
            ).alias("_money_z"),
            pl.when((pl.col("max_money_sek") > 0) & pl.col("horse_money_sek").is_not_null())
            .then(
                (
                    pl.col("horse_money_sek").cast(pl.Float64)
                    / pl.col("max_money_sek").cast(pl.Float64)
                ).clip(lower_bound=0.0, upper_bound=2.0)
            )
            .otherwise(None)
            .alias("feat_money_to_prop_limit"),
            record.alias("feat_horse_record"),
            (record - record.median().over("race_id"))
            .fill_null(0.0)
            .alias("feat_horse_record_diff"),
            pl.when(is_auto)
            .then(record_for("auto"))
            .otherwise(record_for("volte"))
            .alias("feat_cond_record"),
            pl.when(shoes_known & pl.col("front_shoe").is_not_null())
            .then((~pl.col("front_shoe")).cast(pl.Float64))
            .otherwise(None)
            .alias("feat_barefoot_front"),
            pl.when(shoes_known & pl.col("back_shoe").is_not_null())
            .then((~pl.col("back_shoe")).cast(pl.Float64))
            .otherwise(None)
            .alias("feat_barefoot_back"),
            pl.when(
                shoes_known
                & (
                    pl.col("front_shoe_changed").is_not_null()
                    | pl.col("back_shoe_changed").is_not_null()
                )
            )
            .then(
                (
                    pl.col("front_shoe_changed").fill_null(False)
                    | pl.col("back_shoe_changed").fill_null(False)
                ).cast(pl.Float64)
            )
            .otherwise(None)
            .alias("feat_shoe_changed"),
            pl.when(sulky_known & pl.col("sulky_type_code").is_not_null())
            .then((pl.col("sulky_type_code") == "AM").cast(pl.Float64))
            .otherwise(None)
            .alias("feat_american_sulky"),
            pl.when(sulky_known & pl.col("sulky_type_changed").is_not_null())
            .then(pl.col("sulky_type_changed").cast(pl.Float64))
            .otherwise(None)
            .alias("feat_sulky_changed"),
            (pl.col("horse_home_track_id") == pl.col("track_id"))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_horse_home_track"),
            (pl.col("driver_home_track_id") == pl.col("track_id"))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_driver_home_track"),
            (pl.col("trainer_home_track_id") == pl.col("track_id"))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("feat_trainer_home_track"),
            pl.when(
                driver_lic_lower.is_null()
                | (driver_lic_lower == "")
                | driver_lic_lower.str.starts_with("okänd")
            )
            .then(None)
            .when(
                driver_lic_lower.str.contains("a-tränare")
                | driver_lic_lower.str.contains("kategori 1")
            )
            .then(1.0)
            .otherwise(0.0)
            .alias("feat_driver_is_pro"),
            life_starts.cast(pl.Float64).log1p().alias("feat_life_starts_log"),
            _smoothed_rate_expr(
                pl.col("horse_life_wins"), life_starts, cfg.default_win_prior, cfg.prior_strength
            ).alias("feat_life_win_rate"),
            _smoothed_rate_expr(
                _top3(
                    pl.col("horse_life_wins"),
                    pl.col("horse_life_seconds"),
                    pl.col("horse_life_thirds"),
                ),
                life_starts,
                cfg.default_top3_prior,
                cfg.prior_strength,
            ).alias("feat_life_top3_rate"),
            _log_earnings_per_start(pl.col("horse_life_earnings_sek"), life_starts).alias(
                "feat_log_earnings_per_start"
            ),
            recent_starts.cast(pl.Float64).log1p().alias("feat_recent_starts_log"),
            _smoothed_rate_expr(
                recent_wins, recent_starts, cfg.default_win_prior, cfg.prior_strength
            ).alias("feat_recent_win_rate"),
            _smoothed_rate_expr(
                _top3(
                    recent_wins,
                    _two_year_sum("horse", "seconds"),
                    _two_year_sum("horse", "thirds"),
                ),
                recent_starts,
                cfg.default_top3_prior,
                cfg.prior_strength,
            ).alias("feat_recent_top3_rate"),
            _log_earnings_per_start(_two_year_sum("horse", "earnings_sek"), recent_starts).alias(
                "feat_recent_log_earnings_per_start"
            ),
            pl.col("horse_start_points")
            .cast(pl.Float64)
            .clip(lower_bound=0.0)
            .log1p()
            .alias("feat_log_start_points"),
            pl.when(_positive(last5_odds))
            .then(last5_odds.log())
            .otherwise(None)
            .alias("feat_log_last5_avg_odds"),
            *_person_features("driver", cfg),
            _log_earnings_per_start(
                _two_year_sum("driver", "earnings_sek"), _two_year_sum("driver", "starts")
            ).alias("feat_driver_stat_log_earnings_per_start"),
            *_person_features("trainer", cfg),
        )
        .with_columns(
            (pl.col("_log_crowd") - pl.col("_log_crowd").max().over("race_id")).alias(
                "feat_log_crowd_fav_ratio"
            ),
            pl.when(pl.col("_money_z").is_finite())
            .then(pl.col("_money_z"))
            .otherwise(0.0)
            .alias("feat_horse_money_zscore"),
        )
        .drop(
            [
                "_raw_imp",
                "_raw_dist",
                "_imp_sum",
                "_dist_race_sum",
                "_has_dist",
                "_floored_dist",
                "_log_crowd",
                "_money_z",
            ]
        )
    )


@dataclass(frozen=True, slots=True)
class _HorseStart:
    race_date: date
    is_winner: int
    is_top3: int
    galloped: int | None
    disqualified: int
    km_time: float | None
    conv_km_2140: float | None
    rel_km_time: float | None
    finish_pct: float
    log_implied: float | None
    market_resid: float
    driver_key: object
    driver_elo: float | None
    trainer_key: object
    barefoot_all: bool | None
    is_auto: bool
    dist_bucket: int
    log_first_prize: float | None


class _RollingTally:
    """Windowed starts, wins, top-3 finishes, and market residual for one entity."""

    __slots__ = ("entries", "resid", "top3", "wins")

    def __init__(self) -> None:
        self.entries: deque[tuple[date, int, int, float]] = deque()
        self.wins = 0
        self.top3 = 0
        self.resid = 0.0

    def add(self, race_date: date, is_winner: int, is_top3: int, resid: float) -> None:
        self.entries.append((race_date, is_winner, is_top3, resid))
        self.wins += is_winner
        self.top3 += is_top3
        self.resid += resid

    def prune(self, current_day: date, lookback_days: int | None) -> None:
        if lookback_days is None:
            return
        entries = self.entries
        while entries and (current_day - entries[0][0]).days > lookback_days:
            _, is_winner, is_top3, resid = entries.popleft()
            self.wins -= is_winner
            self.top3 -= is_top3
            self.resid -= resid


def _entity_keys(ids: list[object], names: list[object]) -> list[object]:
    """Resolve a stable key per row, falling back to the name when the ID is missing.

    Foreign races often omit IDs; a name seen elsewhere with an ID maps to that ID so
    one entity keeps a single history.
    """
    normalized = [str(name).strip().casefold() if name is not None else None for name in names]
    id_by_name: dict[str, object] = {}
    for entity_id, name in zip(ids, normalized, strict=True):
        if entity_id is not None and name:
            id_by_name.setdefault(name, entity_id)

    keys: list[object] = []
    for entity_id, name in zip(ids, normalized, strict=True):
        if entity_id is not None:
            keys.append(entity_id)
        elif name:
            keys.append(id_by_name.get(name, name))
        else:
            keys.append(None)
    return keys


def _add_historical_features(starts: pl.DataFrame, cfg: FeatureConfig) -> pl.DataFrame:
    """Compute strictly past horse/driver/trainer/post-position form day by day."""
    indexed = (
        starts.with_row_index("_orig_idx")
        .with_columns(
            _plausible_km_time(pl.col("km_time_seconds")).alias("_km"),
            pl.col("_active").cast(pl.Int64).sum().over("race_id").alias("_n_active"),
        )
        .with_columns(
            (
                pl.col("_km") - pl.col("_km").filter(pl.col("_active")).median().over("race_id")
            ).alias("_rel_km")
        )
        .sort(["race_date", "race_id", "start_number"])
    )
    n = indexed.height

    race_dates = [date.fromisoformat(d) for d in indexed["race_date"].to_list()]
    active = indexed["_active"].to_list()
    horse_keys = _entity_keys(indexed["horse_id"].to_list(), indexed["horse_name"].to_list())
    driver_keys = _entity_keys(indexed["driver_id"].to_list(), indexed["driver_name"].to_list())
    trainer_keys = _entity_keys(indexed["trainer_id"].to_list(), indexed["trainer_name"].to_list())
    is_winners = indexed["is_winner"].to_list()
    places = indexed["place"].to_list()
    finish_orders = indexed["finish_order"].to_list()
    gallopeds = indexed["galloped"].to_list()
    disqualifieds = indexed["disqualified"].to_list()
    km_times = indexed["_km"].to_list()
    rel_km_times = indexed["_rel_km"].to_list()
    n_actives = indexed["_n_active"].to_list()
    implied = indexed["_implied_prob"].to_list()
    is_auto = (indexed["start_method"] == "auto").fill_null(False).to_list()
    posts = indexed["post_position"].to_list()
    track_ids = indexed["track_id"].to_list()
    track_countries = indexed["track_country"].to_list()
    distances = indexed["distance"].cast(pl.Float64).fill_null(2140.0).to_list()
    race_distances = indexed["feat_race_distance"].cast(pl.Float64).fill_null(2140.0).to_list()
    handicaps = indexed["feat_distance_handicap"].cast(pl.Float64).fill_null(0.0).to_list()
    log_first_prizes = indexed["feat_log_first_prize"].cast(pl.Float64).to_list()
    driver_elos = (
        indexed["feat_driver_elo_rating"].cast(pl.Float64).to_list()
        if "feat_driver_elo_rating" in indexed.columns
        else [None] * n
    )
    shoes_reported_list = indexed["shoes_reported"].to_list()
    front_shoes = indexed["front_shoe"].to_list()
    back_shoes = indexed["back_shoe"].to_list()

    record_specs: tuple[tuple[str, float, bool], ...] = (
        ("horse_record_auto_short_seconds", 1640.0, True),
        ("horse_record_auto_medium_seconds", 2140.0, True),
        ("horse_record_auto_long_seconds", 2640.0, True),
        ("horse_record_volte_short_seconds", 1640.0, False),
        ("horse_record_volte_medium_seconds", 2140.0, False),
        ("horse_record_volte_long_seconds", 2640.0, False),
    )
    record_lists = [indexed[col].to_list() for col, _, _ in record_specs]
    fallback_records = indexed["horse_record_seconds"].to_list()

    nan = float("nan")
    horse_prior_starts = np.zeros(n, dtype=np.float64)
    horse_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    horse_top3_rate = np.full(n, cfg.default_top3_prior, dtype=np.float64)
    horse_gallop_rate = np.full(n, cfg.default_gallop_prior, dtype=np.float64)
    horse_dq_rate = np.full(n, cfg.default_dq_prior, dtype=np.float64)
    galloped_last_race = np.zeros(n, dtype=np.float64)
    horse_avg_km = np.full(n, nan, dtype=np.float64)
    horse_avg_rel_km = np.full(n, nan, dtype=np.float64)
    horse_avg_finish = np.full(n, nan, dtype=np.float64)
    horse_recent_finish_trend = np.full(n, nan, dtype=np.float64)
    horse_cond_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    horse_cond_top3_rate = np.full(n, cfg.default_top3_prior, dtype=np.float64)
    class_change_log_prize = np.full(n, nan, dtype=np.float64)
    horse_avg_log_implied = np.full(n, nan, dtype=np.float64)
    horse_resid = np.zeros(n, dtype=np.float64)
    days_since_last = np.full(n, nan, dtype=np.float64)
    driver_changed = np.zeros(n, dtype=np.float64)
    driver_elo_delta = np.full(n, nan, dtype=np.float64)
    driver_horse_starts = np.zeros(n, dtype=np.float64)
    driver_horse_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    trainer_short_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    trainer_short_top3_rate = np.full(n, cfg.default_top3_prior, dtype=np.float64)
    conv_km_time = np.full(n, nan, dtype=np.float64)
    conv_record_time = np.full(n, nan, dtype=np.float64)
    handicap_penalty_sec = np.zeros(n, dtype=np.float64)
    first_barefoot_all = np.zeros(n, dtype=np.float64)
    trainer_changed = np.zeros(n, dtype=np.float64)
    won_last_race = np.zeros(n, dtype=np.float64)
    poor_last_race = np.zeros(n, dtype=np.float64)

    for row_i in range(n):
        h_sec = (handicaps[row_i] / 20.0) * handicap_penalty_per_20m(race_distances[row_i])
        handicap_penalty_sec[row_i] = h_sec
        rec_candidates: list[float] = []
        for rec_list, (_, rec_dist, rec_is_auto) in zip(record_lists, record_specs, strict=True):
            val = rec_list[row_i]
            if val is not None and _MIN_KM_TIME_SECONDS < val < _MAX_KM_TIME_SECONDS:
                method_adj = 0.0 if rec_is_auto else VOLTE_TO_AUTO_SECONDS
                rec_candidates.append(val + distance_to_2140_offset(rec_dist) + method_adj)
        if rec_candidates:
            conv_record_time[row_i] = min(rec_candidates) + h_sec
        else:
            fb = fallback_records[row_i]
            if fb is not None and _MIN_KM_TIME_SECONDS < fb < _MAX_KM_TIME_SECONDS:
                conv_record_time[row_i] = fb + h_sec
    person_out = {
        entity: (
            np.full(n, cfg.default_win_prior, dtype=np.float64),
            np.full(n, cfg.default_top3_prior, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
        )
        for entity in ("driver", "trainer")
    }
    post_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    post_resid = np.zeros(n, dtype=np.float64)
    track_post_win_rate = np.full(n, cfg.default_win_prior, dtype=np.float64)
    track_post_resid = np.zeros(n, dtype=np.float64)

    horse_hist: dict[object, deque[_HorseStart]] = defaultdict(deque)
    person_hist: dict[str, dict[object, _RollingTally]] = {
        "driver": defaultdict(_RollingTally),
        "trainer": defaultdict(_RollingTally),
    }
    trainer_short_hist: dict[object, _RollingTally] = defaultdict(_RollingTally)
    driver_horse_hist: dict[tuple[object, object], _RollingTally] = defaultdict(_RollingTally)
    person_keys = {"driver": driver_keys, "trainer": trainer_keys}
    person_lookback = {
        "driver": cfg.driver_lookback_days,
        "trainer": cfg.trainer_lookback_days,
    }
    # Per (auto start, post position): [starts, wins, market residual], never windowed.
    post_hist: dict[tuple[bool, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    # Per (track_id, auto start, post position): [starts, wins, market residual].
    track_post_hist: dict[tuple[int, bool, int], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    idx = 0
    while idx < n:
        current_day = race_dates[idx]
        day_end = idx
        while day_end < n and race_dates[day_end] == current_day:
            day_end += 1

        # Pass 1: compute features strictly from history prior to current_day.
        for row_i in range(idx, day_end):
            hkey = horse_keys[row_i]
            hist = horse_hist.get(hkey) if hkey is not None else None
            if hist:
                lookback = cfg.horse_lookback_days
                if lookback is not None:
                    while hist and (current_day - hist[0].race_date).days > lookback:
                        hist.popleft()
                recent = (
                    list(hist)[-cfg.horse_recent_races :]
                    if cfg.horse_recent_races > 0
                    else list(hist)
                )
                if recent:
                    count = len(recent)
                    horse_prior_starts[row_i] = float(count)
                    horse_win_rate[row_i] = _smoothed_rate(
                        sum(e.is_winner for e in recent),
                        count,
                        cfg.default_win_prior,
                        cfg.prior_strength,
                    )
                    horse_top3_rate[row_i] = _smoothed_rate(
                        sum(e.is_top3 for e in recent),
                        count,
                        cfg.default_top3_prior,
                        cfg.prior_strength,
                    )
                    gallop_obs = [e.galloped for e in recent if e.galloped is not None]
                    if gallop_obs:
                        horse_gallop_rate[row_i] = _smoothed_rate(
                            sum(gallop_obs),
                            len(gallop_obs),
                            cfg.default_gallop_prior,
                            cfg.prior_strength,
                        )
                    horse_dq_rate[row_i] = _smoothed_rate(
                        sum(e.disqualified for e in recent),
                        count,
                        cfg.default_dq_prior,
                        cfg.prior_strength,
                    )
                    horse_avg_km[row_i] = _mean_or_nan([e.km_time for e in recent])
                    horse_avg_rel_km[row_i] = _mean_or_nan([e.rel_km_time for e in recent])
                    avg_fin = sum(e.finish_pct for e in recent) / count
                    horse_avg_finish[row_i] = avg_fin
                    if count >= 3:
                        recent2 = 0.5 * (recent[-2].finish_pct + recent[-1].finish_pct)
                        horse_recent_finish_trend[row_i] = recent2 - avg_fin
                    cur_auto = bool(is_auto[row_i])
                    cur_bucket = _distance_bucket(race_distances[row_i], cfg)
                    cond_starts = [
                        e for e in hist if e.is_auto == cur_auto and e.dist_bucket == cur_bucket
                    ]
                    if cond_starts:
                        horse_cond_win_rate[row_i] = _smoothed_rate(
                            sum(e.is_winner for e in cond_starts),
                            len(cond_starts),
                            horse_win_rate[row_i],
                            cfg.cond_prior_strength,
                        )
                        horse_cond_top3_rate[row_i] = _smoothed_rate(
                            sum(e.is_top3 for e in cond_starts),
                            len(cond_starts),
                            horse_top3_rate[row_i],
                            cfg.cond_prior_strength,
                        )
                    else:
                        horse_cond_win_rate[row_i] = horse_win_rate[row_i]
                        horse_cond_top3_rate[row_i] = horse_top3_rate[row_i]
                    cur_log_prize = log_first_prizes[row_i]
                    if cur_log_prize is not None and cur_log_prize == cur_log_prize:
                        prior_prizes = [
                            e.log_first_prize
                            for e in recent
                            if e.log_first_prize is not None
                            and e.log_first_prize == e.log_first_prize
                        ]
                        if prior_prizes:
                            class_change_log_prize[row_i] = cur_log_prize - (
                                sum(prior_prizes) / len(prior_prizes)
                            )
                    horse_avg_log_implied[row_i] = _mean_or_nan([e.log_implied for e in recent])
                    horse_resid[row_i] = sum(e.market_resid for e in recent) / (
                        count + cfg.prior_strength
                    )
                    last = recent[-1]
                    days_since_last[row_i] = float((current_day - last.race_date).days)
                    if last.galloped == 1:
                        galloped_last_race[row_i] = 1.0
                    dkey = driver_keys[row_i]
                    if dkey is not None and last.driver_key is not None and dkey != last.driver_key:
                        driver_changed[row_i] = 1.0
                    cur_delo = driver_elos[row_i]
                    if (
                        cur_delo is not None
                        and cur_delo == cur_delo
                        and last.driver_elo is not None
                        and last.driver_elo == last.driver_elo
                    ):
                        driver_elo_delta[row_i] = cur_delo - last.driver_elo
                    tkey = trainer_keys[row_i]
                    if (
                        tkey is not None
                        and last.trainer_key is not None
                        and tkey != last.trainer_key
                    ):
                        trainer_changed[row_i] = 1.0
                    if last.is_winner == 1:
                        won_last_race[row_i] = 1.0
                    if (
                        count >= 2
                        and last.finish_pct >= 0.75
                        and (sum(e.finish_pct for e in recent[:-1]) / (count - 1)) <= 0.40
                    ):
                        poor_last_race[row_i] = 1.0
                    bf_now = (
                        shoes_reported_list[row_i] is not False
                        and front_shoes[row_i] is False
                        and back_shoes[row_i] is False
                    )
                    prior_bf = [e.barefoot_all for e in hist if e.barefoot_all is not None]
                    if bf_now and prior_bf and not any(prior_bf):
                        first_barefoot_all[row_i] = 1.0
                    valid_conv = [
                        e.conv_km_2140
                        for e in recent
                        if e.conv_km_2140 is not None and e.conv_km_2140 == e.conv_km_2140
                    ]
                    if valid_conv:
                        weights = [cfg.conv_km_recency_weight**j for j in range(len(valid_conv))]
                        wavg = sum(v * w for v, w in zip(valid_conv, weights, strict=True)) / sum(
                            weights
                        )
                        conv_km_time[row_i] = wavg + handicap_penalty_sec[row_i]

            dkey = driver_keys[row_i]
            if hkey is not None and dkey is not None:
                dh_tally = driver_horse_hist.get((dkey, hkey))
                if dh_tally is not None:
                    dh_tally.prune(current_day, cfg.horse_lookback_days)
                    dh_count = len(dh_tally.entries)
                    if dh_count > 0:
                        driver_horse_starts[row_i] = float(dh_count)
                        driver_horse_win_rate[row_i] = _smoothed_rate(
                            dh_tally.wins,
                            dh_count,
                            horse_win_rate[row_i],
                            cfg.driver_horse_prior_strength,
                        )
                    else:
                        driver_horse_win_rate[row_i] = horse_win_rate[row_i]
                else:
                    driver_horse_win_rate[row_i] = horse_win_rate[row_i]

            for entity in ("driver", "trainer"):
                key = person_keys[entity][row_i]
                tally = person_hist[entity].get(key) if key is not None else None
                if tally is None:
                    continue
                tally.prune(current_day, person_lookback[entity])
                count = len(tally.entries)
                if count == 0:
                    continue
                win_out, top3_out, resid_out = person_out[entity]
                win_out[row_i] = _smoothed_rate(
                    tally.wins, count, cfg.default_win_prior, cfg.person_prior_strength
                )
                top3_out[row_i] = _smoothed_rate(
                    tally.top3, count, cfg.default_top3_prior, cfg.person_prior_strength
                )
                resid_out[row_i] = tally.resid / (count + cfg.person_prior_strength)

            tkey = trainer_keys[row_i]
            t_long_win = person_out["trainer"][0][row_i]
            t_long_top3 = person_out["trainer"][1][row_i]
            ts_tally = trainer_short_hist.get(tkey) if tkey is not None else None
            if ts_tally is not None:
                ts_tally.prune(current_day, cfg.trainer_short_lookback_days)
                ts_count = len(ts_tally.entries)
                if ts_count > 0:
                    trainer_short_win_rate[row_i] = _smoothed_rate(
                        ts_tally.wins, ts_count, t_long_win, cfg.trainer_short_prior_strength
                    )
                    trainer_short_top3_rate[row_i] = _smoothed_rate(
                        ts_tally.top3, ts_count, t_long_top3, cfg.trainer_short_prior_strength
                    )
                else:
                    trainer_short_win_rate[row_i] = t_long_win
                    trainer_short_top3_rate[row_i] = t_long_top3
            else:
                trainer_short_win_rate[row_i] = t_long_win
                trainer_short_top3_rate[row_i] = t_long_top3

            post = posts[row_i]
            if post is not None:
                auto_flag = bool(is_auto[row_i])
                post_int = int(post)
                stats = post_hist.get((auto_flag, post_int))
                global_p_win = cfg.default_win_prior
                global_p_resid = 0.0
                if stats is not None:
                    global_p_win = _smoothed_rate(
                        stats[1], stats[0], cfg.default_win_prior, cfg.post_prior_strength
                    )
                    global_p_resid = stats[2] / (stats[0] + cfg.post_prior_strength)
                    post_win_rate[row_i] = global_p_win
                    post_resid[row_i] = global_p_resid
                tid = track_ids[row_i]
                tp_stats = (
                    track_post_hist.get((int(tid), auto_flag, post_int))
                    if tid is not None
                    else None
                )
                if tp_stats is not None:
                    track_post_win_rate[row_i] = _smoothed_rate(
                        tp_stats[1], tp_stats[0], global_p_win, cfg.track_post_prior_strength
                    )
                    track_post_resid[row_i] = (
                        tp_stats[2] + cfg.track_post_prior_strength * global_p_resid
                    ) / (tp_stats[0] + cfg.track_post_prior_strength)
                else:
                    track_post_win_rate[row_i] = global_p_win
                    track_post_resid[row_i] = global_p_resid

        # Pass 2: record completed non-scratched results from current_day for future days only.
        for row_i in range(idx, day_end):
            if not active[row_i] or is_winners[row_i] is None:
                continue
            won = 1 if bool(is_winners[row_i]) else 0
            place_val = places[row_i]
            top3 = 1 if (place_val is not None and 1 <= int(place_val) <= 3) else 0
            prob = implied[row_i]
            resid = float(won - prob) if prob is not None else 0.0

            hkey = horse_keys[row_i]
            if hkey is not None:
                finish = finish_orders[row_i]
                field = n_actives[row_i] or 1
                finish_pct = (
                    min(1.0, (int(finish) - 1) / max(field - 1, 1))
                    if finish is not None and 1 <= int(finish) <= _MAX_VALID_FINISH_ORDER
                    else 1.0
                )
                km_val = km_times[row_i]
                galloped_now = bool(gallopeds[row_i])
                # Exclude galloped starts from converted speed averages to avoid distorted times.
                conv_2140 = (
                    km_val
                    + distance_to_2140_offset(distances[row_i])
                    + (0.0 if is_auto[row_i] else VOLTE_TO_AUTO_SECONDS)
                    if km_val is not None and not galloped_now
                    else None
                )
                bf_reported = (
                    shoes_reported_list[row_i] is not False
                    and front_shoes[row_i] is not None
                    and back_shoes[row_i] is not None
                )
                country = track_countries[row_i]
                # ATG only reports galloped flags for SE and NO (null country allowed for tests).
                gallop_reported = country is None or str(country).upper() in ("SE", "NO")
                cur_log_prize = log_first_prizes[row_i]
                horse_hist[hkey].append(
                    _HorseStart(
                        race_date=current_day,
                        is_winner=won,
                        is_top3=top3,
                        galloped=(1 if galloped_now else 0) if gallop_reported else None,
                        disqualified=1 if bool(disqualifieds[row_i]) else 0,
                        km_time=km_val,
                        conv_km_2140=conv_2140,
                        rel_km_time=rel_km_times[row_i],
                        finish_pct=finish_pct,
                        log_implied=float(np.log(max(prob, 1e-6))) if prob is not None else None,
                        market_resid=resid,
                        driver_key=driver_keys[row_i],
                        driver_elo=driver_elos[row_i],
                        trainer_key=trainer_keys[row_i],
                        barefoot_all=(
                            (front_shoes[row_i] is False and back_shoes[row_i] is False)
                            if bf_reported
                            else None
                        ),
                        is_auto=bool(is_auto[row_i]),
                        dist_bucket=_distance_bucket(race_distances[row_i], cfg),
                        log_first_prize=(
                            cur_log_prize
                            if cur_log_prize is not None and cur_log_prize == cur_log_prize
                            else None
                        ),
                    )
                )
                dkey = driver_keys[row_i]
                if dkey is not None:
                    driver_horse_hist[(dkey, hkey)].add(current_day, won, top3, resid)
            for entity in ("driver", "trainer"):
                key = person_keys[entity][row_i]
                if key is not None:
                    person_hist[entity][key].add(current_day, won, top3, resid)
            tkey = trainer_keys[row_i]
            if tkey is not None:
                trainer_short_hist[tkey].add(current_day, won, top3, resid)
            post = posts[row_i]
            if post is not None:
                auto_flag = bool(is_auto[row_i])
                post_int = int(post)
                stats = post_hist[(auto_flag, post_int)]
                stats[0] += 1.0
                stats[1] += won
                stats[2] += resid
                tid = track_ids[row_i]
                if tid is not None:
                    tp_stats = track_post_hist[(int(tid), auto_flag, post_int)]
                    tp_stats[0] += 1.0
                    tp_stats[1] += won
                    tp_stats[2] += resid

        idx = day_end

    def nullable(name: str, values: np.ndarray) -> pl.Series:
        return pl.Series(name, values).fill_nan(None)

    with_hist = indexed.with_columns(
        pl.Series("feat_horse_prior_starts", horse_prior_starts),
        pl.Series("feat_horse_win_rate", horse_win_rate),
        pl.Series("feat_horse_top3_rate", horse_top3_rate),
        pl.Series("feat_horse_gallop_rate", horse_gallop_rate),
        pl.Series("feat_horse_dq_rate", horse_dq_rate),
        pl.Series("feat_galloped_last_race", galloped_last_race),
        nullable("feat_horse_avg_km_time", horse_avg_km),
        nullable("feat_horse_avg_rel_km_time", horse_avg_rel_km),
        nullable("feat_horse_avg_finish_pct", horse_avg_finish),
        nullable("feat_horse_recent_finish_trend", horse_recent_finish_trend),
        pl.Series("feat_horse_cond_win_rate", horse_cond_win_rate),
        pl.Series("feat_horse_cond_top3_rate", horse_cond_top3_rate),
        nullable("feat_class_change_log_prize", class_change_log_prize),
        nullable("feat_horse_avg_log_implied", horse_avg_log_implied),
        pl.Series("feat_horse_market_resid", horse_resid),
        nullable("feat_days_since_last_race", days_since_last),
        pl.Series("feat_driver_changed", driver_changed),
        nullable("feat_driver_elo_delta", driver_elo_delta),
        pl.Series("feat_driver_horse_starts", driver_horse_starts),
        pl.Series("feat_driver_horse_win_rate", driver_horse_win_rate),
        pl.Series("feat_driver_win_rate", person_out["driver"][0]),
        pl.Series("feat_driver_top3_rate", person_out["driver"][1]),
        pl.Series("feat_driver_market_resid", person_out["driver"][2]),
        pl.Series("feat_trainer_win_rate", person_out["trainer"][0]),
        pl.Series("feat_trainer_top3_rate", person_out["trainer"][1]),
        pl.Series("feat_trainer_market_resid", person_out["trainer"][2]),
        pl.Series("feat_trainer_short_win_rate", trainer_short_win_rate),
        pl.Series("feat_trainer_short_top3_rate", trainer_short_top3_rate),
        pl.Series("feat_post_win_rate", post_win_rate),
        pl.Series("feat_post_market_resid", post_resid),
        pl.Series("feat_track_post_win_rate", track_post_win_rate),
        pl.Series("feat_track_post_market_resid", track_post_resid),
        nullable("feat_conv_km_time", conv_km_time),
        nullable("feat_conv_record_time", conv_record_time),
        pl.Series("feat_handicap_penalty_sec", handicap_penalty_sec),
        pl.Series("feat_first_barefoot_all", first_barefoot_all),
        pl.Series("feat_trainer_changed", trainer_changed),
        pl.Series("feat_won_last_race", won_last_race),
        pl.Series("feat_poor_last_race", poor_last_race),
    )
    return with_hist.sort("_orig_idx").drop(["_orig_idx", "_km", "_rel_km", "_n_active"])


def _add_relative_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add each ``RELATIVE_BASES`` feature minus its race mean over active starters."""
    return df.with_columns(
        [
            (pl.col(name) - pl.col(name).filter(pl.col("_active")).mean().over("race_id")).alias(
                f"{name}_rel"
            )
            for name in RELATIVE_BASES
        ]
    )


def _mean_or_nan(values: list[float | None]) -> float:
    valid = [v for v in values if v is not None and v == v]
    return sum(valid) / len(valid) if valid else float("nan")


def _smoothed_rate(successes: float, total: float, prior: float, strength: float) -> float:
    return (successes + strength * prior) / (total + strength)
