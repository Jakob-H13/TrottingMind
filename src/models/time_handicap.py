"""Rule-based distance- and handicap-converted time model for trotting races."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from src.features.pipeline import (
    VOLTE_TO_AUTO_SECONDS,
    distance_to_2140_offset,
)
from src.models.race_softmax import (
    RaceSegments,
    completed_training_starts,
    fit_softmax_temperature,
    probabilities_from_logits,
    uniform_probabilities,
)


@dataclass(frozen=True)
class TimeModelConfig:
    """Configurable time deductions (negative = faster/better) and penalties (positive).

    All adjustments are expressed in seconds per kilometer so they combine directly
    with each starter's distance- and handicap-converted kilometer time.
    """

    # Base time blending: weight on recent converted km-time vs converted career record.
    recent_time_weight: float = 0.70
    # Most career wins in the field (e.g. -0.5 to -1.0 s).
    most_wins_deduction: float = -0.70
    # Post position adjustments.
    auto_prime_post_deduction: float = -0.40  # posts 4-5 behind the gate
    auto_back_row_penalty: float = 0.25  # posts >= 9 behind the gate
    volte_prime_post_deduction: float = -0.40  # posts 1 & 6 in volte start
    # Shoe adjustments.
    first_barefoot_all_deduction: float = -0.50
    barefoot_all_deduction: float = -0.25
    barefoot_back_deduction: float = -0.15
    # Form, trainer, and layoff adjustments.
    poor_last_race_deduction: float = -0.20
    layoff_days: float = 45.0
    layoff_penalty: float = 0.35
    trainer_change_deduction: float = -0.30
    won_last_race_deduction: float = -0.25
    # Start points (per z-score above race mean, clipped to [-2, 2]).
    start_points_deduction_per_std: float = -0.20
    # Estimated lead favorite (spetsfavorit) based on post, driver, and bet distribution.
    lead_favorite_deduction: float = -0.35
    # Heavy/winter track penalty for barefoot or gallop-prone starters.
    heavy_track_penalty: float = 0.20
    # Overqualified mares competing against stallions/geldings without extra handicap.
    overqualified_mare_deduction: float = -0.25
    # High gallop risk penalty.
    high_gallop_threshold: float = 0.30
    high_gallop_penalty: float = 0.30
    # Default softmax temperature when fit() has not seen completed races.
    default_temperature: float = 1.50


class TimeHandicapModel:
    """Classic Swedish trotting time-handicapping model implementing ``RaceRankingModel``.

    Starts from each horse's distance-, start-method-, and handicap-converted kilometer
    time (using 1640 = 2140 - 1.5, 2640 = 2140 + 1.0, 3140 = 2640 + 0.5, and 0.9 / 0.7
    / 0.6 / 0.5 s per 20m handicap), then applies domain deductions and penalties.

    ``fit()`` calibrates a single softmax temperature on historical races so predicted
    probabilities are well-calibrated for system construction without changing the
    time-based ranking order.
    """

    def __init__(
        self,
        *,
        config: TimeModelConfig | None = None,
        name: str = "time_handicap",
    ) -> None:
        self.config = config or TimeModelConfig()
        self.name = name
        self.temperature_: float = self.config.default_temperature

    def fit(self, train_starts: pl.DataFrame) -> TimeHandicapModel:
        """Calibrate softmax temperature on completed non-scratched training races."""
        self.temperature_ = self.config.default_temperature
        completed = completed_training_starts(train_starts)
        if completed.height == 0:
            return self

        adj_times = self.adjusted_times(completed)
        segments = RaceSegments.from_sorted_race_ids(completed["race_id"])
        targets = segments.winner_targets(completed["is_winner"].to_numpy())
        self.temperature_ = fit_softmax_temperature(
            segments, -adj_times, targets, bounds=(0.1, 10.0)
        )
        return self

    def adjusted_times(self, starts: pl.DataFrame) -> np.ndarray:
        """Return each starter's adjusted km-time (in seconds, lower is better)."""
        if starts.height == 0:
            return np.zeros(0, dtype=np.float64)
        return _compute_adjusted_times(starts, self.config).to_numpy().astype(np.float64)

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race probabilities, ranks, and ``adjusted_km_time``."""
        if starts.height == 0:
            return uniform_probabilities(starts).with_columns(
                pl.lit(None, dtype=pl.Float64()).alias("adjusted_km_time")
            )

        adj_series = _compute_adjusted_times(starts, self.config)
        logits = -adj_series.to_numpy().astype(np.float64) / max(self.temperature_, 1e-6)
        predicted = probabilities_from_logits(starts, logits)
        return predicted.with_columns(adj_series.round(2).alias("adjusted_km_time"))


def _col_or_null(df: pl.DataFrame, name: str, dtype: pl.DataType) -> pl.Expr:
    return pl.col(name).cast(dtype) if name in df.columns else pl.lit(None, dtype=dtype)


def _compute_adjusted_times(starts: pl.DataFrame, cfg: TimeModelConfig) -> pl.Series:
    """Compute adjusted kilometer time projected to each race's distance and start method."""
    is_active = ~pl.col("scratched").fill_null(False)
    is_auto = _col_or_null(starts, "feat_is_auto_start", pl.Float64()).fill_null(0.0) == 1.0
    post = _col_or_null(starts, "post_position", pl.Int64())

    # Convert 2140m-auto baseline back to today's race distance & start method for readability.
    recent_2140 = _col_or_null(starts, "feat_conv_km_time", pl.Float64())
    record_2140 = _col_or_null(starts, "feat_conv_record_time", pl.Float64())

    w = cfg.recent_time_weight
    blended_2140 = (
        pl.when(recent_2140.is_not_null() & record_2140.is_not_null())
        .then(w * recent_2140 + (1.0 - w) * record_2140)
        .otherwise(pl.coalesce(recent_2140, record_2140))
    )

    life_wins = _col_or_null(starts, "horse_life_wins", pl.Int64()).fill_null(0)
    barefoot_front = _col_or_null(starts, "feat_barefoot_front", pl.Float64()).fill_null(0.0) == 1.0
    barefoot_back = _col_or_null(starts, "feat_barefoot_back", pl.Float64()).fill_null(0.0) == 1.0
    barefoot_all = barefoot_front & barefoot_back
    first_bf_all = (
        _col_or_null(starts, "feat_first_barefoot_all", pl.Float64()).fill_null(0.0) == 1.0
    )
    poor_last = _col_or_null(starts, "feat_poor_last_race", pl.Float64()).fill_null(0.0) == 1.0
    days_since = _col_or_null(starts, "feat_days_since_last_race", pl.Float64())
    trainer_changed = (
        _col_or_null(starts, "feat_trainer_changed", pl.Float64()).fill_null(0.0) == 1.0
    )
    won_last = _col_or_null(starts, "feat_won_last_race", pl.Float64()).fill_null(0.0) == 1.0
    log_sp = _col_or_null(starts, "feat_log_start_points", pl.Float64())
    driver_wr = _col_or_null(starts, "feat_driver_stat_win_rate", pl.Float64()).fill_null(0.08)
    bet_dist = _col_or_null(starts, "bet_distribution_pct", pl.Float64()).fill_null(0.0)
    track_cond = _col_or_null(starts, "track_condition", pl.String()).fill_null("")
    is_mare = _col_or_null(starts, "feat_is_mare", pl.Float64()).fill_null(0.0) == 1.0
    money_z = _col_or_null(starts, "feat_horse_money_zscore", pl.Float64()).fill_null(0.0)
    handicap_m = _col_or_null(starts, "feat_distance_handicap", pl.Float64()).fill_null(0.0)
    gallop_rate = _col_or_null(starts, "feat_horse_gallop_rate", pl.Float64()).fill_null(0.15)

    # Race-level distance/method offset converts 2140m-auto time into today's distance.
    dist_vals = (
        starts["feat_race_distance"].cast(pl.Float64).fill_null(2140.0).to_list()
        if "feat_race_distance" in starts.columns
        else [2140.0] * starts.height
    )
    auto_vals = (
        (starts["feat_is_auto_start"].fill_null(0.0) == 1.0).to_list()
        if "feat_is_auto_start" in starts.columns
        else [True] * starts.height
    )
    to_race_offset = np.array(
        [
            -distance_to_2140_offset(d) - (0.0 if a else VOLTE_TO_AUTO_SECONDS)
            for d, a in zip(dist_vals, auto_vals, strict=True)
        ],
        dtype=np.float64,
    )

    # Lead-favorite (spetsfavorit) score: front-row post + driver skill + crowd support.
    front_post_bonus = (
        pl.when(is_auto & post.is_in([1, 2, 3, 4, 5]))
        .then(1.0 + 0.15 * (post == 4).cast(pl.Float64) + 0.15 * (post == 5).cast(pl.Float64))
        .when((~is_auto) & (handicap_m == 0.0) & post.is_in([1, 2, 3, 6]))
        .then(1.0 + 0.15 * post.is_in([1, 6]).cast(pl.Float64))
        .otherwise(0.0)
    )
    lead_score = (
        pl.when(is_active & (front_post_bonus > 0.0))
        .then(front_post_bonus + 2.0 * driver_wr + 0.02 * bet_dist)
        .otherwise(-1.0)
    )

    is_heavy_track = track_cond.is_in(["dead", "winter"])

    frame = (
        starts.select(
            pl.col("race_id"),
            is_active.alias("_active"),
            blended_2140.alias("_base_2140"),
            pl.Series("_to_race", to_race_offset),
            life_wins.alias("_life_wins"),
            is_auto.alias("_is_auto"),
            post.alias("_post"),
            barefoot_all.alias("_bf_all"),
            barefoot_back.alias("_bf_back"),
            first_bf_all.alias("_first_bf_all"),
            poor_last.alias("_poor_last"),
            days_since.alias("_days"),
            trainer_changed.alias("_trainer_chg"),
            won_last.alias("_won_last"),
            log_sp.alias("_log_sp"),
            lead_score.alias("_lead_score"),
            is_heavy_track.alias("_heavy_track"),
            is_mare.alias("_is_mare"),
            money_z.alias("_money_z"),
            handicap_m.alias("_handicap_m"),
            gallop_rate.alias("_gallop"),
        )
        .with_columns(
            pl.col("_base_2140").filter(pl.col("_active")).median().over("race_id").alias("_med"),
            pl.col("_life_wins").filter(pl.col("_active")).max().over("race_id").alias("_max_wins"),
            pl.col("_log_sp").filter(pl.col("_active")).mean().over("race_id").alias("_sp_mean"),
            pl.col("_log_sp").filter(pl.col("_active")).std().over("race_id").alias("_sp_std"),
            pl.col("_lead_score").max().over("race_id").alias("_max_lead"),
            # Open race if at least one active starter is not a mare.
            (~pl.col("_is_mare")).filter(pl.col("_active")).any().over("race_id").alias("_open"),
        )
        .with_columns(
            (
                pl.coalesce(pl.col("_base_2140"), pl.col("_med"), pl.lit(75.0)) + pl.col("_to_race")
            ).alias("_base_time"),
            pl.when((pl.col("_max_wins") > 0) & (pl.col("_life_wins") == pl.col("_max_wins")))
            .then(cfg.most_wins_deduction)
            .otherwise(0.0)
            .alias("_adj_wins"),
            pl.when(pl.col("_is_auto") & pl.col("_post").is_in([4, 5]))
            .then(cfg.auto_prime_post_deduction)
            .when(pl.col("_is_auto") & (pl.col("_post") >= 9))
            .then(cfg.auto_back_row_penalty)
            .when((~pl.col("_is_auto")) & pl.col("_post").is_in([1, 6]))
            .then(cfg.volte_prime_post_deduction)
            .otherwise(0.0)
            .alias("_adj_post"),
            pl.when(pl.col("_first_bf_all"))
            .then(cfg.first_barefoot_all_deduction)
            .when(pl.col("_bf_all"))
            .then(cfg.barefoot_all_deduction)
            .when(pl.col("_bf_back"))
            .then(cfg.barefoot_back_deduction)
            .otherwise(0.0)
            .alias("_adj_shoes"),
            pl.when(pl.col("_poor_last"))
            .then(cfg.poor_last_race_deduction)
            .otherwise(0.0)
            .alias("_adj_poor_last"),
            pl.when(pl.col("_days") >= cfg.layoff_days)
            .then(cfg.layoff_penalty)
            .otherwise(0.0)
            .alias("_adj_layoff"),
            pl.when(pl.col("_trainer_chg"))
            .then(cfg.trainer_change_deduction)
            .otherwise(0.0)
            .alias("_adj_trainer"),
            pl.when(pl.col("_won_last"))
            .then(cfg.won_last_race_deduction)
            .otherwise(0.0)
            .alias("_adj_won_last"),
            pl.when(pl.col("_sp_std").is_finite() & (pl.col("_sp_std") > 1e-8))
            .then(
                ((pl.col("_log_sp") - pl.col("_sp_mean")) / pl.col("_sp_std"))
                .clip(-2.0, 2.0)
                .fill_null(0.0)
                * cfg.start_points_deduction_per_std
            )
            .otherwise(0.0)
            .alias("_adj_sp"),
            pl.when((pl.col("_max_lead") > 0.0) & (pl.col("_lead_score") == pl.col("_max_lead")))
            .then(cfg.lead_favorite_deduction)
            .otherwise(0.0)
            .alias("_adj_lead"),
            pl.when(
                pl.col("_heavy_track")
                & (pl.col("_bf_all") | (pl.col("_gallop") >= cfg.high_gallop_threshold))
            )
            .then(cfg.heavy_track_penalty)
            .otherwise(0.0)
            .alias("_adj_track"),
            pl.when(
                pl.col("_is_mare")
                & pl.col("_open").fill_null(False)
                & (pl.col("_handicap_m") == 0.0)
                & (pl.col("_money_z") > 0.5)
            )
            .then(cfg.overqualified_mare_deduction)
            .otherwise(0.0)
            .alias("_adj_mare"),
            pl.when(pl.col("_gallop") >= cfg.high_gallop_threshold)
            .then(cfg.high_gallop_penalty)
            .otherwise(0.0)
            .alias("_adj_gallop"),
        )
        .select(
            (
                pl.col("_base_time")
                + pl.col("_adj_wins")
                + pl.col("_adj_post")
                + pl.col("_adj_shoes")
                + pl.col("_adj_poor_last")
                + pl.col("_adj_layoff")
                + pl.col("_adj_trainer")
                + pl.col("_adj_won_last")
                + pl.col("_adj_sp")
                + pl.col("_adj_lead")
                + pl.col("_adj_track")
                + pl.col("_adj_mare")
                + pl.col("_adj_gallop")
            ).alias("adjusted_km_time")
        )
    )
    return frame["adjusted_km_time"]
