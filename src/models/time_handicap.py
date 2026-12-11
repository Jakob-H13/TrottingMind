"""Rule-based distance- and handicap-converted time model for trotting races."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize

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

_MIN_LEARN_RACES = 20

_COMPONENT_COLUMNS: tuple[str, ...] = (
    "conv_km_rel",
    "conv_rec_rel",
    "handicap_sec",
    "most_wins",
    "auto_4_5",
    "auto_back",
    "spartrappa_back",
    "volte_1_6",
    "first_bf_all",
    "bf_all",
    "bf_back",
    "heavy_bf",
    "poor_last",
    "layoff",
    "new_trainer",
    "won_last",
    "sp_z",
    "drv_wr",
    "trn_wr",
    "money_z",
    "rec_wr",
    "rec_t3",
    "gallop",
    "is_mare",
    "overqual_mare",
    "age",
    "am_sulky",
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
    auto_back_row_penalty: float = 0.25  # posts >= 9 in regular auto races
    spartrappa_back_row_adjustment: float = 0.0  # posts >= 9 in spårtrappa (richest horses)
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
    """Swedish trotting time-handicapping model implementing ``RaceRankingModel``.

    Starts from each horse's distance-, start-method-, and handicap-converted kilometer
    time (using 1640 = 2140 - 1.5, 2640 = 2140 + 1.0, 3140 = 2640 + 0.5, and 0.9 / 0.7
    / 0.6 / 0.5 s per 20m handicap), then applies domain deductions and penalties.

    With ``learn_weights=True`` (default), ``fit()`` learns the optimal L2-regularized
    second-deductions from historical races (without using odds or bet distribution),
    falling back to the fixed ``TimeModelConfig`` deductions when fewer than 20 training
    races are available.
    """

    def __init__(
        self,
        *,
        config: TimeModelConfig | None = None,
        learn_weights: bool = True,
        l2_reg: float = 0.005,
        name: str = "time_handicap",
    ) -> None:
        self.config = config or TimeModelConfig()
        self.learn_weights = learn_weights
        self.l2_reg = l2_reg
        self.name = name
        self.temperature_: float = self.config.default_temperature
        self._raw_weights: np.ndarray | None = None
        self._time_scale: float = 1.0
        self.learned_deductions_: dict[str, float] = {}

    def fit(self, train_starts: pl.DataFrame) -> TimeHandicapModel:
        """Fit learned time deductions (or calibrate temperature for fixed rules)."""
        self.temperature_ = self.config.default_temperature
        self._raw_weights = None
        self._time_scale = 1.0
        self.learned_deductions_ = {}

        completed = completed_training_starts(train_starts)
        if completed.height == 0:
            return self

        segments = RaceSegments.from_sorted_race_ids(completed["race_id"])
        targets = segments.winner_targets(completed["is_winner"].to_numpy())

        if self.learn_weights and segments.num_races >= _MIN_LEARN_RACES:
            x_mat = _extract_component_matrix(completed, self.config)
            stds = np.std(x_mat, axis=0)
            scales = np.where(stds > 1e-8, stds, 1.0)
            x_scaled = x_mat / scales
            num_races = float(segments.num_races)
            l2 = self.l2_reg

            def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
                probs = segments.softmax(x_scaled @ w)
                loss = -float(np.sum(targets * np.log(np.clip(probs, 1e-15, 1.0)))) / num_races
                grad = x_scaled.T @ (probs - targets) / num_races
                return loss + 0.5 * l2 * float(np.dot(w, w)), grad + l2 * w

            res = minimize(
                loss_and_grad,
                x0=np.zeros(x_scaled.shape[1], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
            )
            raw_w = (res.x / scales).astype(np.float64)
            self._raw_weights = raw_w
            # Convert logit weights to equivalent seconds using the combined base-time slope.
            slope = -(float(raw_w[0]) + float(raw_w[1]))
            self._time_scale = slope if slope > 1e-4 else 1.0
            self.learned_deductions_ = {
                col: round(-float(w) / self._time_scale, 3)
                for col, w in zip(_COMPONENT_COLUMNS, raw_w, strict=True)
            }
            self.temperature_ = 1.0
            return self

        adj_times = _compute_adjusted_times(completed, self.config).to_numpy().astype(np.float64)
        self.temperature_ = fit_softmax_temperature(
            segments, -adj_times, targets, bounds=(0.1, 10.0)
        )
        return self

    def adjusted_times(self, starts: pl.DataFrame) -> np.ndarray:
        """Return each starter's adjusted km-time (in seconds, lower is better)."""
        if starts.height == 0:
            return np.zeros(0, dtype=np.float64)
        if self._raw_weights is not None:
            return _learned_adjusted_times(starts, self.config, self._raw_weights, self._time_scale)
        return _compute_adjusted_times(starts, self.config).to_numpy().astype(np.float64)

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race probabilities, ranks, and ``adjusted_km_time``."""
        if starts.height == 0:
            return uniform_probabilities(starts).with_columns(
                pl.lit(None, dtype=pl.Float64()).alias("adjusted_km_time")
            )

        if self._raw_weights is not None:
            x_mat = _extract_component_matrix(starts, self.config)
            logits = x_mat @ self._raw_weights
            adj_arr = _learned_adjusted_times(
                starts, self.config, self._raw_weights, self._time_scale
            )
            predicted = probabilities_from_logits(starts, logits)
            return predicted.with_columns(
                pl.Series("adjusted_km_time", np.round(adj_arr, 2), dtype=pl.Float64())
            )

        adj_series = _compute_adjusted_times(starts, self.config)
        logits = -adj_series.to_numpy().astype(np.float64) / max(self.temperature_, 1e-6)
        predicted = probabilities_from_logits(starts, logits)
        return predicted.with_columns(adj_series.round(2).alias("adjusted_km_time"))


def _col_or_null(df: pl.DataFrame, name: str, dtype: pl.DataType) -> pl.Expr:
    return pl.col(name).cast(dtype) if name in df.columns else pl.lit(None, dtype=dtype)


def _to_race_offset(starts: pl.DataFrame) -> np.ndarray:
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
    return np.array(
        [
            -distance_to_2140_offset(d) - (0.0 if a else VOLTE_TO_AUTO_SECONDS)
            for d, a in zip(dist_vals, auto_vals, strict=True)
        ],
        dtype=np.float64,
    )


def _extract_component_matrix(starts: pl.DataFrame, cfg: TimeModelConfig) -> np.ndarray:
    """Build the pure non-market time-handicapping feature matrix."""
    is_active = ~pl.col("scratched").fill_null(False)
    is_auto = _col_or_null(starts, "feat_is_auto_start", pl.Float64()).fill_null(0.0) == 1.0
    is_spartrappa = _col_or_null(starts, "feat_is_spartrappa", pl.Float64()).fill_null(0.0) == 1.0
    post = _col_or_null(starts, "post_position", pl.Int64())
    bf_front = _col_or_null(starts, "feat_barefoot_front", pl.Float64()).fill_null(0.0) == 1.0
    bf_back_raw = _col_or_null(starts, "feat_barefoot_back", pl.Float64()).fill_null(0.0) == 1.0
    bf_all = bf_front & bf_back_raw
    bf_back = bf_back_raw & (~bf_all)
    track_cond = _col_or_null(starts, "track_condition", pl.String()).fill_null("")
    heavy = track_cond.is_in(["dead", "winter"])

    frame = (
        starts.select(
            pl.col("race_id"),
            is_active.alias("_act"),
            _col_or_null(starts, "feat_conv_km_time", pl.Float64()).alias("_t_rec"),
            _col_or_null(starts, "feat_conv_record_time", pl.Float64()).alias("_t_car"),
            _col_or_null(starts, "feat_handicap_penalty_sec", pl.Float64())
            .fill_null(0.0)
            .alias("handicap_sec"),
            _col_or_null(starts, "horse_life_wins", pl.Int64()).fill_null(0).alias("_lw"),
            is_auto.alias("_auto"),
            is_spartrappa.alias("_spartrappa"),
            post.alias("_post"),
            (_col_or_null(starts, "feat_first_barefoot_all", pl.Float64()).fill_null(0.0) == 1.0)
            .cast(pl.Float64)
            .alias("first_bf_all"),
            bf_all.cast(pl.Float64).alias("bf_all"),
            bf_back.cast(pl.Float64).alias("bf_back"),
            (heavy & bf_all).cast(pl.Float64).alias("heavy_bf"),
            _col_or_null(starts, "feat_poor_last_race", pl.Float64())
            .fill_null(0.0)
            .alias("poor_last"),
            (_col_or_null(starts, "feat_days_since_last_race", pl.Float64()) >= cfg.layoff_days)
            .fill_null(False)
            .cast(pl.Float64)
            .alias("layoff"),
            _col_or_null(starts, "feat_trainer_changed", pl.Float64())
            .fill_null(0.0)
            .alias("new_trainer"),
            _col_or_null(starts, "feat_won_last_race", pl.Float64())
            .fill_null(0.0)
            .alias("won_last"),
            _col_or_null(starts, "feat_log_start_points", pl.Float64()).alias("_sp"),
            _col_or_null(starts, "feat_driver_stat_win_rate", pl.Float64())
            .fill_null(0.08)
            .alias("drv_wr"),
            _col_or_null(starts, "feat_trainer_stat_win_rate", pl.Float64())
            .fill_null(0.08)
            .alias("trn_wr"),
            _col_or_null(starts, "feat_horse_money_zscore", pl.Float64())
            .fill_null(0.0)
            .alias("money_z"),
            _col_or_null(starts, "feat_recent_win_rate", pl.Float64())
            .fill_null(0.08)
            .alias("rec_wr"),
            _col_or_null(starts, "feat_recent_top3_rate", pl.Float64())
            .fill_null(0.25)
            .alias("rec_t3"),
            _col_or_null(starts, "feat_horse_gallop_rate", pl.Float64())
            .fill_null(0.15)
            .alias("gallop"),
            _col_or_null(starts, "feat_is_mare", pl.Float64()).fill_null(0.0).alias("is_mare"),
            _col_or_null(starts, "feat_horse_age", pl.Float64()).fill_null(5.0).alias("age"),
            _col_or_null(starts, "feat_american_sulky", pl.Float64())
            .fill_null(0.0)
            .alias("am_sulky"),
        )
        .with_columns(
            pl.col("_t_rec").filter(pl.col("_act")).median().over("race_id").alias("_mrec"),
            pl.col("_t_car").filter(pl.col("_act")).median().over("race_id").alias("_mcar"),
            pl.col("_lw").filter(pl.col("_act")).max().over("race_id").alias("_mlw"),
            pl.col("_sp").filter(pl.col("_act")).mean().over("race_id").alias("_spm"),
            pl.col("_sp").filter(pl.col("_act")).std().over("race_id").alias("_sps"),
            (~(pl.col("is_mare") == 1.0))
            .filter(pl.col("_act"))
            .any()
            .over("race_id")
            .alias("_open"),
        )
        .with_columns(
            (pl.col("_t_rec") - pl.col("_mrec"))
            .clip(-5.0, 5.0)
            .fill_null(0.0)
            .alias("conv_km_rel"),
            (pl.col("_t_car") - pl.col("_mcar"))
            .clip(-5.0, 5.0)
            .fill_null(0.0)
            .alias("conv_rec_rel"),
            ((pl.col("_mlw") > 0) & (pl.col("_lw") == pl.col("_mlw")))
            .cast(pl.Float64)
            .alias("most_wins"),
            (pl.col("_auto") & pl.col("_post").is_in([4, 5]))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("auto_4_5"),
            (pl.col("_auto") & (~pl.col("_spartrappa")) & (pl.col("_post") >= 9))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("auto_back"),
            (pl.col("_auto") & pl.col("_spartrappa") & (pl.col("_post") >= 9))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("spartrappa_back"),
            ((~pl.col("_auto")) & pl.col("_post").is_in([1, 6]))
            .fill_null(False)
            .cast(pl.Float64)
            .alias("volte_1_6"),
            pl.when(pl.col("_sps").is_finite() & (pl.col("_sps") > 1e-8))
            .then(((pl.col("_sp") - pl.col("_spm")) / pl.col("_sps")).clip(-2.0, 2.0))
            .otherwise(0.0)
            .fill_null(0.0)
            .alias("sp_z"),
            (
                (pl.col("is_mare") == 1.0)
                & pl.col("_open").fill_null(False)
                & (pl.col("handicap_sec") == 0.0)
                & (pl.col("money_z") > 0.5)
            )
            .cast(pl.Float64)
            .alias("overqual_mare"),
        )
    )
    return (
        frame.select([pl.col(c).fill_nan(0.0).fill_null(0.0) for c in _COMPONENT_COLUMNS])
        .to_numpy()
        .astype(np.float64)
    )


def _learned_adjusted_times(
    starts: pl.DataFrame,
    cfg: TimeModelConfig,
    raw_weights: np.ndarray,
    time_scale: float,
) -> np.ndarray:
    """Project learned utilities back onto each race's median km-time scale (in seconds)."""
    x_mat = _extract_component_matrix(starts, cfg)
    logits = x_mat @ raw_weights
    is_active = ~pl.col("scratched").fill_null(False)
    base_2140 = pl.coalesce(
        _col_or_null(starts, "feat_conv_km_time", pl.Float64()),
        _col_or_null(starts, "feat_conv_record_time", pl.Float64()),
    )
    race_med = (
        starts.select(
            pl.col("race_id"),
            is_active.alias("_act"),
            base_2140.alias("_b"),
            pl.Series("_logit", logits),
            pl.Series("_to_race", _to_race_offset(starts)),
        )
        .with_columns(
            pl.col("_b")
            .filter(pl.col("_act"))
            .median()
            .over("race_id")
            .fill_null(75.0)
            .alias("_med_b"),
            pl.col("_logit")
            .filter(pl.col("_act"))
            .mean()
            .over("race_id")
            .fill_null(0.0)
            .alias("_mean_l"),
        )
        .select(
            (
                pl.col("_med_b")
                + pl.col("_to_race")
                - (pl.col("_logit") - pl.col("_mean_l")) / time_scale
            ).alias("_adj")
        )
    )
    return race_med["_adj"].to_numpy().astype(np.float64)


def _compute_adjusted_times(starts: pl.DataFrame, cfg: TimeModelConfig) -> pl.Series:
    """Compute adjusted kilometer time projected to each race's distance and start method."""
    is_active = ~pl.col("scratched").fill_null(False)
    is_auto = _col_or_null(starts, "feat_is_auto_start", pl.Float64()).fill_null(0.0) == 1.0
    is_spartrappa = _col_or_null(starts, "feat_is_spartrappa", pl.Float64()).fill_null(0.0) == 1.0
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
            is_spartrappa.alias("_is_spartrappa"),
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
            .when(pl.col("_is_auto") & pl.col("_is_spartrappa") & (pl.col("_post") >= 9))
            .then(cfg.spartrappa_back_row_adjustment)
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
