"""Chronological Glicko-style strength ratings for horses, drivers, and trainers.

All ratings are computed strictly day by day (read before update), so a race on
``race_date`` only ever sees information from completed races with
``prior_race_date < race_date``.

Two complementary rating dimensions are tracked per entity:
1. **Adjusted km-time rating**: Kalman/Glicko state-space rating on kilometer times
   converted to a 2140m autostart equivalent and adjusted for an online
   ``(track_id, track_condition)`` speed variant. Lower values mean faster trotters.
2. **Competitive finish-order rating (Elo/Glicko)**: updated from each starter's
   actual finish score relative to the field's expected score, so beating stronger
   opponents yields a larger rating increase than beating weaker ones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import polars as pl

VOLTE_TO_AUTO_SECONDS = -0.6

RATING_FEATURES: tuple[str, ...] = (
    "feat_horse_time_rating",
    "feat_horse_time_rd",
    "feat_driver_time_rating",
    "feat_trainer_time_rating",
    "feat_horse_elo_rating",
    "feat_horse_elo_rd",
    "feat_driver_elo_rating",
    "feat_trainer_elo_rating",
)

_MIN_KM_TIME_SECONDS = 55.0
_MAX_KM_TIME_SECONDS = 200.0
_MAX_VALID_FINISH_ORDER = 30
_DEFAULT_WARMBLOOD_KM_BASELINE = 75.0
_DEFAULT_COLDBLOOD_KM_BASELINE = 88.0


def distance_to_2140_offset(distance_m: float) -> float:
    """Seconds added to a km-time at ``distance_m`` to convert it to a 2140m equivalent.

    Uses standard Swedish trotting conversions (1640 = 2140 - 1.5, 2640 = 2140 + 1.0,
    3140 = 2640 + 0.5) with piecewise linear interpolation between anchor distances.
    """
    if distance_m <= 1640.0:
        return 1.5
    if distance_m <= 2140.0:
        return 1.5 * (2140.0 - distance_m) / 500.0
    if distance_m <= 2640.0:
        return -1.0 * (distance_m - 2140.0) / 500.0
    if distance_m <= 3140.0:
        return -1.0 - 0.5 * (distance_m - 2640.0) / 500.0
    return -1.5


@dataclass(frozen=True)
class RatingConfig:
    """Hyperparameters for online Glicko-style strength ratings."""

    # Adjusted km-time rating (seconds relative to track/condition baseline; lower = faster).
    time_init_mean: float = 0.0
    horse_time_init_rd: float = 1.6
    person_time_init_rd: float = 0.8
    horse_time_obs_sd: float = 1.3
    person_time_obs_sd: float = 2.5
    horse_time_drift_per_day: float = 0.012
    person_time_drift_per_day: float = 0.003
    time_min_rd: float = 0.25

    # Track/condition speed-variant EWMA smoothing.
    track_variant_alpha: float = 0.05

    # Competitive finish-order Elo/Glicko rating (higher = stronger).
    elo_init_mean: float = 0.0
    horse_elo_init_rd: float = 1.2
    person_elo_init_rd: float = 0.6
    horse_elo_obs_sd: float = 1.0
    person_elo_obs_sd: float = 2.2
    horse_elo_drift_per_day: float = 0.010
    person_elo_drift_per_day: float = 0.0025
    elo_min_rd: float = 0.20


class _GlickoState:
    """Mutable scalar Glicko/Kalman state for one entity."""

    __slots__ = ("last_date", "mean", "rd")

    def __init__(self, mean: float, rd: float, last_date: date | None = None) -> None:
        self.mean = mean
        self.rd = rd
        self.last_date = last_date

    def inflated_rd(self, current_day: date, drift_per_day: float, max_rd: float) -> float:
        if self.last_date is None:
            return self.rd
        days = max(0, (current_day - self.last_date).days)
        if days == 0:
            return self.rd
        return min(max_rd, math.hypot(self.rd, drift_per_day * math.sqrt(days)))

    def update(
        self,
        obs: float,
        obs_var: float,
        current_day: date,
        drift_per_day: float,
        max_rd: float,
        min_rd: float,
    ) -> None:
        prior_rd = self.inflated_rd(current_day, drift_per_day, max_rd)
        prior_var = prior_rd * prior_rd
        gain = prior_var / (prior_var + obs_var)
        self.mean += gain * (obs - self.mean)
        self.rd = max(min_rd, math.sqrt(max(0.0, (1.0 - gain) * prior_var)))
        self.last_date = current_day


def _entity_keys(ids: list[object], names: list[object]) -> list[object]:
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


def add_strength_ratings(
    starts: pl.DataFrame,
    config: RatingConfig | None = None,
) -> pl.DataFrame:
    """Attach strictly leakage-free chronological strength ratings to ``starts``."""
    cfg = config or RatingConfig()
    if starts.height == 0:
        return starts.with_columns(
            [pl.lit(None, dtype=pl.Float64()).alias(col) for col in RATING_FEATURES]
        )

    indexed = starts.with_row_index("_rating_orig_idx").sort(
        ["race_date", "race_id", "start_number"]
    )
    n = indexed.height

    race_dates = [date.fromisoformat(d) for d in indexed["race_date"].to_list()]
    race_ids = indexed["race_id"].to_list()
    active = (~indexed["scratched"].fill_null(False)).to_list()
    horse_keys = _entity_keys(indexed["horse_id"].to_list(), indexed["horse_name"].to_list())
    driver_keys = _entity_keys(indexed["driver_id"].to_list(), indexed["driver_name"].to_list())
    trainer_keys = _entity_keys(indexed["trainer_id"].to_list(), indexed["trainer_name"].to_list())

    is_auto = (
        (indexed["start_method"] == "auto").fill_null(False).to_list()
        if "start_method" in indexed.columns
        else [False] * n
    )
    track_ids = indexed["track_id"].to_list() if "track_id" in indexed.columns else [None] * n
    track_conds = (
        indexed["track_condition"].to_list() if "track_condition" in indexed.columns else [None] * n
    )
    if "feat_is_coldblood" in indexed.columns:
        is_coldbloods = (indexed["feat_is_coldblood"].fill_null(0.0) > 0.5).to_list()
    elif "race_name" in indexed.columns:
        is_coldbloods = (
            indexed["race_name"].fill_null("").str.to_lowercase().str.contains("kallblod").to_list()
        )
    else:
        is_coldbloods = [False] * n
    distances = indexed["distance"].cast(pl.Float64).fill_null(2140.0).to_list()
    km_times = indexed["km_time_seconds"].cast(pl.Float64).to_list()
    gallopeds = indexed["galloped"].fill_null(False).to_list()
    is_winners = indexed["is_winner"].to_list()
    places = indexed["place"].to_list()
    finish_orders = indexed["finish_order"].to_list()

    horse_time_mean = np.full(n, cfg.time_init_mean, dtype=np.float64)
    horse_time_rd = np.full(n, cfg.horse_time_init_rd, dtype=np.float64)
    driver_time_mean = np.full(n, cfg.time_init_mean, dtype=np.float64)
    trainer_time_mean = np.full(n, cfg.time_init_mean, dtype=np.float64)

    horse_elo_mean = np.full(n, cfg.elo_init_mean, dtype=np.float64)
    horse_elo_rd = np.full(n, cfg.horse_elo_init_rd, dtype=np.float64)
    driver_elo_mean = np.full(n, cfg.elo_init_mean, dtype=np.float64)
    trainer_elo_mean = np.full(n, cfg.elo_init_mean, dtype=np.float64)

    horse_time_states: dict[object, _GlickoState] = {}
    driver_time_states: dict[object, _GlickoState] = {}
    trainer_time_states: dict[object, _GlickoState] = {}

    horse_elo_states: dict[object, _GlickoState] = {}
    driver_elo_states: dict[object, _GlickoState] = {}
    trainer_elo_states: dict[object, _GlickoState] = {}

    # Online EWMA baseline of 2140m-auto converted km-time per (track_id, track_condition, breed).
    track_baselines: dict[tuple[object, object, bool], float] = {}
    global_km_baselines: dict[bool, float] = {
        False: _DEFAULT_WARMBLOOD_KM_BASELINE,
        True: _DEFAULT_COLDBLOOD_KM_BASELINE,
    }

    horse_time_obs_var = cfg.horse_time_obs_sd**2
    person_time_obs_var = cfg.person_time_obs_sd**2
    horse_elo_obs_var = cfg.horse_elo_obs_sd**2
    person_elo_obs_var = cfg.person_elo_obs_sd**2

    idx = 0
    while idx < n:
        current_day = race_dates[idx]
        day_end = idx
        while day_end < n and race_dates[day_end] == current_day:
            day_end += 1

        # Pass 1: read pre-race ratings strictly from history prior to current_day.
        for row_i in range(idx, day_end):
            hk = horse_keys[row_i]
            if hk is not None:
                st_t = horse_time_states.get(hk)
                if st_t is not None:
                    horse_time_mean[row_i] = st_t.mean
                    horse_time_rd[row_i] = st_t.inflated_rd(
                        current_day, cfg.horse_time_drift_per_day, cfg.horse_time_init_rd
                    )
                st_e = horse_elo_states.get(hk)
                if st_e is not None:
                    horse_elo_mean[row_i] = st_e.mean
                    horse_elo_rd[row_i] = st_e.inflated_rd(
                        current_day, cfg.horse_elo_drift_per_day, cfg.horse_elo_init_rd
                    )

            dk = driver_keys[row_i]
            if dk is not None:
                st_dt = driver_time_states.get(dk)
                if st_dt is not None:
                    driver_time_mean[row_i] = st_dt.mean
                st_de = driver_elo_states.get(dk)
                if st_de is not None:
                    driver_elo_mean[row_i] = st_de.mean

            tk = trainer_keys[row_i]
            if tk is not None:
                st_tt = trainer_time_states.get(tk)
                if st_tt is not None:
                    trainer_time_mean[row_i] = st_tt.mean
                st_te = trainer_elo_states.get(tk)
                if st_te is not None:
                    trainer_elo_mean[row_i] = st_te.mean

        # Pass 2: update ratings race-by-race after all Pass 1 reads for current_day.
        r_start = idx
        while r_start < day_end:
            rid = race_ids[r_start]
            r_end = r_start + 1
            while r_end < day_end and race_ids[r_end] == rid:
                r_end += 1

            active_rows = [
                row_i
                for row_i in range(r_start, r_end)
                if active[row_i] and is_winners[row_i] is not None
            ]
            if len(active_rows) >= 2:
                # 2a. Adjusted km-time updates (excluding gallopers with distorted times).
                coldblood = bool(is_coldbloods[r_start])
                track_key = (track_ids[r_start], track_conds[r_start], coldblood)
                baseline = track_baselines.get(track_key, global_km_baselines[coldblood])
                conv_times: list[tuple[int, float]] = []
                for row_i in active_rows:
                    km = km_times[row_i]
                    if (
                        km is not None
                        and not gallopeds[row_i]
                        and _MIN_KM_TIME_SECONDS < km < _MAX_KM_TIME_SECONDS
                    ):
                        method_adj = 0.0 if is_auto[row_i] else VOLTE_TO_AUTO_SECONDS
                        conv = km + distance_to_2140_offset(distances[row_i]) + method_adj
                        conv_times.append((row_i, conv))

                if conv_times:
                    # Update entity time ratings vs the pre-race track/condition/breed baseline.
                    for row_i, conv in conv_times:
                        adj_time = conv - baseline
                        hk = horse_keys[row_i]
                        if hk is not None:
                            st = horse_time_states.setdefault(
                                hk, _GlickoState(cfg.time_init_mean, cfg.horse_time_init_rd)
                            )
                            st.update(
                                adj_time,
                                horse_time_obs_var,
                                current_day,
                                cfg.horse_time_drift_per_day,
                                cfg.horse_time_init_rd,
                                cfg.time_min_rd,
                            )
                        dk = driver_keys[row_i]
                        if dk is not None:
                            st = driver_time_states.setdefault(
                                dk, _GlickoState(cfg.time_init_mean, cfg.person_time_init_rd)
                            )
                            st.update(
                                adj_time,
                                person_time_obs_var,
                                current_day,
                                cfg.person_time_drift_per_day,
                                cfg.person_time_init_rd,
                                cfg.time_min_rd,
                            )
                        tk = trainer_keys[row_i]
                        if tk is not None:
                            st = trainer_time_states.setdefault(
                                tk, _GlickoState(cfg.time_init_mean, cfg.person_time_init_rd)
                            )
                            st.update(
                                adj_time,
                                person_time_obs_var,
                                current_day,
                                cfg.person_time_drift_per_day,
                                cfg.person_time_init_rd,
                                cfg.time_min_rd,
                            )

                    # Update track/condition/breed baseline via EWMA.
                    race_med = float(np.median([t for _, t in conv_times]))
                    alpha = cfg.track_variant_alpha
                    track_baselines[track_key] = (1.0 - alpha) * baseline + alpha * race_med
                    global_km_baselines[coldblood] = (1.0 - alpha * 0.2) * global_km_baselines[
                        coldblood
                    ] + (alpha * 0.2) * race_med

                # 2b. Competitive finish-order Elo/Glicko updates.
                # Pairwise Bradley-Terry expected scores average to exactly 0.5 across
                # the field, matching the [0, 1] rank-based actual_score without inflation.
                field_size = len(active_rows)
                pre_ratings = np.array(
                    [horse_elo_mean[row_i] for row_i in active_rows], dtype=np.float64
                )
                diff = np.clip(pre_ratings[:, None] - pre_ratings[None, :], -20.0, 20.0)
                pairwise = 1.0 / (1.0 + np.exp(-diff))
                expected_scores = (np.sum(pairwise, axis=1) - 0.5) / (field_size - 1)
                field_mean_rating = float(np.mean(pre_ratings))

                for pos_idx, row_i in enumerate(active_rows):
                    actual_score = _finish_score(
                        is_winners[row_i], places[row_i], finish_orders[row_i], field_size
                    )
                    expected_score = float(expected_scores[pos_idx])
                    # Target rating: field average + zero-mean performance surprise in logit units.
                    perf_obs = field_mean_rating + 2.5 * (actual_score - expected_score)

                    hk = horse_keys[row_i]
                    if hk is not None:
                        st = horse_elo_states.setdefault(
                            hk, _GlickoState(cfg.elo_init_mean, cfg.horse_elo_init_rd)
                        )
                        st.update(
                            perf_obs,
                            horse_elo_obs_var,
                            current_day,
                            cfg.horse_elo_drift_per_day,
                            cfg.horse_elo_init_rd,
                            cfg.elo_min_rd,
                        )
                    dk = driver_keys[row_i]
                    if dk is not None:
                        st = driver_elo_states.setdefault(
                            dk, _GlickoState(cfg.elo_init_mean, cfg.person_elo_init_rd)
                        )
                        st.update(
                            perf_obs,
                            person_elo_obs_var,
                            current_day,
                            cfg.person_elo_drift_per_day,
                            cfg.person_elo_init_rd,
                            cfg.elo_min_rd,
                        )
                    tk = trainer_keys[row_i]
                    if tk is not None:
                        st = trainer_elo_states.setdefault(
                            tk, _GlickoState(cfg.elo_init_mean, cfg.person_elo_init_rd)
                        )
                        st.update(
                            perf_obs,
                            person_elo_obs_var,
                            current_day,
                            cfg.person_elo_drift_per_day,
                            cfg.person_elo_init_rd,
                            cfg.elo_min_rd,
                        )

            r_start = r_end

        idx = day_end

    return (
        indexed.with_columns(
            pl.Series("feat_horse_time_rating", horse_time_mean),
            pl.Series("feat_horse_time_rd", horse_time_rd),
            pl.Series("feat_driver_time_rating", driver_time_mean),
            pl.Series("feat_trainer_time_rating", trainer_time_mean),
            pl.Series("feat_horse_elo_rating", horse_elo_mean),
            pl.Series("feat_horse_elo_rd", horse_elo_rd),
            pl.Series("feat_driver_elo_rating", driver_elo_mean),
            pl.Series("feat_trainer_elo_rating", trainer_elo_mean),
        )
        .sort("_rating_orig_idx")
        .drop("_rating_orig_idx")
    )


def _finish_score(
    is_winner: object,
    place: object,
    finish_order: object,
    field_size: int,
) -> float:
    """Return a [0, 1] finish performance score (1.0 = winner, 0.0 = last/DNF)."""
    if is_winner is True or place == 1:
        return 1.0
    if isinstance(place, int) and 1 <= place <= field_size:
        pos = place
    elif isinstance(finish_order, int) and 1 <= finish_order <= _MAX_VALID_FINISH_ORDER:
        pos = min(finish_order, field_size)
    else:
        return 0.0
    if field_size <= 1:
        return 0.5
    return max(0.0, 1.0 - (pos - 1) / (field_size - 1))
