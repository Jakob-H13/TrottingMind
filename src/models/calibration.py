"""Segmented softmax temperature calibration for trotting race probabilities.

System builders multiply predicted win probabilities across all legs of a pool game,
so small per-race calibration errors compound across legs. Fitting a separate softmax
temperature per race segment (start method x field-size bucket), shrunk toward the
global temperature, keeps probabilities well calibrated across different race shapes
without overfitting small segments.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from src.models.race_softmax import RaceSegments, fit_softmax_temperature

_MIN_SEGMENT_RACES = 15
_DEFAULT_BOUNDS: tuple[float, float] = (0.25, 4.0)


def segment_keys(starts: pl.DataFrame) -> np.ndarray:
    """Assign each row a segment key combining start method and field-size bucket."""
    if starts.height == 0:
        return np.empty(0, dtype=np.int64)

    if "feat_is_auto_start" in starts.columns:
        is_auto = (starts["feat_is_auto_start"].fill_null(0.0) > 0.5).to_numpy()
    elif "start_method" in starts.columns:
        is_auto = (starts["start_method"] == "auto").fill_null(False).to_numpy()
    else:
        is_auto = np.zeros(starts.height, dtype=bool)

    if "feat_field_size" in starts.columns:
        field_size = starts["feat_field_size"].fill_null(10.0).to_numpy().astype(np.float64)
    else:
        counts = (
            starts.select(
                (~pl.col("scratched").fill_null(False))
                .cast(pl.Float64)
                .sum()
                .over("race_id")
                .alias("_fs")
            )["_fs"]
            .to_numpy()
            .astype(np.float64)
        )
        field_size = counts

    # Field-size buckets: 0 = small (<=9), 1 = medium (10-12), 2 = large (>=13).
    size_bucket = np.where(field_size <= 9.0, 0, np.where(field_size <= 12.0, 1, 2))
    return (is_auto.astype(np.int64) * 3 + size_bucket).astype(np.int64)


class SegmentedTemperatureCalibrator:
    """Empirical-Bayes segmented temperature scaler for per-race softmax logits."""

    def __init__(
        self,
        *,
        shrinkage_races: float = 120.0,
        bounds: tuple[float, float] = _DEFAULT_BOUNDS,
    ) -> None:
        self.shrinkage_races = shrinkage_races
        self.bounds = bounds
        self.global_temperature_: float = 1.0
        self.segment_temperatures_: dict[int, float] = {}

    def fit(
        self,
        starts: pl.DataFrame,
        logits: np.ndarray,
        targets: np.ndarray,
    ) -> SegmentedTemperatureCalibrator:
        """Fit global and shrunk per-segment temperatures on completed races."""
        self.global_temperature_ = 1.0
        self.segment_temperatures_ = {}
        if starts.height == 0:
            return self

        segments = RaceSegments.from_sorted_race_ids(starts["race_id"])
        if segments.num_races == 0:
            return self

        self.global_temperature_ = fit_softmax_temperature(
            segments, logits, targets, bounds=self.bounds
        )
        keys = segment_keys(starts)
        race_keys = keys[segments.starts]

        for seg_id in np.unique(race_keys):
            seg_int = int(seg_id)
            mask = keys == seg_int
            sub_starts = starts.filter(pl.Series(mask))
            sub_segments = RaceSegments.from_sorted_race_ids(sub_starts["race_id"])
            if sub_segments.num_races < _MIN_SEGMENT_RACES:
                self.segment_temperatures_[seg_int] = self.global_temperature_
                continue
            raw_temp = fit_softmax_temperature(
                sub_segments, logits[mask], targets[mask], bounds=self.bounds
            )
            n_r = float(sub_segments.num_races)
            shrunk = (n_r * raw_temp + self.shrinkage_races * self.global_temperature_) / (
                n_r + self.shrinkage_races
            )
            self.segment_temperatures_[seg_int] = float(shrunk)

        return self

    def apply(self, starts: pl.DataFrame, logits: np.ndarray) -> np.ndarray:
        """Scale ``logits`` by each row's fitted segment temperature."""
        if starts.height == 0:
            return logits
        keys = segment_keys(starts)
        temps = np.array(
            [self.segment_temperatures_.get(int(k), self.global_temperature_) for k in keys],
            dtype=np.float64,
        )
        return logits / np.maximum(temps, 1e-6)
