"""Race-level softmax utilities shared by learned ranking models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize_scalar

from src.models.base import normalize_race_probabilities

_EPS = 1e-15


@dataclass(frozen=True)
class RaceSegments:
    """Row layout of starts sorted so every race occupies one contiguous block."""

    codes: np.ndarray
    starts: np.ndarray

    @property
    def num_races(self) -> int:
        return int(self.starts.size)

    @classmethod
    def from_sorted_race_ids(cls, race_ids: pl.Series) -> RaceSegments:
        """Build segments from race IDs that are already grouped contiguously."""
        codes = race_ids.rle_id().to_numpy().astype(np.int64)
        starts = np.flatnonzero(np.diff(codes, prepend=-1))
        return cls(codes=codes, starts=starts)

    def softmax(self, logits: np.ndarray) -> np.ndarray:
        """Return per-race softmax probabilities for ``logits``."""
        shifted = logits - np.maximum.reduceat(logits, self.starts)[self.codes]
        exp = np.exp(shifted)
        return exp / np.add.reduceat(exp, self.starts)[self.codes]

    def winner_targets(self, is_winner: np.ndarray) -> np.ndarray:
        """Return targets summing to 1 per race, splitting dead heats evenly."""
        winners = is_winner.astype(np.float64)
        per_race = np.add.reduceat(winners, self.starts)[self.codes]
        return np.divide(winners, per_race, out=np.zeros_like(winners), where=per_race > 0)

    def mean_log_loss(self, logits: np.ndarray, targets: np.ndarray) -> float:
        probs = self.softmax(logits)
        return float(-np.sum(targets * np.log(np.clip(probs, _EPS, 1.0))) / self.num_races)


def completed_training_starts(train_starts: pl.DataFrame) -> pl.DataFrame:
    """Return active starters of races with a recorded winner, grouped by race.

    Rows are ordered chronologically with each race contiguous, as ``RaceSegments``
    requires.
    """
    active = train_starts.filter(
        ~pl.col("scratched").fill_null(False) & pl.col("is_winner").is_not_null()
    )
    if active.height == 0:
        return active
    with_winner = active.filter(pl.col("is_winner").any().over("race_id"))
    sort_cols = [c for c in ("race_date", "race_id", "start_number") if c in with_winner.columns]
    return with_winner.sort(sort_cols)


def chronological_holdout(
    starts: pl.DataFrame,
    val_fraction: float,
    *,
    min_races: int,
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """Split off the most recent ``val_fraction`` of race dates for inner validation.

    Returns ``None`` when there is too little history for a meaningful split.
    """
    if "race_date" not in starts.columns or starts.height == 0:
        return None
    dates = sorted(starts["race_date"].drop_nulls().unique().to_list())
    if len(dates) < 2 or starts["race_id"].n_unique() < min_races:
        return None
    split_idx = max(1, min(len(dates) - 1, int(len(dates) * (1.0 - val_fraction))))
    cutoff = dates[split_idx - 1]
    inner_train = starts.filter(pl.col("race_date") <= cutoff)
    inner_val = starts.filter(pl.col("race_date") > cutoff)
    if inner_train.height == 0 or inner_val.height == 0:
        return None
    return inner_train, inner_val


def fit_softmax_temperature(
    segments: RaceSegments,
    logits: np.ndarray,
    targets: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.2, 5.0),
) -> float:
    """Find the temperature ``T`` minimizing race log-loss of ``softmax(logits / T)``."""
    if segments.num_races == 0:
        return 1.0
    result = minimize_scalar(
        lambda temp: segments.mean_log_loss(logits / temp, targets),
        bounds=bounds,
        method="bounded",
    )
    temperature = float(result.x)
    return temperature if np.isfinite(temperature) and temperature > 0 else 1.0


def race_centered_matrix(starts: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    """Return features centered on each race's mean over active starters.

    A softmax over a race only sees differences between its starters, so centering
    loses nothing, and a missing value becomes 0: "average for this race".
    """
    active = ~pl.col("scratched").fill_null(False)
    centered = starts.select(
        [
            (
                pl.col(col).cast(pl.Float64).fill_nan(None)
                - pl.col(col).cast(pl.Float64).fill_nan(None).filter(active).mean().over("race_id")
            )
            .fill_null(0.0)
            .alias(col)
            for col in feature_cols
        ]
    )
    return centered.to_numpy().astype(np.float64)


def raw_matrix(starts: pl.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
    """Return features as floats with missing values as NaN, for tree models."""
    return (
        starts.select([pl.col(col).cast(pl.Float64) for col in feature_cols])
        .to_numpy()
        .astype(np.float64)
    )


def probabilities_from_logits(starts: pl.DataFrame, logits: np.ndarray) -> pl.DataFrame:
    """Attach per-race softmax ``predicted_prob`` and ``predicted_rank`` to ``starts``."""
    scored = (
        starts.with_columns(pl.Series("_logit", logits))
        .with_columns(
            pl.col("_logit")
            .filter(~pl.col("scratched").fill_null(False))
            .max()
            .over("race_id")
            .alias("_max_logit")
        )
        # Clip so scratched starters above the active maximum cannot overflow exp().
        .with_columns(
            (pl.col("_logit") - pl.col("_max_logit"))
            .clip(upper_bound=0.0)
            .exp()
            .alias("_raw_score")
        )
        .drop(["_logit", "_max_logit"])
    )
    return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")


def uniform_probabilities(starts: pl.DataFrame) -> pl.DataFrame:
    """Fallback prediction assigning equal probability to all active starters."""
    scored = starts.with_columns(pl.lit(1.0, dtype=pl.Float64()).alias("_raw_score"))
    return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")
