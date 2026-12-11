"""Common model interface and probability normalization utilities for race ranking."""

from __future__ import annotations

from typing import Protocol

import polars as pl


class RaceRankingModel(Protocol):
    """Game-type agnostic interface for trotting race winner/ranking models."""

    name: str

    def fit(self, train_starts: pl.DataFrame) -> RaceRankingModel:
        """Fit model parameters on historical starts prior to the evaluation period."""
        ...

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Return ``starts`` augmented with ``predicted_prob`` and ``predicted_rank``.

        Non-scratched starters in each race must have probabilities summing to 1.0.
        Scratched starters receive ``predicted_prob = 0.0`` and ``predicted_rank = None``.
        """
        ...


def normalize_race_probabilities(
    starts: pl.DataFrame,
    raw_score_col: str,
) -> pl.DataFrame:
    """Normalize positive raw scores into per-race probabilities and deterministic ranks.

    Falls back to a uniform distribution across non-scratched starters whenever
    a race has no positive scores. Ties in probability are broken deterministically
    by ``start_number`` ascending.
    """
    if starts.height == 0:
        return starts.with_columns(
            pl.lit(None, dtype=pl.Float64()).alias("predicted_prob"),
            pl.lit(None, dtype=pl.Int64()).alias("predicted_rank"),
        )

    is_active = ~pl.col("scratched").fill_null(False)
    clean_score = (
        pl.when(is_active & pl.col(raw_score_col).is_finite() & (pl.col(raw_score_col) > 0.0))
        .then(pl.col(raw_score_col).cast(pl.Float64))
        .otherwise(0.0)
    )

    with_scores = starts.with_columns(
        is_active.alias("_is_active"),
        clean_score.alias("_clean_score"),
    ).with_columns(
        pl.col("_clean_score").sum().over("race_id").alias("_score_sum"),
        pl.col("_is_active").cast(pl.Int64).sum().over("race_id").alias("_active_count"),
    )

    predicted_prob = (
        pl.when(~pl.col("_is_active"))
        .then(0.0)
        .when(pl.col("_score_sum") > 0.0)
        .then(pl.col("_clean_score") / pl.col("_score_sum"))
        .when(pl.col("_active_count") > 0)
        .then(1.0 / pl.col("_active_count").cast(pl.Float64))
        .otherwise(0.0)
    )

    with_probs = with_scores.with_columns(predicted_prob.alias("predicted_prob"))

    # Assign deterministic 1-based rank among active starters per race
    # (higher predicted_prob first, then lower start_number).
    ranked = (
        with_probs.with_row_index("_row_idx")
        .sort(
            by=["race_id", "_is_active", "predicted_prob", "start_number"],
            descending=[False, True, True, False],
        )
        .with_columns(
            pl.when(pl.col("_is_active"))
            .then(pl.int_range(1, pl.len() + 1).over("race_id").cast(pl.Int64))
            .otherwise(None)
            .alias("predicted_rank")
        )
        .sort("_row_idx")
        .drop(["_row_idx", "_is_active", "_clean_score", "_score_sum", "_active_count"])
    )
    return ranked
