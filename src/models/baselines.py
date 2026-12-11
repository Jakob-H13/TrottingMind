"""Market and statistical baseline models for trotting race ranking."""

from __future__ import annotations

import polars as pl

from src.models.base import normalize_race_probabilities


class UniformBaseline:
    """Sanity-check baseline assigning equal win probability to all active starters."""

    name: str = "uniform"

    def fit(self, train_starts: pl.DataFrame) -> UniformBaseline:
        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        scored = starts.with_columns(pl.lit(1.0, dtype=pl.Float64()).alias("_raw_score"))
        return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")


class MarketOddsBaseline:
    """Baseline deriving implied win probabilities from win odds (``1 / odds``).

    Normalizing ``1 / odds`` within each race removes the bookmaker overround.
    """

    def __init__(self, *, odds_col: str = "win_odds", name: str = "market_odds") -> None:
        self.odds_col = odds_col
        self.name = name

    def fit(self, train_starts: pl.DataFrame) -> MarketOddsBaseline:
        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        implied = (
            pl.when(pl.col(self.odds_col).is_finite() & (pl.col(self.odds_col) > 0.0))
            .then(1.0 / pl.col(self.odds_col).cast(pl.Float64))
            .otherwise(0.0)
        )
        scored = starts.with_columns(implied.alias("_raw_score"))
        return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")


class BetDistributionBaseline:
    """Baseline using pool bet distribution (``bet_distribution_pct``).

    When a race has no marking-bet distribution (e.g. non-pool trotting races),
    optionally falls back to ``1 / win_odds`` before uniform.
    """

    def __init__(
        self,
        *,
        distribution_col: str = "bet_distribution_pct",
        fallback_odds_col: str | None = "win_odds",
        name: str = "bet_distribution",
    ) -> None:
        self.distribution_col = distribution_col
        self.fallback_odds_col = fallback_odds_col
        self.name = name

    def fit(self, train_starts: pl.DataFrame) -> BetDistributionBaseline:
        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        dist_score = (
            pl.when(
                pl.col(self.distribution_col).is_finite() & (pl.col(self.distribution_col) > 0.0)
            )
            .then(pl.col(self.distribution_col).cast(pl.Float64))
            .otherwise(0.0)
        )

        if self.fallback_odds_col is None:
            scored = starts.with_columns(dist_score.alias("_raw_score"))
            return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")

        odds_score = (
            pl.when(
                pl.col(self.fallback_odds_col).is_finite() & (pl.col(self.fallback_odds_col) > 0.0)
            )
            .then(1.0 / pl.col(self.fallback_odds_col).cast(pl.Float64))
            .otherwise(0.0)
        )
        scored = (
            starts.with_columns(
                dist_score.alias("_dist_score"),
                odds_score.alias("_odds_score"),
            )
            .with_columns(pl.col("_dist_score").sum().over("race_id").alias("_dist_sum"))
            .with_columns(
                pl.when(pl.col("_dist_sum") > 0.0)
                .then(pl.col("_dist_score"))
                .otherwise(pl.col("_odds_score"))
                .alias("_raw_score")
            )
            .drop(["_dist_score", "_odds_score", "_dist_sum"])
        )
        return normalize_race_probabilities(scored, "_raw_score").drop("_raw_score")
