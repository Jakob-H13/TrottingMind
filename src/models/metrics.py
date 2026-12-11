"""Ranking and probability calibration metrics for trotting race predictions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl


@dataclass(frozen=True)
class RankingMetrics:
    """Summary evaluation metrics for race winner ranking and probability quality."""

    model_name: str
    num_races: int
    num_starts: int
    mean_winner_rank: float
    median_winner_rank: float
    top_k_hit_rates: dict[int, float]
    race_log_loss: float
    brier_score: float
    expected_calibration_error: float


def evaluate_predictions(
    predictions: pl.DataFrame,
    *,
    model_name: str,
    top_k: Sequence[int] = (1, 3, 5),
    eps: float = 1e-15,
    n_calibration_bins: int = 10,
) -> RankingMetrics:
    """Compute ranking and probability metrics over races with a recorded winner.

    Scratched starters and races without a recorded active winner are excluded
    so metrics remain comparable across datasets with incomplete results.
    """
    active = predictions.filter(
        ~pl.col("scratched").fill_null(False)
        & pl.col("is_winner").is_not_null()
        & pl.col("predicted_prob").is_not_null()
        & pl.col("predicted_rank").is_not_null()
    )

    valid_race_ids = (
        active.group_by("race_id")
        .agg(pl.col("is_winner").any().alias("_has_winner"))
        .filter(pl.col("_has_winner"))
        .select("race_id")
    )
    evaluated = active.join(valid_race_ids, on="race_id", how="inner")

    num_races = valid_race_ids.height
    num_starts = evaluated.height
    if num_races == 0 or num_starts == 0:
        return RankingMetrics(
            model_name=model_name,
            num_races=0,
            num_starts=0,
            mean_winner_rank=float("nan"),
            median_winner_rank=float("nan"),
            top_k_hit_rates={k: float("nan") for k in top_k},
            race_log_loss=float("nan"),
            brier_score=float("nan"),
            expected_calibration_error=float("nan"),
        )

    # For dead heats (multiple winners in one race), take the best rank and sum winner probs.
    race_winner_summary = (
        evaluated.filter(pl.col("is_winner"))
        .group_by("race_id")
        .agg(
            pl.col("predicted_rank").min().alias("winner_rank"),
            pl.col("predicted_prob").sum().alias("winner_prob"),
        )
    )

    winner_ranks = race_winner_summary["winner_rank"].to_numpy().astype(np.float64)
    winner_probs = np.clip(
        race_winner_summary["winner_prob"].to_numpy().astype(np.float64),
        eps,
        1.0,
    )

    top_k_hit_rates = {int(k): float(np.mean(winner_ranks <= k)) for k in top_k}
    race_log_loss = float(-np.mean(np.log(winner_probs)))

    probs = evaluated["predicted_prob"].to_numpy().astype(np.float64)
    outcomes = evaluated["is_winner"].to_numpy().astype(np.float64)
    brier_score = float(np.mean((probs - outcomes) ** 2))
    ece = _expected_calibration_error(probs, outcomes, n_bins=n_calibration_bins)

    return RankingMetrics(
        model_name=model_name,
        num_races=num_races,
        num_starts=num_starts,
        mean_winner_rank=float(np.mean(winner_ranks)),
        median_winner_rank=float(np.median(winner_ranks)),
        top_k_hit_rates=top_k_hit_rates,
        race_log_loss=race_log_loss,
        brier_score=brier_score,
        expected_calibration_error=ece,
    )


def _expected_calibration_error(
    probs: np.ndarray,
    outcomes: np.ndarray,
    *,
    n_bins: int,
) -> float:
    """Compute weighted Expected Calibration Error across equal-width probability bins."""
    if probs.size == 0 or n_bins <= 0:
        return float("nan")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(probs.size)
    ece = 0.0
    for idx in range(n_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == n_bins - 1:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_prob = float(np.mean(probs[mask]))
        avg_outcome = float(np.mean(outcomes[mask]))
        ece += (count / total) * abs(avg_prob - avg_outcome)
    return float(ece)
