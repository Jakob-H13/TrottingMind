"""Chronological data splitting and leakage-free backtesting framework."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from src.models.base import RaceRankingModel
from src.models.metrics import RankingMetrics, evaluate_predictions


@dataclass(frozen=True)
class SplitConfig:
    """Chronological split boundaries with optional configurable lookback window.

    - ``train``: ``(train_end_date - lookback_days) < race_date <= train_end_date``
      (or all dates ``<= train_end_date`` when ``lookback_days`` is ``None``).
    - ``validation``: ``train_end_date < race_date <= val_end_date``.
    - ``test``: ``race_date > val_end_date`` (up to ``test_end_date`` if provided).
    """

    train_end_date: date
    val_end_date: date
    test_end_date: date | None = None
    lookback_days: int | None = None


@dataclass(frozen=True)
class ChronologicalSplit:
    """Disjoint chronological train/validation/test DataFrames."""

    train: pl.DataFrame
    validation: pl.DataFrame
    test: pl.DataFrame


@dataclass(frozen=True)
class BacktestResult:
    """Evaluation output from running a single model on a chronological split."""

    model_name: str
    overall_metrics: RankingMetrics
    metrics_by_game_type: dict[str, RankingMetrics]
    predictions: pl.DataFrame


def chronological_split(starts: pl.DataFrame, config: SplitConfig) -> ChronologicalSplit:
    """Split ``starts`` strictly by ``race_date`` with zero temporal overlap."""
    if config.val_end_date < config.train_end_date:
        raise ValueError("val_end_date must be on or after train_end_date")
    if config.test_end_date is not None and config.test_end_date < config.val_end_date:
        raise ValueError("test_end_date must be on or after val_end_date")
    if config.lookback_days is not None and config.lookback_days <= 0:
        raise ValueError("lookback_days must be a positive integer")

    race_date_expr = pl.col("race_date").str.to_date("%Y-%m-%d")

    train_cond = race_date_expr <= config.train_end_date
    if config.lookback_days is not None:
        train_start = config.train_end_date - timedelta(days=config.lookback_days)
        train_cond = train_cond & (race_date_expr > train_start)

    val_cond = (race_date_expr > config.train_end_date) & (race_date_expr <= config.val_end_date)

    test_cond = race_date_expr > config.val_end_date
    if config.test_end_date is not None:
        test_cond = test_cond & (race_date_expr <= config.test_end_date)

    return ChronologicalSplit(
        train=starts.filter(train_cond),
        validation=starts.filter(val_cond),
        test=starts.filter(test_cond),
    )


def run_backtest(
    model: RaceRankingModel,
    train_starts: pl.DataFrame,
    eval_starts: pl.DataFrame,
    *,
    top_k: Sequence[int] = (1, 3, 5),
) -> BacktestResult:
    """Fit ``model`` on ``train_starts`` and evaluate on strictly later ``eval_starts``."""
    _assert_no_temporal_leakage(train_starts, eval_starts)

    fitted = model.fit(train_starts)
    predictions = fitted.predict_proba(eval_starts)

    overall = evaluate_predictions(predictions, model_name=model.name, top_k=top_k)

    by_game_type: dict[str, RankingMetrics] = {}
    if predictions.height > 0 and "game_type" in predictions.columns:
        game_types = sorted(
            gt
            for gt in predictions["game_type"].drop_nulls().unique().to_list()
            if isinstance(gt, str)
        )
        for gt in game_types:
            subset = predictions.filter(pl.col("game_type") == gt)
            metrics = evaluate_predictions(subset, model_name=model.name, top_k=top_k)
            if metrics.num_races > 0:
                by_game_type[gt] = metrics

    return BacktestResult(
        model_name=model.name,
        overall_metrics=overall,
        metrics_by_game_type=by_game_type,
        predictions=predictions,
    )


def compare_models(
    models: Sequence[RaceRankingModel],
    train_starts: pl.DataFrame,
    eval_starts: pl.DataFrame,
    *,
    top_k: Sequence[int] = (1, 3, 5),
) -> list[BacktestResult]:
    """Evaluate multiple models fairly on the exact same chronological split."""
    return [run_backtest(model, train_starts, eval_starts, top_k=top_k) for model in models]


def _assert_no_temporal_leakage(train_starts: pl.DataFrame, eval_starts: pl.DataFrame) -> None:
    if train_starts.height == 0 or eval_starts.height == 0:
        return
    max_train_date = train_starts["race_date"].max()
    min_eval_date = eval_starts["race_date"].min()
    if (
        isinstance(max_train_date, str)
        and isinstance(min_eval_date, str)
        and max_train_date >= min_eval_date
    ):
        raise ValueError(
            f"Temporal leakage detected: max train race_date ({max_train_date}) "
            f">= min eval race_date ({min_eval_date})"
        )
