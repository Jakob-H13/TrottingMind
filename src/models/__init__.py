"""Winner prediction, race ranking, calibration, and baselines."""

from src.models.backtest import (
    BacktestResult,
    ChronologicalSplit,
    SplitConfig,
    chronological_split,
    compare_models,
    run_backtest,
)
from src.models.base import RaceRankingModel, normalize_race_probabilities
from src.models.baselines import BetDistributionBaseline, MarketOddsBaseline, UniformBaseline
from src.models.metrics import RankingMetrics, evaluate_predictions

__all__ = [
    "BacktestResult",
    "BetDistributionBaseline",
    "ChronologicalSplit",
    "MarketOddsBaseline",
    "RaceRankingModel",
    "RankingMetrics",
    "SplitConfig",
    "UniformBaseline",
    "chronological_split",
    "compare_models",
    "evaluate_predictions",
    "normalize_race_probabilities",
    "run_backtest",
]
