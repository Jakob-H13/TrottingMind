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
from src.models.benter import BenterRankingModel
from src.models.calibration import SegmentedTemperatureCalibrator
from src.models.fundamental import FundamentalRankingModel
from src.models.metrics import RankingMetrics, evaluate_predictions
from src.models.registry import (
    BASELINE_MODEL_NAMES,
    ML_MODEL_NAMES,
    MODEL_NAMES,
    PRE_DEADLINE_MODEL_NAMES,
    create_ranking_model,
    create_ranking_models,
)
from src.models.submodels import (
    SUBMODEL_FEATURES,
    AuxiliarySubmodelSuite,
    ExpectedSpeedSubmodel,
    GallopRiskSubmodel,
)

__all__ = [
    "BASELINE_MODEL_NAMES",
    "ML_MODEL_NAMES",
    "MODEL_NAMES",
    "PRE_DEADLINE_MODEL_NAMES",
    "SUBMODEL_FEATURES",
    "AuxiliarySubmodelSuite",
    "BacktestResult",
    "BenterRankingModel",
    "BetDistributionBaseline",
    "ChronologicalSplit",
    "ExpectedSpeedSubmodel",
    "FundamentalRankingModel",
    "GallopRiskSubmodel",
    "MarketOddsBaseline",
    "RaceRankingModel",
    "RankingMetrics",
    "SegmentedTemperatureCalibrator",
    "SplitConfig",
    "UniformBaseline",
    "chronological_split",
    "compare_models",
    "create_ranking_model",
    "create_ranking_models",
    "evaluate_predictions",
    "normalize_race_probabilities",
    "run_backtest",
]
