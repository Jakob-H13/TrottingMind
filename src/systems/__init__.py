"""Multi-race betting system optimization."""

from src.systems.config import GAME_TYPE_CONFIGS, GameTypeConfig, get_game_type_config
from src.systems.evaluate import (
    GameSystemOutcome,
    OptimizationStrategy,
    SystemBacktestMetrics,
    backtest_system_builder,
    evaluate_system_on_game,
    extract_winners_by_race,
)
from src.systems.optimizer import (
    optimize_system_exact,
    optimize_system_for_target_prob,
    optimize_system_greedy,
)
from src.systems.types import (
    BettingSystem,
    HorseCandidate,
    LegDistribution,
    LegSelection,
    attach_race_order_metadata,
    legs_from_predictions,
)

__all__ = [
    "GAME_TYPE_CONFIGS",
    "BettingSystem",
    "GameSystemOutcome",
    "GameTypeConfig",
    "HorseCandidate",
    "LegDistribution",
    "LegSelection",
    "OptimizationStrategy",
    "SystemBacktestMetrics",
    "attach_race_order_metadata",
    "backtest_system_builder",
    "evaluate_system_on_game",
    "extract_winners_by_race",
    "get_game_type_config",
    "legs_from_predictions",
    "optimize_system_exact",
    "optimize_system_for_target_prob",
    "optimize_system_greedy",
]
