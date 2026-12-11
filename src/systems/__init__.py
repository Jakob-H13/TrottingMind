"""Multi-race betting system optimization."""

from src.systems.builder import (
    DEFAULT_MAX_COUPONS,
    OPTIMIZATION_STRATEGIES,
    OptimizationStrategy,
    build_system,
)
from src.systems.config import GAME_TYPE_CONFIGS, GameTypeConfig, get_game_type_config
from src.systems.constraints import (
    DEFAULT_EV_WEIGHT,
    OBJECTIVE_MODES,
    ObjectiveMode,
    PreparedLeg,
    SystemConstraints,
    candidate_weight,
    default_tier_weights,
    prepare_legs,
)
from src.systems.evaluate import (
    GameSystemOutcome,
    SystemBacktestMetrics,
    backtest_system_builder,
    evaluate_system_on_game,
    extract_winners_by_race,
)
from src.systems.multi_coupon import optimize_system_multi_coupon, top_rows_hit_prob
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
    MultiCouponSystem,
    attach_race_order_metadata,
    legs_from_predictions,
)

__all__ = [
    "DEFAULT_EV_WEIGHT",
    "DEFAULT_MAX_COUPONS",
    "GAME_TYPE_CONFIGS",
    "OBJECTIVE_MODES",
    "OPTIMIZATION_STRATEGIES",
    "BettingSystem",
    "GameSystemOutcome",
    "GameTypeConfig",
    "HorseCandidate",
    "LegDistribution",
    "LegSelection",
    "MultiCouponSystem",
    "ObjectiveMode",
    "OptimizationStrategy",
    "PreparedLeg",
    "SystemBacktestMetrics",
    "SystemConstraints",
    "attach_race_order_metadata",
    "backtest_system_builder",
    "build_system",
    "candidate_weight",
    "default_tier_weights",
    "evaluate_system_on_game",
    "extract_winners_by_race",
    "get_game_type_config",
    "legs_from_predictions",
    "optimize_system_exact",
    "optimize_system_for_target_prob",
    "optimize_system_greedy",
    "optimize_system_multi_coupon",
    "prepare_legs",
    "top_rows_hit_prob",
]
