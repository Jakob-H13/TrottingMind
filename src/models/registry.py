"""Named ranking models shared by the CLI and UI."""

from __future__ import annotations

from collections.abc import Callable

from src.models.base import RaceRankingModel
from src.models.baselines import BetDistributionBaseline, MarketOddsBaseline, UniformBaseline
from src.models.benter import BenterRankingModel
from src.models.fundamental import FundamentalRankingModel

# Learned models use only information available before a pool game's deadline.
_FACTORIES: dict[str, Callable[[], RaceRankingModel]] = {
    "benter": lambda: BenterRankingModel(market="bet_distribution", name="benter"),
    "fundamental": lambda: FundamentalRankingModel(name="fundamental"),
    "bet_distribution": BetDistributionBaseline,
    "market_odds": MarketOddsBaseline,
    "uniform": UniformBaseline,
}

MODEL_NAMES: tuple[str, ...] = tuple(_FACTORIES)
BASELINE_MODEL_NAMES: tuple[str, ...] = ("market_odds", "bet_distribution", "uniform")
ML_MODEL_NAMES: frozenset[str] = frozenset(MODEL_NAMES) - frozenset(BASELINE_MODEL_NAMES)
# Models that need no closing win odds, i.e. usable when building a system in advance.
PRE_DEADLINE_MODEL_NAMES: tuple[str, ...] = (
    "benter",
    "fundamental",
    "bet_distribution",
)


def create_ranking_model(name: str) -> RaceRankingModel:
    """Instantiate a fresh, unfitted ranking model by its registered name."""
    try:
        return _FACTORIES[name]()
    except KeyError:
        supported = ", ".join(MODEL_NAMES)
        raise ValueError(f"Unknown model '{name}'. Supported: {supported}") from None


def create_ranking_models(*, include_ml: bool) -> list[RaceRankingModel]:
    """Return the baselines, optionally followed by every learned model."""
    names = [*BASELINE_MODEL_NAMES]
    if include_ml:
        names.extend(name for name in MODEL_NAMES if name in ML_MODEL_NAMES)
    return [create_ranking_model(name) for name in names]
