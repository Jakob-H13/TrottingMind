"""Conditional logit (Plackett-Luce) model for race winner prediction."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize

from src.features.pipeline import MarketInfo, feature_columns
from src.models.race_softmax import (
    RaceSegments,
    chronological_holdout,
    completed_training_starts,
    fit_softmax_temperature,
    probabilities_from_logits,
    race_centered_matrix,
    uniform_probabilities,
)

_MIN_CALIBRATION_RACES = 20


class ConditionalLogitModel:
    """McFadden conditional logit model with L2 regularization and temperature calibration.

    Models per-race win probabilities via softmax over linear utilities:
    ``P(i wins race r) = exp((w · x_{r,i}) / T) / sum_j exp((w · x_{r,j}) / T)``.

    Features are centered within each race, so only differences between starters
    matter and a missing value means "average for this race". ``market`` selects how
    much crowd information the default feature set uses.

    Maximum likelihood on the race softmax already yields calibrated probabilities, and
    backtests showed no gain from a holdout temperature, so calibration is opt-in.
    """

    def __init__(
        self,
        *,
        feature_cols: Sequence[str] | None = None,
        market: MarketInfo = "bet_distribution",
        l2_reg: float = 0.005,
        calibrate: bool = False,
        calibration_val_fraction: float = 0.2,
        name: str = "conditional_logit",
    ) -> None:
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.market: MarketInfo = market
        self.l2_reg = l2_reg
        self.calibrate = calibrate
        self.calibration_val_fraction = calibration_val_fraction
        self.name = name
        self.feature_cols_: tuple[str, ...] = ()
        self.weights_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.temperature_: float = 1.0

    def fit(self, train_starts: pl.DataFrame) -> ConditionalLogitModel:
        """Fit conditional logit weights on completed non-scratched training races."""
        self.feature_cols_ = self._resolve_feature_cols(train_starts)
        self.temperature_ = 1.0
        self.weights_ = None
        self.scales_ = None
        if not self.feature_cols_:
            return self

        completed = completed_training_starts(train_starts)
        if completed.height == 0:
            return self

        if self.calibrate:
            self.temperature_ = self._fit_temperature(completed)
        self.weights_, self.scales_ = self._fit_weights(completed)
        return self

    def utilities(self, starts: pl.DataFrame) -> np.ndarray:
        """Return uncalibrated linear utilities ``w · x`` (zeros before fitting)."""
        if self.weights_ is None or self.scales_ is None or starts.height == 0:
            return np.zeros(starts.height, dtype=np.float64)
        return self._utilities(starts, self.weights_, self.scales_)

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict per-race normalized win probabilities and ranks."""
        if starts.height == 0 or self.weights_ is None:
            return uniform_probabilities(starts)
        logits = self.utilities(starts) / max(self.temperature_, 1e-6)
        return probabilities_from_logits(starts, logits)

    def _utilities(
        self, starts: pl.DataFrame, weights: np.ndarray, scales: np.ndarray
    ) -> np.ndarray:
        return (race_centered_matrix(starts, self.feature_cols_) / scales) @ weights

    def _fit_temperature(self, completed: pl.DataFrame) -> float:
        """Estimate softmax temperature on a chronological holdout slice of ``completed``."""
        split = chronological_holdout(
            completed, self.calibration_val_fraction, min_races=_MIN_CALIBRATION_RACES
        )
        if split is None:
            return 1.0
        inner_train, inner_val = split
        weights, scales = self._fit_weights(inner_train)
        segments = RaceSegments.from_sorted_race_ids(inner_val["race_id"])
        targets = segments.winner_targets(inner_val["is_winner"].to_numpy())
        return fit_softmax_temperature(
            segments, self._utilities(inner_val, weights, scales), targets
        )

    def _fit_weights(self, completed: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x_centered = race_centered_matrix(completed, self.feature_cols_)
        stds = np.std(x_centered, axis=0)
        scales = np.where(stds > 1e-8, stds, 1.0)
        x_scaled = x_centered / scales

        segments = RaceSegments.from_sorted_race_ids(completed["race_id"])
        targets = segments.winner_targets(completed["is_winner"].to_numpy())
        num_races = float(segments.num_races)
        l2 = self.l2_reg

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            probs = segments.softmax(x_scaled @ w)
            loss = -float(np.sum(targets * np.log(np.clip(probs, 1e-15, 1.0)))) / num_races
            grad = x_scaled.T @ (probs - targets) / num_races
            return loss + 0.5 * l2 * float(np.dot(w, w)), grad + l2 * w

        result = minimize(
            loss_and_grad,
            x0=np.zeros(x_scaled.shape[1], dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
        )
        return result.x.astype(np.float64), scales

    def _resolve_feature_cols(self, df: pl.DataFrame) -> tuple[str, ...]:
        # Race-relative copies are redundant here: every feature is centered per race.
        candidates = self._requested_features or feature_columns(
            self.market, include_relative=False
        )
        return tuple(col for col in candidates if col in df.columns)
