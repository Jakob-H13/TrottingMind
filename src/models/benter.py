"""Two-stage Benter model combining fundamental trotting probabilities with the market.

Stage 1 trains ``FundamentalRankingModel`` strictly without market data (using dynamic
strength ratings, race-relative features, and OOF auxiliary submodels) and produces
chronological expanding-window out-of-fold ``log(p_fundamental)`` predictions.

Stage 2 fits a low-dimensional conditional logit combining ``log(p_fundamental)`` with
the crowd's ``log(p_market)`` on those OOF predictions, followed by segmented softmax
temperature calibration. Separating fundamental estimation from market blending avoids
tree overfitting to crowd probabilities while preserving any genuine edge over the pool.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from scipy.optimize import minimize

from src.features.pipeline import MarketInfo
from src.models.calibration import SegmentedTemperatureCalibrator
from src.models.fundamental import FundamentalRankingModel
from src.models.race_softmax import (
    RaceSegments,
    completed_training_starts,
    probabilities_from_logits,
    uniform_probabilities,
)
from src.models.submodels import AuxiliarySubmodelSuite

_EPS = 1e-9
_MIN_OOF_RACES = 40


class BenterRankingModel:
    """Two-stage Benter trotting model implementing ``RaceRankingModel``."""

    def __init__(
        self,
        *,
        market: MarketInfo = "bet_distribution",
        feature_cols: Sequence[str] | None = None,
        use_submodels: bool = True,
        n_oof_folds: int = 3,
        l2_reg: float = 1e-3,
        random_state: int = 42,
        n_estimators: int = 400,
        min_child_samples: int = 80,
        calibrate: bool = True,
        name: str = "benter",
    ) -> None:
        if market == "none":
            raise ValueError("Use FundamentalRankingModel directly when market='none'.")
        self.market: MarketInfo = market
        self._requested_features = tuple(feature_cols) if feature_cols is not None else None
        self.use_submodels = use_submodels
        self.n_oof_folds = max(2, n_oof_folds)
        self.l2_reg = l2_reg
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.min_child_samples = min_child_samples
        self.calibrate = calibrate
        self.name = name

        self._fundamental: FundamentalRankingModel | None = None
        # Weights: [w_fundamental, w_bet_dist, w_odds_no_pool_or_closing].
        self.pool_weights_: np.ndarray = np.array([0.35, 0.85], dtype=np.float64)
        self.non_pool_weights_: np.ndarray = np.array([0.35, 0.85], dtype=np.float64)
        self.closing_weights_: np.ndarray = np.array([0.25, 0.25, 0.75], dtype=np.float64)
        self._calibrator = SegmentedTemperatureCalibrator()

    @property
    def temperature_(self) -> float:
        """Global fitted softmax temperature."""
        return self._calibrator.global_temperature_

    def fit(self, train_starts: pl.DataFrame) -> BenterRankingModel:
        """Fit chronological OOF fundamental model, Stage-2 market combiner, and calibrator."""
        self._fundamental = None
        self._calibrator = SegmentedTemperatureCalibrator()
        self.pool_weights_ = np.array([0.35, 0.85], dtype=np.float64)
        self.non_pool_weights_ = np.array([0.35, 0.85], dtype=np.float64)
        self.closing_weights_ = np.array([0.25, 0.25, 0.75], dtype=np.float64)

        completed = completed_training_starts(train_starts)
        if completed.height < 4:
            return self

        # Stage 1a: Precompute strictly chronological OOF submodel predictions once so
        # outer fundamental OOF folds do not redundantly refit submodels inside every fold.
        submodels: AuxiliarySubmodelSuite | None = None
        enriched = completed
        if self.use_submodels:
            # Use one extra fold for inner submodels so outer OOF fold 0 already has
            # non-null submodel predictions in its training slice.
            submodels = AuxiliarySubmodelSuite(
                feature_cols=self._requested_features,
                n_oof_folds=self.n_oof_folds + 1,
                random_state=self.random_state,
            )
            enriched = submodels.fit_transform_oof(completed)

        # Stage 1b: Chronological expanding-window OOF fundamental log-probabilities.
        oof_mask, oof_log_p = self._generate_oof_fundamental(enriched, submodels)

        # Stage 1c: Fit final fundamental model on all completed training races.
        self._fundamental = self._new_fundamental(self.random_state, submodels).fit(enriched)

        # Stage 2: Fit conditional-logit market combination strictly on OOF rows.
        oof_df = completed.filter(pl.Series(oof_mask))
        oof_lp = oof_log_p[oof_mask]
        if oof_df.height >= 4 and oof_df["race_id"].n_unique() >= 5:
            self._fit_market_combiner(oof_df, oof_lp)
            if self.calibrate:
                oof_segments = RaceSegments.from_sorted_race_ids(oof_df["race_id"])
                oof_targets = oof_segments.winner_targets(oof_df["is_winner"].to_numpy())
                oof_combined = self._combine_logits(oof_df, oof_lp)
                self._calibrator.fit(oof_df, oof_combined, oof_targets)

        return self

    def predict_proba(self, starts: pl.DataFrame) -> pl.DataFrame:
        """Predict calibrated per-race win probabilities and ranks."""
        if starts.height == 0 or self._fundamental is None:
            return uniform_probabilities(starts)
        fund_log_p = _log_probabilities(self._fundamental.predict_proba(starts))
        combined = self._combine_logits(starts, fund_log_p)
        if self.calibrate:
            combined = self._calibrator.apply(starts, combined)
        return probabilities_from_logits(starts, combined)

    def _new_fundamental(
        self,
        seed: int,
        submodels: AuxiliarySubmodelSuite | None = None,
    ) -> FundamentalRankingModel:
        return FundamentalRankingModel(
            feature_cols=self._requested_features,
            use_submodels=self.use_submodels,
            precomputed_submodels=submodels,
            random_state=seed,
            n_estimators=self.n_estimators,
            min_child_samples=self.min_child_samples,
            calibrate=True,
            name=f"{self.name}_fundamental",
        )

    def _generate_oof_fundamental(
        self,
        completed: pl.DataFrame,
        submodels: AuxiliarySubmodelSuite | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = completed.height
        oof_mask = np.zeros(n, dtype=bool)
        oof_log_p = np.zeros(n, dtype=np.float64)

        if "race_date" not in completed.columns or completed["race_id"].n_unique() < _MIN_OOF_RACES:
            return oof_mask, oof_log_p

        dates = sorted(completed["race_date"].drop_nulls().unique().to_list())
        n_splits = self.n_oof_folds + 1
        if len(dates) < n_splits * 2:
            # Fall back to a single 60/40 chronological holdout on smaller datasets.
            split_idx = max(1, int(len(dates) * 0.6))
            boundaries = [dates[split_idx - 1]]
        else:
            boundaries = [dates[int(len(dates) * k / n_splits) - 1] for k in range(1, n_splits)]

        race_dates_col = completed["race_date"].to_numpy()
        for fold_idx, cutoff in enumerate(boundaries):
            next_cutoff = boundaries[fold_idx + 1] if fold_idx + 1 < len(boundaries) else None
            tr_mask = race_dates_col <= cutoff
            if next_cutoff is not None:
                va_mask = (race_dates_col > cutoff) & (race_dates_col <= next_cutoff)
            else:
                va_mask = race_dates_col > cutoff

            if not np.any(tr_mask) or not np.any(va_mask):
                continue

            fold_train = completed.filter(pl.Series(tr_mask))
            fold_val = completed.filter(pl.Series(va_mask))
            if fold_train["race_id"].n_unique() < 10:
                continue

            model = self._new_fundamental(self.random_state + fold_idx, submodels).fit(fold_train)
            oof_log_p[va_mask] = _log_probabilities(model.predict_proba(fold_val))
            oof_mask[va_mask] = True

        return oof_mask, oof_log_p

    def _fit_market_combiner(self, oof_df: pl.DataFrame, oof_fund_lp: np.ndarray) -> None:
        has_bet_dist = _has_bet_dist_mask(oof_df)

        if self.market == "all":
            bet_lp = _market_log_prob(oof_df, "feat_log_bet_dist_prob")
            odds_lp = _market_log_prob(oof_df, "feat_log_implied_prob")
            # On pool races, fit 3-weight combiner (fundamental, bet_dist, closing_odds).
            if np.any(has_bet_dist):
                sub_df = oof_df.filter(pl.Series(has_bet_dist))
                if sub_df["race_id"].n_unique() >= 10:
                    x = np.column_stack(
                        [oof_fund_lp[has_bet_dist], bet_lp[has_bet_dist], odds_lp[has_bet_dist]]
                    )
                    self.closing_weights_ = _fit_benter_weights(
                        sub_df, x, l2_reg=self.l2_reg, init=self.closing_weights_
                    )
            # On non-pool races, fit 2-weight combiner (fundamental, closing_odds).
            no_pool = ~has_bet_dist
            if np.any(no_pool):
                sub_df = oof_df.filter(pl.Series(no_pool))
                if sub_df["race_id"].n_unique() >= 10:
                    x = np.column_stack([oof_fund_lp[no_pool], odds_lp[no_pool]])
                    self.non_pool_weights_ = _fit_benter_weights(
                        sub_df, x, l2_reg=self.l2_reg, init=self.non_pool_weights_
                    )
            return

        # Pre-deadline mode (market == "bet_distribution"):
        # Pool races combine ONLY fundamental + bet_distribution (never win_odds!).
        if np.any(has_bet_dist):
            sub_df = oof_df.filter(pl.Series(has_bet_dist))
            if sub_df["race_id"].n_unique() >= 10:
                bet_lp = _market_log_prob(sub_df, "feat_log_bet_dist_prob")
                x = np.column_stack([oof_fund_lp[has_bet_dist], bet_lp])
                self.pool_weights_ = _fit_benter_weights(
                    sub_df, x, l2_reg=self.l2_reg, init=self.pool_weights_
                )

        # Non-pool races (no bet_distribution_pct) combine fundamental + non-pool odds if available.
        no_pool = ~has_bet_dist
        if np.any(no_pool):
            sub_df = oof_df.filter(pl.Series(no_pool))
            if sub_df["race_id"].n_unique() >= 10:
                odds_lp = _market_log_prob(sub_df, "feat_log_odds_prob_no_pool")
                x = np.column_stack([oof_fund_lp[no_pool], odds_lp])
                self.non_pool_weights_ = _fit_benter_weights(
                    sub_df, x, l2_reg=self.l2_reg, init=self.non_pool_weights_
                )

    def _combine_logits(self, starts: pl.DataFrame, fund_lp: np.ndarray) -> np.ndarray:
        has_bet_dist = _has_bet_dist_mask(starts)
        out = fund_lp.copy()

        if self.market == "all":
            bet_lp = _market_log_prob(starts, "feat_log_bet_dist_prob")
            odds_lp = _market_log_prob(starts, "feat_log_implied_prob")
            if np.any(has_bet_dist):
                w = self.closing_weights_
                out[has_bet_dist] = (
                    w[0] * fund_lp[has_bet_dist]
                    + w[1] * bet_lp[has_bet_dist]
                    + w[2] * odds_lp[has_bet_dist]
                )
            no_pool = ~has_bet_dist
            if np.any(no_pool):
                w = self.non_pool_weights_
                out[no_pool] = w[0] * fund_lp[no_pool] + w[1] * odds_lp[no_pool]
            return out

        # Pre-deadline mode: pool races NEVER read win_odds.
        if np.any(has_bet_dist):
            bet_lp = _market_log_prob(starts, "feat_log_bet_dist_prob")
            w = self.pool_weights_
            out[has_bet_dist] = w[0] * fund_lp[has_bet_dist] + w[1] * bet_lp[has_bet_dist]

        no_pool = ~has_bet_dist
        if np.any(no_pool):
            has_no_pool_odds = (
                _has_valid_column_mask(starts, "feat_log_odds_prob_no_pool") & no_pool
            )
            if np.any(has_no_pool_odds):
                odds_lp = _market_log_prob(starts, "feat_log_odds_prob_no_pool")
                w = self.non_pool_weights_
                out[has_no_pool_odds] = (
                    w[0] * fund_lp[has_no_pool_odds] + w[1] * odds_lp[has_no_pool_odds]
                )
        return out


def _log_probabilities(pred_df: pl.DataFrame) -> np.ndarray:
    probs = pred_df["predicted_prob"].fill_null(0.0).to_numpy().astype(np.float64)
    return np.log(np.clip(probs, _EPS, 1.0))


def _has_bet_dist_mask(starts: pl.DataFrame) -> np.ndarray:
    if "feat_has_bet_dist" in starts.columns:
        return (starts["feat_has_bet_dist"].fill_null(0.0) > 0.5).to_numpy()
    if "feat_log_bet_dist_prob" in starts.columns:
        return (
            starts.select(
                pl.col("feat_log_bet_dist_prob").is_finite().any().over("race_id").alias("_m")
            )["_m"]
            .fill_null(False)
            .to_numpy()
        )
    return np.zeros(starts.height, dtype=bool)


def _has_valid_column_mask(starts: pl.DataFrame, col: str) -> np.ndarray:
    if col not in starts.columns:
        return np.zeros(starts.height, dtype=bool)
    return (
        starts.select(pl.col(col).is_finite().any().over("race_id").alias("_m"))["_m"]
        .fill_null(False)
        .to_numpy()
    )


def _market_log_prob(starts: pl.DataFrame, col: str) -> np.ndarray:
    if col not in starts.columns:
        return np.zeros(starts.height, dtype=np.float64)
    active = ~pl.col("scratched").fill_null(False)
    # Center per race so missing values become race-average (0.0 in softmax space).
    centered = starts.select(
        (
            pl.col(col).cast(pl.Float64).fill_nan(None)
            - pl.col(col).cast(pl.Float64).fill_nan(None).filter(active).mean().over("race_id")
        )
        .fill_null(0.0)
        .alias("_v")
    )["_v"].to_numpy()
    return centered.astype(np.float64)


def _fit_benter_weights(
    df: pl.DataFrame,
    x_mat: np.ndarray,
    *,
    l2_reg: float,
    init: np.ndarray,
) -> np.ndarray:
    """Fit non-negative conditional-logit weights minimizing race log-loss."""
    segments = RaceSegments.from_sorted_race_ids(df["race_id"])
    targets = segments.winner_targets(df["is_winner"].to_numpy())
    num_races = float(segments.num_races)

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        probs = segments.softmax(x_mat @ w)
        loss = -float(np.sum(targets * np.log(np.clip(probs, 1e-15, 1.0)))) / num_races
        grad = x_mat.T @ (probs - targets) / num_races
        return loss + 0.5 * l2_reg * float(np.dot(w, w)), grad + l2_reg * w

    bounds = [(0.0, 5.0)] * x_mat.shape[1]
    res = minimize(
        loss_and_grad,
        x0=init.copy(),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
    )
    return res.x.astype(np.float64)
