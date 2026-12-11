# TrottingMind

Trotting race winner prediction, race ranking, and optimal multi-race betting system construction.

## Setup

```powershell
uv sync
```

## Common Commands

- **Run CLI**: `uv run trottingmind --help`
- **Test**: `uv run pytest`
- **Lint / Format**: `uv run ruff check .` / `uv run ruff format .`
- **Type check**: `uv run pyright`
- **Rebuild Parquet from the raw cache** (after schema changes, no API calls):
  `uv run trottingmind ingest rebuild`
- **Ranking backtest**:
  `uv run trottingmind backtest --train-end 2026-09-30 --eval-end 2026-12-10 --include-ml`
- **System backtest**:
  `uv run trottingmind system-backtest --game-type V64 --max-stake 500 --train-end 2026-09-30 --eval-end 2026-12-10 --include-ml`

## Models and Market Information

The ML pipeline follows a two-stage Benter architecture built on dynamic Glicko-style
strength ratings (horse, driver, trainer) and out-of-fold auxiliary outcome submodels
(gallop risk, expected clean speed, and top-3 finish probability), followed by segmented
softmax temperature calibration:

- `benter`: combines the pure fundamental model (`market="none"`) with the pre-deadline
  marking-bet distribution (*streckfördelning*) via a chronological out-of-fold
  conditional logit. Use this for upcoming pool games.
- `fundamental`: pure trotting-signal GBDT trained with per-race softmax loss and zero
  market/odds input.

## System Strategies

- `multi_coupon` (default): up to `--max-coupons` disjoint rectangular coupons that follow
  the most probable rows; never worse than a single coupon for the same stake.
- `exact`: the optimal single rectangular coupon.
- `greedy`: fast single-coupon baseline.
