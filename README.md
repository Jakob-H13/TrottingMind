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

Historical data holds *closing* win odds, but a pool-game system is placed before the
deadline, when the win pools are still too thin to trust. Learned models therefore come in
two variants:

- `lightgbm` / `conditional_logit` use the marking-bet distribution (*streckfördelning*)
  plus race-card, statistics, and form features. Use these for upcoming games.
- `lightgbm_closing_odds` / `conditional_logit_closing_odds` also read closing win odds.
  Use these only for analysis after the fact.

## System Strategies

- `multi_coupon` (default): up to `--max-coupons` disjoint rectangular coupons that follow
  the most probable rows; never worse than a single coupon for the same stake.
- `exact`: the optimal single rectangular coupon.
- `greedy`: fast single-coupon baseline.
