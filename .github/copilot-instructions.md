# Copilot Instructions — TrottingMind

## Project Overview

TrottingMind is a project aimed at building models to predict winners in trotting races (*travlopp*) and construct optimal betting systems.

Core objectives:
1. **Winner prediction & race ranking** — Predict race outcomes and produce a ranking for every race in a betting pool (*spelform*), aiming to rank the actual winner as high as possible.
2. **System construction** — Build multi-race betting systems (*system*) that maximize the chance of getting all races right (*alla rätt*) at the lowest possible stake (*insats*).

## Language Conventions

- **Code & technical writing**: Write all code, identifiers, comments, docstrings, and technical documentation in **English**.
- **UI & user communication**: Use **Swedish** for user-facing UI text and responses to the user.

## Git Workflow & Branching Rules

- **Explicit approval required**: Never run `git commit` or `git push` without explicit user approval.
- `develop` is the **default branch**.
- Both `master` and `develop` are **protected branches**. Never push directly to `master` or `develop`; all changes must go through pull requests.
- Always create new work branches from `develop`.
- Branch names must start with a descriptive prefix followed by **kebab-case** (lowercase words separated by hyphens):
  - `feature/<short-description>` (e.g. `feature/race-ranking-model`)
  - `fix/<short-description>` (e.g. `fix/stake-calculation`)
  - `docs/<short-description>` (e.g. `docs/copilot-instructions`)
  - `refactor/<short-description>` (e.g. `refactor/feature-pipeline`)
- Work branches must **always** be merged into `develop` and **never** directly into `master`.
- Follow the promotion flow strictly: `<work-branch> -> develop -> master`.
- Write commit messages in **English** using the **imperative mood** (e.g. `Add ATG API client`, `Fix stake calculation`).

## Modeling & Domain Guidelines

- **Separate ranking from system construction**: Keep race-level probability/ranking models decoupled from multi-race system optimization logic so each can be evaluated and improved independently.
- **Game-type (*spelform*) design**: Keep the winner/ranking model **game-type agnostic** (train across all trotting races for maximum data, passing game type, class, and purse as features), while making the **system builder configurable per game type** (number of legs, row price, payout structure, e.g. V75, V86, V64, GS75).
- **Prevent data leakage**: Trotting race data is temporal. Always use chronological train/validation/test splits and ensure features only use information available prior to race start.
- **Configurable lookback windows**: Never hardcode history depth or feature lookback windows (e.g. number of past races or days/years); keep them configurable so they can be tuned via backtesting.
- **Baseline & backtesting**: Always evaluate new features, models, and system-construction strategies against a defined baseline using chronological backtesting before adopting changes.
- **Model-agnostic & evidence-driven**: Use a common model interface so simple weighted/statistical baselines (e.g. conditional logit, market odds) and tabular ML models (e.g. LightGBM, CatBoost) are evaluated fairly in the same pipeline; let backtest performance decide what is adopted. Do not use LLMs for numerical race ranking.
- **Reproducibility**: Use explicit random seeds and keep raw data, feature engineering, training, and evaluation steps clearly separated.
- **Evaluation alignment**: Evaluate ranking models on ranking/probability quality (e.g. winner rank, top-k hit rate, log-loss/calibration) and system builders on full-ticket hit rate (*alla rätt*) versus total stake (*insats*).

## Data Source

- **Primary source**: The **ATG API** is the primary data source for race cards, horse/driver history, odds/betting distribution, and race results.
- **Hybrid storage strategy**: Persist **historical races** locally (immutable raw JSON cache + separate structured Parquet/DuckDB or SQLite datasets) for fast, offline, reproducible training and backtesting. Fetch **upcoming races** dynamically from the ATG API (since scratchings, shoe/sulky info, odds, and betting distribution change until post time) and save timestamped pre-race snapshots for leakage-free evaluation.
- **Storage formats**: Use Parquet, DuckDB, or SQLite in data pipelines — never Excel as a data store (`.xlsx` is only for optional human-facing exports).
- **Caching & politeness**: Respect rate limits when ingesting historical data and avoid redundant API calls.

## Project Structure

Planned repository layout (keep responsibilities cleanly separated):

```text
TrottingMind/
├── data/                # Local raw & processed data (gitignored)
├── src/
│   ├── data/            # ATG API client, ingestion, caching, schemas
│   ├── features/        # Leakage-free feature engineering
│   ├── models/          # Winner prediction, ranking, calibration, baselines
│   ├── systems/         # Multi-race betting system optimization
│   └── ui/              # User interface / CLI entry points
└── tests/               # Unit, integration, and leakage/backtest tests
```

## Tech Stack & Commands

- **Language**: Latest Python version supported by core dependencies (currently **Python 3.13+**).
- **Dependencies & Tooling**: Always use modern, up-to-date libraries and tooling — `uv` for dependency/environment management, `ruff` for linting and formatting, `pyright` for type checking, and `pytest` for testing.
- **ML / Data / Optimization**: Tabular ML (e.g. LightGBM / CatBoost), statistical models (e.g. conditional logit), Polars / DuckDB, NumPy / SciPy.
- **Interface**: CLI via `typer` (for data ingestion, training, and backtesting) and **Streamlit** for the initial interactive web UI. Keep `src/ui/` thin and strictly decoupled from core domain logic in `src/models/` and `src/systems/`.

> *Update exact commands below once `pyproject.toml` is initialized.*

- **Install**: `uv sync` *(TBD)*
- **Test**: `uv run pytest` *(TBD)*
- **Lint / Format**: `uv run ruff check .` / `uv run ruff format .` *(TBD)*
- **Type check**: `uv run pyright` *(TBD)*

## Python Conventions

- Use explicit imports rooted at `src` (e.g. `from src.models import ...`) to keep module paths unambiguous without relying on `PYTHONPATH` overrides.
- Use full **type hints** on function signatures and public interfaces (compatible with `pyright`).
- Validate external data (such as ATG API responses) with **Pydantic** models or typed `dataclasses` rather than passing untyped dicts through the codebase.
- Use `pathlib.Path` instead of `os.path` for filesystem paths.
- Use Python's `logging` module instead of `print()` in library code.
- Keep feature engineering and system optimization logic as pure, deterministic functions so they are easy to unit-test and backtest.

## General Rules

- Follow the **Single Responsibility Principle (SRP)** — keep each module, class, and function focused on one clear responsibility.
- Apply **DRY pragmatically** — avoid duplicating domain logic (e.g. feature definitions, row-price/stake rules), but prefer clarity over premature abstraction.
- Never commit secrets, API keys, credentials, or large raw data files.
- Prefer small, focused, well-tested changes over large sweeping edits.
- Keep comments concise and explain *why*, not *what*.
- Update this file whenever the tech stack, directory structure, or build/test commands are added or changed.
