"""Command-line entry point for TrottingMind."""

from __future__ import annotations

import logging
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from src import __version__
from src.data import (
    AtgApiClient,
    RaceDataStore,
    RawJsonCache,
    ingest_date_range,
    rebuild_from_cache,
)
from src.features import FeatureConfig, build_features
from src.models import (
    SplitConfig,
    chronological_split,
    compare_models,
    create_ranking_models,
)
from src.systems import (
    DEFAULT_EV_WEIGHT,
    DEFAULT_MAX_COUPONS,
    OBJECTIVE_MODES,
    OPTIMIZATION_STRATEGIES,
    ObjectiveMode,
    OptimizationStrategy,
    SystemConstraints,
    attach_race_order_metadata,
    backtest_system_builder,
    get_game_type_config,
)

app = typer.Typer(
    name="trottingmind",
    help="TrottingMind — vinnarprediktion och systemkonstruktion för travlopp.",
    no_args_is_help=True,
)
ingest_app = typer.Typer(
    name="ingest",
    help="Hämta och lagra travdata från ATG:s API.",
    no_args_is_help=True,
)
app.add_typer(ingest_app, name="ingest")


def configure_logging(verbose: bool = False) -> None:
    """Configure root logging for CLI execution."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.callback()
def main(
    verbose: Annotated[
        bool,
        typer.Option("--verbose", "-v", help="Aktivera detaljerad loggning."),
    ] = False,
) -> None:
    """TrottingMind CLI."""
    configure_logging(verbose=verbose)


@app.command()
def version() -> None:
    """Visa installerad version av TrottingMind."""
    typer.echo(f"TrottingMind {__version__}")


@ingest_app.command("history")
def ingest_history(
    start: Annotated[str, typer.Option("--start", help="Startdatum (YYYY-MM-DD).")],
    end: Annotated[str, typer.Option("--end", help="Slutdatum (YYYY-MM-DD).")],
    game_types: Annotated[
        list[str] | None,
        typer.Option(
            "--game-type",
            help="Spelformer att hämta (kan anges flera gånger, t.ex. --game-type V85).",
        ),
    ] = None,
    pool_games_only: Annotated[
        bool,
        typer.Option(
            "--pool-games-only",
            help="Hämta enbart lopp som ingår i de valda spelformerna.",
        ),
    ] = False,
    data_dir: Annotated[
        Path,
        typer.Option(
            "--data-dir",
            help="Rotmapp för rådata och bearbetad Parquet-data.",
        ),
    ] = Path("data"),
    min_interval: Annotated[
        float,
        typer.Option("--min-interval", help="Minsta tid i sekunder mellan API-anrop."),
    ] = 0.25,
    refresh_cache: Annotated[
        bool,
        typer.Option(
            "--refresh-cache",
            help="Ignorera lokal råcache och hämta om från ATG:s API.",
        ),
    ] = False,
) -> None:
    """Hämta historiska travlopp för ett datumintervall och spara som Parquet."""
    start_date = date.fromisoformat(start)
    end_date = date.fromisoformat(end)

    cache = RawJsonCache(data_dir / "raw")
    store = RaceDataStore(data_dir / "processed")
    with AtgApiClient(cache=cache, min_request_interval_seconds=min_interval) as client:
        summary = ingest_date_range(
            start_date,
            end_date,
            client=client,
            store=store,
            game_types=game_types,
            include_all_trot_races=not pool_games_only,
            use_cache=not refresh_cache,
        )

    typer.echo(
        f"Klart: {summary.days_processed} dagar, {summary.games_fetched} spel, "
        f"{summary.races_ingested} lopp, {summary.starts_ingested} starter "
        f"(totalt: {summary.total_races_stored} lopp, {summary.total_starts_stored} starter)."
    )


@ingest_app.command("rebuild")
def ingest_rebuild(
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Rotmapp för rådata och bearbetad Parquet-data."),
    ] = Path("data"),
) -> None:
    """Bygg om Parquet-datat från den lokala råcachen utan API-anrop."""
    summary = rebuild_from_cache(
        cache=RawJsonCache(data_dir / "raw"),
        store=RaceDataStore(data_dir / "processed"),
    )
    typer.echo(
        f"Klart: {summary.days_processed} dagar, {summary.races_ingested} lopp, "
        f"{summary.starts_ingested} starter ombyggda "
        f"(totalt: {summary.total_races_stored} lopp, {summary.total_starts_stored} starter)."
    )


@ingest_app.command("snapshot")
def ingest_snapshot(
    game_id: Annotated[
        str,
        typer.Argument(help="ATG spel-ID (t.ex. V85_2025-11-15_14_3)."),
    ],
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Rotmapp för rådata."),
    ] = Path("data"),
) -> None:
    """Ta en tidsstämplad pre-race-snapshot av ett kommande spel."""
    cache = RawJsonCache(data_dir / "raw")
    with AtgApiClient(cache=cache) as client:
        game, saved_path = client.snapshot_game(game_id)

    typer.echo(f"Sparade snapshot för {game.id} ({len(game.races)} lopp) till {saved_path}.")


@app.command("backtest")
def run_baseline_backtest(
    train_end: Annotated[
        str,
        typer.Option("--train-end", help="Sista träningsdatum (YYYY-MM-DD)."),
    ],
    eval_end: Annotated[
        str,
        typer.Option("--eval-end", help="Sista utvärderingsdatum (YYYY-MM-DD)."),
    ],
    lookback_days: Annotated[
        int | None,
        typer.Option(
            "--lookback-days",
            help="Valfritt antal historiska dagar bakåt i träningsfönstret.",
        ),
    ] = None,
    include_ml: Annotated[
        bool,
        typer.Option(
            "--include-ml",
            help=(
                "Bygg läckagefria features (inkl. dynamiska styrkeratings) och utvärdera "
                "även den fundamentala modellen och Benters tvåstegsmodell."
            ),
        ),
    ] = False,
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Rotmapp för bearbetad Parquet-data."),
    ] = Path("data"),
) -> None:
    """Kör kronologisk backtest för baselinemodeller (och valfritt ML-modeller)."""
    store = RaceDataStore(data_dir / "processed")
    starts = store.load_starts()
    if starts.height == 0:
        typer.echo("Ingen lokal data hittades. Kör 'trottingmind ingest history' först.")
        raise typer.Exit(code=1)

    dataset = (
        build_features(starts, store.load_races(), config=FeatureConfig()) if include_ml else starts
    )
    split = chronological_split(
        dataset,
        SplitConfig(
            train_end_date=date.fromisoformat(train_end),
            val_end_date=date.fromisoformat(eval_end),
            lookback_days=lookback_days,
        ),
    )

    results = compare_models(
        create_ranking_models(include_ml=include_ml), split.train, split.validation
    )

    typer.echo(
        f"Backtest ({train_end} < datum <= {eval_end}) — "
        f"{results[0].overall_metrics.num_races} lopp:"
    )
    for res in results:
        m = res.overall_metrics
        top1 = m.top_k_hit_rates.get(1, float("nan")) * 100.0
        top3 = m.top_k_hit_rates.get(3, float("nan")) * 100.0
        typer.echo(
            f"  {res.model_name:<30} | snittrank: {m.mean_winner_rank:.2f} "
            f"| topp-1: {top1:5.1f}% | topp-3: {top3:5.1f}% "
            f"| log-loss: {m.race_log_loss:.3f} | Brier: {m.brier_score:.4f} "
            f"| ECE: {m.expected_calibration_error:.4f}"
        )


@app.command("system-backtest")
def run_system_backtest(
    game_type: Annotated[
        str,
        typer.Option("--game-type", help="Spelform att utvärdera (t.ex. V75, V85, V86, V64)."),
    ],
    max_stake: Annotated[
        float,
        typer.Option("--max-stake", help="Maximal insats i SEK per omgång."),
    ],
    train_end: Annotated[
        str,
        typer.Option("--train-end", help="Sista träningsdatum (YYYY-MM-DD)."),
    ],
    eval_end: Annotated[
        str,
        typer.Option("--eval-end", help="Sista utvärderingsdatum (YYYY-MM-DD)."),
    ],
    strategy: Annotated[
        str,
        typer.Option(
            "--strategy",
            help="Optimeringsstrategi: multi_coupon (flera kuponger), exact eller greedy.",
        ),
    ] = "multi_coupon",
    max_coupons: Annotated[
        int,
        typer.Option("--max-coupons", help="Max antal kuponger för strategin multi_coupon."),
    ] = DEFAULT_MAX_COUPONS,
    objective: Annotated[
        str,
        typer.Option(
            "--objective",
            help=(
                "Målfunktion: hit_prob (träffchans), ev (spelvärde mot streck) "
                "eller tiered (vinstgrupper)."
            ),
        ),
    ] = "hit_prob",
    ev_weight: Annotated[
        float,
        typer.Option("--ev-weight", help="Vikt på spelvärde (övervärde) vid --objective ev."),
    ] = DEFAULT_EV_WEIGHT,
    min_bankers: Annotated[
        int,
        typer.Option("--min-bankers", help="Minsta antal spikar i systemet."),
    ] = 0,
    max_bankers: Annotated[
        int | None,
        typer.Option("--max-bankers", help="Högsta antal spikar i systemet."),
    ] = None,
    include_ml: Annotated[
        bool,
        typer.Option(
            "--include-ml",
            help="Utvärdera även Benter-modellen och den fundamentala modellen som rankingmodell.",
        ),
    ] = False,
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Rotmapp för bearbetad Parquet-data."),
    ] = Path("data"),
) -> None:
    """Utvärdera systembyggaren (alla rätt mot insats) på historisk Parquet-data."""
    typed_strategy: OptimizationStrategy | None = next(
        (s for s in OPTIMIZATION_STRATEGIES if s == strategy), None
    )
    if typed_strategy is None:
        typer.echo(f"Ogiltig strategi. Välj någon av: {', '.join(OPTIMIZATION_STRATEGIES)}.")
        raise typer.Exit(code=1)

    typed_objective: ObjectiveMode | None = next(
        (o for o in OBJECTIVE_MODES if o == objective), None
    )
    if typed_objective is None:
        typer.echo(f"Ogiltig målfunktion. Välj någon av: {', '.join(OBJECTIVE_MODES)}.")
        raise typer.Exit(code=1)

    constraints = SystemConstraints(min_bankers=min_bankers, max_bankers=max_bankers)
    game_config = get_game_type_config(game_type)
    store = RaceDataStore(data_dir / "processed")
    starts = store.load_starts()
    if starts.height == 0:
        typer.echo("Ingen lokal data hittades. Kör 'trottingmind ingest history' först.")
        raise typer.Exit(code=1)
    races = store.load_races()
    dataset = build_features(starts, races, config=FeatureConfig()) if include_ml else starts
    dataset = attach_race_order_metadata(dataset, races)

    split = chronological_split(
        dataset,
        SplitConfig(
            train_end_date=date.fromisoformat(train_end),
            val_end_date=date.fromisoformat(eval_end),
        ),
    )
    ranking_results = compare_models(
        create_ranking_models(include_ml=include_ml), split.train, split.validation
    )

    typer.echo(
        f"System-backtest {game_config.name} (max insats {max_stake:.0f} kr, "
        f"strategi: {typed_strategy}, mål: {typed_objective}):"
    )
    for res in ranking_results:
        sys_metrics = backtest_system_builder(
            res.predictions,
            game_config,
            max_stake_sek=max_stake,
            strategy=typed_strategy,
            max_coupons=max_coupons,
            constraints=constraints,
            objective=typed_objective,
            ev_weight=ev_weight,
        )
        if sys_metrics.num_games == 0:
            typer.echo(f"  {res.model_name:<30} | 0 kompletta {game_config.name}-omgångar")
            continue
        typer.echo(
            f"  {res.model_name:<30} | omgångar: {sys_metrics.num_games:3d} "
            f"| alla rätt: {sys_metrics.full_ticket_hits}/{sys_metrics.num_games} "
            f"({sys_metrics.full_ticket_hit_rate * 100:5.1f}%) "
            f"| förväntad: {sys_metrics.avg_expected_hit_prob * 100:5.1f}% "
            f"| snitt rätt: {sys_metrics.avg_legs_correct:.2f}/{game_config.num_legs} "
            f"| snittinsats: {sys_metrics.avg_stake_sek:.1f} kr "
            f"| kuponger: {sys_metrics.avg_coupons:.1f}"
        )


@app.command("ui")
def launch_ui() -> None:
    """Starta TrottingMinds webbgränssnitt i Streamlit."""
    app_path = Path(__file__).with_name("app.py")
    raise typer.Exit(
        code=subprocess.call([sys.executable, "-m", "streamlit", "run", str(app_path)])
    )


if __name__ == "__main__":
    app()
