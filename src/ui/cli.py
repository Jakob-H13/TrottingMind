"""Command-line entry point for TrottingMind."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Annotated

import typer

from src import __version__
from src.data import AtgApiClient, RaceDataStore, RawJsonCache, ingest_date_range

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


if __name__ == "__main__":
    app()
