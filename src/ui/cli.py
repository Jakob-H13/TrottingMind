"""Command-line entry point for TrottingMind."""

import logging

import typer

from src import __version__

app = typer.Typer(
    name="trottingmind",
    help="TrottingMind — vinnarprediktion och systemkonstruktion för travlopp.",
    no_args_is_help=True,
)


def configure_logging(verbose: bool = False) -> None:
    """Configure root logging for CLI execution."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


@app.callback()
def main(
    verbose: bool = typer.Option(
        False,
        "--verbose",
        "-v",
        help="Aktivera detaljerad loggning.",
    ),
) -> None:
    """TrottingMind CLI."""
    configure_logging(verbose=verbose)


@app.command()
def version() -> None:
    """Visa installerad version av TrottingMind."""
    typer.echo(f"TrottingMind {__version__}")


if __name__ == "__main__":
    app()
