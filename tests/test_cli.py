"""Smoke tests for the TrottingMind CLI and package layout."""

from typer.testing import CliRunner

from src import __version__
from src.ui.cli import app

runner = CliRunner()


def test_cli_version_command() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout
