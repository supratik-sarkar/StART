"""Focused release-hygiene regressions for v6.0.2."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from start import __version__
from start.cli.main import app

ROOT = Path(__file__).resolve().parent.parent
WEBAPP = ROOT / "webapp"


def test_root_cli_version_and_help_surfaces() -> None:
    runner = CliRunner()

    version = runner.invoke(app, ["--version"])
    assert version.exit_code == 0
    assert version.stdout.strip() == f"StART {__version__}"
    assert __version__ == "6.0.2"

    assert runner.invoke(app, ["--help"]).exit_code == 0
    assert runner.invoke(app, ["review", "--help"]).exit_code == 0


def test_webapp_versions_are_consistent() -> None:
    package = json.loads((WEBAPP / "package.json").read_text(encoding="utf-8"))
    lock = json.loads((WEBAPP / "package-lock.json").read_text(encoding="utf-8"))

    assert package["version"] == lock["version"] == lock["packages"][""]["version"] == __version__


def test_release_hygiene_documents_have_no_development_provenance() -> None:
    paths = [
        ROOT / "docs" / "workbench.md",
        WEBAPP / "README.md",
        *(WEBAPP / "docs").glob("*.md"),
    ]
    forbidden = ("ready for external review", "/users/")

    for path in paths:
        text = path.read_text(encoding="utf-8").lower()
        assert not any(term in text for term in forbidden), path

    assert not tuple((WEBAPP / "docs").glob("*HANDOFF*.md"))
    assert not tuple((WEBAPP / "docs").glob("*PROMPT*.md"))


def test_publication_boundaries_are_ignored() -> None:
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for boundary in ("mlflow.db", "mlruns/", "tmp/", "start_output/", ".env", ".env.*"):
        assert boundary in ignore
