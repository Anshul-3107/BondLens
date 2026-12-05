"""Executable submission and dependency contracts for the foundation."""

import sys
import tomllib
from pathlib import Path
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[1]


def test_development_environment() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    assert sys.version_info[:2] == (3, 11)
    for requirement in project["optional-dependencies"]["dev"]:
        name, expected = requirement.split("==")
        assert version(name) == expected


def test_submission_word_budget() -> None:
    words = (ROOT / "SUBMISSION.md").read_text("utf-8").split()
    assert 0 < len(words) <= 800
