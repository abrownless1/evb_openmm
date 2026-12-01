from __future__ import annotations

from pathlib import Path

import pytest

from evb_openmm.q6io import load_example


@pytest.fixture()
def example_directory() -> Path:
    return Path(__file__).parents[1] / "examples" / "two_state"


@pytest.fixture()
def example(example_directory: Path):
    return load_example(example_directory)
