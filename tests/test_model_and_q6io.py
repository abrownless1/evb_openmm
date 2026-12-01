from __future__ import annotations

import numpy as np
import pytest

from evb_openmm.model import Atom, EVBSystem, LJType
from evb_openmm.q6io import load_example, parse_q6_fep, parse_q6_md


def test_model_rejects_inconsistent_state_counts() -> None:
    with pytest.raises(ValueError, match="same state count"):
        EVBSystem(
            atoms=(
                Atom(0, "A", 1.0, (0.0,), ("X",)),
                Atom(1, "B", 1.0, (0.0, 0.0), ("X", "X")),
            ),
            lj_types=(LJType("X", 0.0, 0.0, 1.0),),
        )


def test_q6_fep_normalizes_atom_map(example_directory) -> None:
    fep = parse_q6_fep(example_directory / "reaction.fep")
    assert fep.states == 2
    assert fep.q_to_topology == {1: 1, 2: 2}
    assert fep.sections.get("change_charges")[0] == ("1", "-0.30", "-0.10")


def test_q6_md_reads_schedule_and_files(example_directory) -> None:
    md = parse_q6_md(example_directory / "run.inp")
    assert md.steps == 1000
    assert md.timestep_fs == 1.0
    assert md.lambdas == (0.5, 0.5)
    assert md.fep == "reaction.fep"


def test_example_is_consistent(example_directory) -> None:
    system, positions = load_example(example_directory)
    assert system.n_states == 2
    assert system.n_atoms == 4
    assert positions.shape == (4, 3)
    assert np.isfinite(positions).all()
