from __future__ import annotations

import numpy as np
import pytest

from evb_openmm.analysis import qfep_profile
from evb_openmm.cli import main


def test_qfep_profile_averages_the_two_perturbation_legs() -> None:
    reactant = np.asarray([[0.0, 2.0], [0.0, 2.0]])
    product = np.asarray([[3.0, 0.0], [3.0, 0.0]])
    energies = np.vstack((product, reactant))
    lambdas = np.asarray([[0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    profile = qfep_profile(
        energies,
        lambdas,
        alpha=np.zeros(2),
        coupling=0.0,
        bins=2,
        min_points=1,
    )
    assert profile["windows"][0]["lambda"] == [0.0, 1.0]
    assert profile["windows"][1]["free_energy_kcal_mol"] == pytest.approx(0.5)
    assert profile["reaction_free_energy_kcal_mol"] == pytest.approx(-0.5)


def test_profile_command_reads_samples(tmp_path, capsys) -> None:
    path = tmp_path / "samples.npz"
    np.savez(
        path,
        state_energies_kcal_mol=np.asarray([[0.0, 2.0], [3.0, 0.0]]),
        lambdas=np.asarray([[1.0, 0.0], [0.0, 1.0]]),
    )
    status = main(
        ["profile", str(path), "--alpha", "0", "--hij", "0", "--bins", "2", "--min-points", "1"]
    )
    assert status == 0
    assert "reaction_free_energy_kcal_mol" in capsys.readouterr().out
