from __future__ import annotations

import numpy as np

from evb_openmm.analysis import (
    adjacent_overlap_warnings,
    build_hamiltonian,
    diagonalize_hamiltonian,
    overlap_matrix,
    replica_estimate,
    two_state_ground_energy,
)
from evb_openmm.storage import (
    EnergySeries,
    Provenance,
    load_checkpoint,
    load_energy_series,
    save_checkpoint,
    save_energy_series,
)


def test_two_state_analytic_matches_eigh() -> None:
    diagonal = np.asarray([2.0, 5.0])
    couplings = np.asarray([[0.0, 1.5], [1.5, 0.0]])
    numerical = diagonalize_hamiltonian(build_hamiltonian(diagonal, couplings))
    analytic = two_state_ground_energy(2.0, 5.0, 1.5)
    assert np.isclose(numerical.ground_energy, analytic)


def test_overlap_and_replica_diagnostics() -> None:
    potentials = np.asarray([[0.0, 5.0], [0.1, 4.0], [4.0, 0.0], [5.0, 0.2]])
    overlap = overlap_matrix(potentials)
    assert overlap.shape == (2, 2)
    assert np.allclose(overlap, overlap.T)
    assert adjacent_overlap_warnings(overlap, threshold=1.1) == [(0, 1)]
    estimate = replica_estimate([1.0, 1.2, 0.8, 1.1, 0.9])
    assert np.isclose(estimate.mean, 1.0)
    assert estimate.confidence_95[0] < estimate.mean < estimate.confidence_95[1]


def test_portable_energy_and_checkpoint_roundtrip(tmp_path) -> None:
    series = EnergySeries(
        steps=np.asarray([10, 20]),
        lambdas=np.asarray([[1.0, 0.0], [1.0, 0.0]]),
        state_energies=np.asarray([[2.0, 3.0], [2.1, 2.9]]),
        mapping_energies=np.asarray([2.0, 2.1]),
    )
    provenance = Provenance("0.1", "test", "test", {}, 7, "q6_compat", {})
    energy_path = tmp_path / "energy.npz"
    save_energy_series(energy_path, series, provenance)
    loaded, metadata = load_energy_series(energy_path)
    assert np.array_equal(loaded.steps, series.steps)
    assert metadata.seed == 7

    checkpoint_path = tmp_path / "restart.npz"
    positions = np.zeros((2, 3))
    velocities = np.ones((2, 3))
    save_checkpoint(
        checkpoint_path,
        positions=positions,
        velocities=velocities,
        box_vectors=None,
        step=20,
        time_fs=20.0,
        seed=7,
        metadata={"mode": "q6_compat"},
    )
    checkpoint = load_checkpoint(checkpoint_path)
    assert np.array_equal(checkpoint["positions"], positions)
    assert checkpoint["step"] == 20
