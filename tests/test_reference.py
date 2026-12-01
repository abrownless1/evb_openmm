from __future__ import annotations

import numpy as np

from evb_openmm.analysis import build_hamiltonian, diagonalize_hamiltonian
from evb_openmm.reference import coupling_matrix, evaluate_mapping, evaluate_state


def test_mapping_is_linear_combination(example) -> None:
    system, positions = example
    lambdas = np.asarray([0.25, 0.75])
    result = evaluate_mapping(system, positions, lambdas)
    assert np.isclose(result.mapping_energy, lambdas @ result.state_energies)
    assert np.allclose(
        result.mapping_forces,
        lambdas[0] * result.state_forces[0] + lambdas[1] * result.state_forces[1],
    )


def test_components_sum_to_total(example) -> None:
    system, positions = example
    value = evaluate_state(system, positions, 1)
    component_sum = (
        value.bond
        + value.angle
        + value.torsion
        + value.improper
        + value.electrostatic
        + value.van_der_waals
        + system.state_shifts[1]
    )
    assert np.isclose(value.total, component_sum)


def test_coupling_and_hamiltonian_are_symmetric(example) -> None:
    system, positions = example
    diagonal = np.asarray(
        [evaluate_state(system, positions, state).total for state in range(system.n_states)]
    )
    coupling = coupling_matrix(system, positions)
    hamiltonian = build_hamiltonian(diagonal, coupling)
    result = diagonalize_hamiltonian(hamiltonian)
    assert np.allclose(hamiltonian, hamiltonian.T)
    assert result.eigenvalues[0] <= min(diagonal)
    assert np.isclose(np.linalg.norm(result.ground_coefficients), 1.0)
