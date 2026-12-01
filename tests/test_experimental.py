from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from evb_openmm.analysis import build_hamiltonian
from evb_openmm.experimental import (
    adiabatic_reference,
    build_two_state_adiabatic_force,
    hellmann_feynman_weights,
    require_experimental,
)
from evb_openmm.model import Mode


def test_experimental_mode_is_explicit(example) -> None:
    system, _ = example
    with pytest.raises(ValueError, match="changes the Q6 Hamiltonian"):
        require_experimental(system)


def test_adiabatic_oracle_and_weights(example) -> None:
    system, positions = example
    system = replace(system, mode=Mode.EXPERIMENTAL)
    result = adiabatic_reference(system, positions)
    assert np.isfinite(result.energy)
    assert result.forces.shape == positions.shape
    assert np.isclose(np.linalg.norm(result.coefficients), 1.0)

    hamiltonian = build_hamiltonian(
        np.asarray([1.0, 3.0]), np.asarray([[0.0, 0.5], [0.5, 0.0]])
    )
    weights = hellmann_feynman_weights(hamiltonian)
    assert np.isclose(np.trace(weights), 1.0)
    assert np.allclose(weights, weights.T)


def test_gpu_resident_two_state_expression() -> None:
    openmm = pytest.importorskip("openmm")
    from openmm import unit

    def constant_bond(value: float):
        force = openmm.CustomBondForce(str(value))
        force.addBond(0, 1, [])
        return force

    system = openmm.System()
    system.addParticle(1.0)
    system.addParticle(1.0)
    system.addForce(
        build_two_state_adiabatic_force(
            constant_bond(2.0), constant_bond(5.0), constant_bond(1.5)
        )
    )
    integrator = openmm.VerletIntegrator(0.001)
    context = openmm.Context(
        system, integrator, openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions([[0, 0, 0], [0.1, 0, 0]])
    actual = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    )
    expected = 0.5 * (2.0 + 5.0) - 0.5 * np.sqrt((2.0 - 5.0) ** 2 + 4 * 1.5**2)
    assert np.isclose(actual, expected)
