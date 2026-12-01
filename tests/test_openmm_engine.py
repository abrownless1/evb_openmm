from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")

from evb_openmm.openmm_engine import MappingEngine  # noqa: E402
from evb_openmm.model import (  # noqa: E402
    Atom,
    Boundary,
    EVBSystem,
    LJType,
    NonbondedSettings,
)
from evb_openmm.reference import evaluate_mapping  # noqa: E402


@pytest.mark.parametrize("lambdas", [np.asarray([1.0, 0.0]), np.asarray([0.3, 0.7])])
def test_openmm_reference_energy_force_parity(example, lambdas) -> None:
    system, positions = example
    reference = evaluate_mapping(system, positions, lambdas)
    engine = MappingEngine(system, positions, lambdas, platform="Reference")
    actual = engine.evaluate()
    assert np.allclose(actual.state_energies, reference.state_energies, rtol=1e-7, atol=1e-7)
    assert np.isclose(actual.mapping_energy, reference.mapping_energy, rtol=1e-7, atol=1e-7)
    assert np.allclose(actual.forces, reference.mapping_forces, rtol=1e-4, atol=1e-4)


def test_common_environment_is_factored_without_changing_arbitrary_lambda_mapping() -> None:
    lj_type = LJType("X", a=20.0, b=4.0, mass=12.0)
    system = EVBSystem(
        atoms=(
            Atom(0, "Q", 12.0, (-0.2, 0.2), ("X", "X")),
            Atom(1, "E1", 12.0, (0.1, 0.1), ("X", "X")),
            Atom(2, "E2", 12.0, (-0.1, -0.1), ("X", "X")),
        ),
        lj_types=(lj_type,),
        q_atoms=frozenset({0}),
    )
    positions = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    lambdas = np.asarray([0.3, 0.5])
    reference = evaluate_mapping(system, positions, lambdas)
    actual = MappingEngine(system, positions, lambdas, platform="Reference").evaluate()
    assert np.allclose(actual.state_energies, reference.state_energies, atol=1e-8)
    assert np.isclose(actual.mapping_energy, reference.mapping_energy, atol=1e-8)
    assert np.allclose(actual.forces, reference.mapping_forces, atol=1e-6)


def test_optimized_arithmetic_environment_matches_reference() -> None:
    lj_type = LJType("X", a=20.0, b=4.0, mass=12.0)
    system = EVBSystem(
        atoms=(
            Atom(0, "Q", 12.0, (-0.2, 0.2), ("X", "X")),
            Atom(1, "E1", 12.0, (0.1, 0.1), ("X", "X")),
            Atom(2, "E2", 12.0, (-0.1, -0.1), ("X", "X")),
        ),
        lj_types=(lj_type,),
        q_atoms=frozenset({0}),
        nonbonded=NonbondedSettings(cutoff=8.0, combination_rule="arithmetic"),
    )
    positions = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    lambdas = np.asarray([0.3, 0.7])
    reference = evaluate_mapping(system, positions, lambdas)
    actual = MappingEngine(system, positions, lambdas, platform="Reference").evaluate()
    assert np.allclose(actual.state_energies, reference.state_energies, atol=1e-8)
    assert np.isclose(actual.mapping_energy, reference.mapping_energy, atol=1e-8)
    assert np.allclose(actual.forces, reference.mapping_forces, atol=1e-6)


def test_optimized_common_bonded_terms_match_reference(example) -> None:
    system, positions = example
    system = replace(
        system,
        nonbonded=replace(system.nonbonded, combination_rule="arithmetic"),
    )
    lambdas = np.asarray([0.3, 0.7])
    reference = evaluate_mapping(system, positions, lambdas)
    actual = MappingEngine(system, positions, lambdas, platform="Reference").evaluate()
    assert np.allclose(actual.state_energies, reference.state_energies, atol=1e-7)
    assert np.isclose(actual.mapping_energy, reference.mapping_energy, atol=1e-7)
    assert np.allclose(actual.forces, reference.mapping_forces, atol=1e-5)


def test_q_exponential_soft_pair_matches_reference() -> None:
    first = LJType("A", a=100.0, b=10.0, mass=16.0, soft_c=90.0, soft_alpha=2.5)
    second = LJType("B", a=0.0, b=0.0, mass=1.0, soft_c=5.0, soft_alpha=2.5)
    system = EVBSystem(
        atoms=(
            Atom(0, "O", 16.0, (0.0,), ("A",)),
            Atom(1, "H", 1.0, (0.0,), ("B",)),
        ),
        lj_types=(first, second),
        q_atoms=frozenset({0, 1}),
        soft_pairs=frozenset({(0, 1)}),
    )
    positions = np.asarray([[0.0, 0.0, 0.0], [1.1, 0.0, 0.0]])
    reference = evaluate_mapping(system, positions, [1.0])
    actual = MappingEngine(system, positions, [1.0], platform="Reference").evaluate()
    expected = first.soft_c * second.soft_c * np.exp(-(2.5 * 2.5) * 1.1)
    assert np.isclose(reference.mapping_energy, expected)
    assert np.isclose(actual.mapping_energy, expected, atol=1e-8)
    assert np.allclose(actual.forces, reference.mapping_forces, atol=1e-5)


def test_periodic_minimum_image_parity() -> None:
    lj_type = LJType("X", a=0.0, b=0.0, mass=12.0)
    system = EVBSystem(
        atoms=(
            Atom(0, "Q", 12.0, (-0.2, 0.2), ("X", "X")),
            Atom(1, "E1", 12.0, (0.1, 0.1), ("X", "X")),
            Atom(2, "E2", 12.0, (-0.1, -0.1), ("X", "X")),
        ),
        lj_types=(lj_type,),
        q_atoms=frozenset({0}),
        nonbonded=NonbondedSettings(cutoff=8.0, q_cutoff=8.0),
        boundary=Boundary.PERIODIC,
        box_vectors=((20.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, 20.0)),
    )
    positions = np.asarray([[0.5, 0.0, 0.0], [19.5, 0.0, 0.0], [10.0, 0.0, 0.0]])
    lambdas = np.asarray([0.4, 0.6])
    reference = evaluate_mapping(system, positions, lambdas)
    actual = MappingEngine(system, positions, lambdas, platform="Reference").evaluate()
    assert np.isclose(actual.mapping_energy, reference.mapping_energy, atol=1e-8)
    assert np.allclose(actual.state_energies, reference.state_energies, atol=1e-8)
    assert np.allclose(actual.forces, reference.mapping_forces, atol=1e-6)


def test_periodic_q_pair_uses_minimum_image_without_a_q_cutoff() -> None:
    lj_type = LJType("X", a=0.0, b=0.0, mass=12.0)
    system = EVBSystem(
        atoms=(
            Atom(0, "Q1", 12.0, (-0.2, -0.1), ("X", "X")),
            Atom(1, "Q2", 12.0, (0.3, 0.2), ("X", "X")),
        ),
        lj_types=(lj_type,),
        q_atoms=frozenset({0, 1}),
        nonbonded=NonbondedSettings(cutoff=8.0),
        boundary=Boundary.PERIODIC,
        box_vectors=((20.0, 0.0, 0.0), (0.0, 20.0, 0.0), (0.0, 0.0, 20.0)),
    )
    positions = np.asarray([[0.5, 0.0, 0.0], [19.5, 0.0, 0.0]])
    lambdas = np.asarray([0.5, 0.5])
    reference = evaluate_mapping(system, positions, lambdas)
    actual = MappingEngine(system, positions, lambdas, platform="Reference").evaluate()
    assert np.isclose(actual.mapping_energy, reference.mapping_energy, atol=1e-8)
    assert np.allclose(actual.forces, reference.mapping_forces, atol=1e-6)
