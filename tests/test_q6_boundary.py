from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")

from evb_openmm.model import Atom, EVBSystem, LJType  # noqa: E402
from evb_openmm.openmm_engine import MappingEngine  # noqa: E402
from evb_openmm.q6boundary import (  # noqa: E402
    Q6Sphere,
    apply_q6_boundary,
    q6_restraint_energies,
    read_q6_topology_boundary,
    water_surface_energy,
    water_surface_parameters,
)

WATER_TOPOLOGY = Path(__file__).parents[1] / "evb_water" / "wat_test.top"
needs_water_topology = pytest.mark.skipif(
    not WATER_TOPOLOGY.is_file(),
    reason="evb_water inputs are local and are not in the repository",
)


def _system(*masses: float, states: int = 1) -> EVBSystem:
    return EVBSystem(
        atoms=tuple(
            Atom(index, "A", mass, (0.0,) * states, ("X",) * states)
            for index, mass in enumerate(masses)
        ),
        lj_types=(LJType("X", a=1.0, b=1.0, mass=16.0),),
    )


@needs_water_topology
def test_topology_sphere_record_is_read() -> None:
    boundary = read_q6_topology_boundary(WATER_TOPOLOGY)
    assert boundary.solute_atoms == 25
    assert boundary.atoms_per_solvent == 3
    assert boundary.sphere is not None
    assert boundary.sphere.exclusion_radius == 20.0
    assert boundary.sphere.solvent_radius == 20.06
    assert boundary.sphere.solvent_center == (-4.268, -30.729, -7.414)


def test_default_surface_parameters_round_to_the_q_log() -> None:
    shift, depth, alpha, force = water_surface_parameters(27.94, 300.0)
    assert force == 60.0
    assert shift == pytest.approx(0.099649, abs=1e-5)
    assert round(depth, 2) == 0.76
    assert round(alpha, 2) == 0.35


@needs_water_topology
def test_openmm_surface_energy_matches_the_q_expression() -> None:
    system = _system(12.0, 16.0)
    sphere = read_q6_topology_boundary(WATER_TOPOLOGY).sphere
    assert sphere is not None
    sphere = type(sphere)(28.0, 27.94, 0.0335, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    for radius in (20.0, 27.94, 29.0):
        positions = np.asarray([[0.0, 0.0, 0.0], [radius, 0.0, 0.0]])

        def configure(openmm_system, sphere=sphere, positions=positions) -> None:
            apply_q6_boundary(
                openmm_system,
                system,
                positions,
                sphere=sphere,
                solute_atoms=1,
                atoms_per_solvent=1,
                sequence_restraints=(),
                distance_restraints=(),
                shake_solvent=False,
                temperature_k=300.0,
            )

        restrained = MappingEngine(
            system,
            positions,
            np.asarray([1.0]),
            platform="Reference",
            configure_openmm=configure,
        ).evaluate()
        plain = MappingEngine(
            system, positions, np.asarray([1.0]), platform="Reference"
        ).evaluate()
        expected = float(water_surface_energy(np.asarray([radius]), 27.94, 300.0)[0])
        assert restrained.mapping_energy - plain.mapping_energy == pytest.approx(
            expected, abs=1e-5
        )


def test_sequence_and_distance_restraints_use_q_half_k() -> None:
    system = _system(12.0, 12.0)
    topology = np.asarray([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    positions = np.asarray([[1.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    sequence = (("1", "1", "2.0", "0", "0"),)
    distance = (("1", "2", "0.0", "4.0", "10.0", "0"),)
    energies = q6_restraint_energies(
        system,
        positions,
        topology,
        sphere=None,
        solute_atoms=2,
        atoms_per_solvent=0,
        sequence_restraints=sequence,
        distance_restraints=distance,
        temperature_k=300.0,
        lambdas=np.asarray([1.0]),
    )
    assert energies["sequence_kcal_mol"] == pytest.approx(0.5 * 2.0 * 1.0)
    assert energies["distance_kcal_mol"] == pytest.approx(0.5 * 10.0 * 1.0)

    def configure(openmm_system) -> None:
        apply_q6_boundary(
            openmm_system,
            system,
            topology,
            sphere=None,
            solute_atoms=2,
            atoms_per_solvent=0,
            sequence_restraints=sequence,
            distance_restraints=distance,
            shake_solvent=False,
            temperature_k=300.0,
        )

    restrained = MappingEngine(
        system,
        positions,
        np.asarray([1.0]),
        platform="Reference",
        configure_openmm=configure,
    ).evaluate()
    plain = MappingEngine(
        system, positions, np.asarray([1.0]), platform="Reference"
    ).evaluate()
    assert restrained.mapping_energy - plain.mapping_energy == pytest.approx(
        energies["total_kcal_mol"], abs=1e-6
    )


def test_angle_and_centre_restraints_match_openmm() -> None:
    system = _system(12.0, 12.0, 12.0)
    topology = np.zeros((3, 3))
    positions = np.asarray([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    sequence = (("1", "2", "2.0", "1", "1"),)
    angles = (("1", "2", "3", "180.0", "2.0", "0"),)
    energies = q6_restraint_energies(
        system,
        positions,
        topology,
        sphere=None,
        solute_atoms=3,
        atoms_per_solvent=0,
        sequence_restraints=sequence,
        distance_restraints=(),
        angle_restraints=angles,
        temperature_k=300.0,
        lambdas=np.asarray([1.0]),
    )
    assert energies["sequence_kcal_mol"] == pytest.approx(0.5 * 2.0 * 0.5**2)
    assert energies["angle_kcal_mol"] == pytest.approx(0.5 * 2.0 * (0.5 * np.pi) ** 2)

    def configure(openmm_system) -> None:
        apply_q6_boundary(
            openmm_system,
            system,
            topology,
            sphere=None,
            solute_atoms=3,
            atoms_per_solvent=0,
            sequence_restraints=sequence,
            distance_restraints=(),
            angle_restraints=angles,
            shake_solvent=False,
            temperature_k=300.0,
        )

    restrained = MappingEngine(
        system,
        positions,
        np.asarray([1.0]),
        platform="Reference",
        configure_openmm=configure,
    ).evaluate()
    plain = MappingEngine(system, positions, np.asarray([1.0]), platform="Reference").evaluate()
    assert restrained.mapping_energy - plain.mapping_energy == pytest.approx(
        energies["total_kcal_mol"], abs=1e-5
    )


def _compare(system, positions, topology, lambdas, **restraints):
    common = {
        "sphere": None,
        "solute_atoms": system.n_atoms,
        "atoms_per_solvent": 0,
        "sequence_restraints": (),
        "distance_restraints": (),
        "temperature_k": 300.0,
    }
    common.update(restraints)
    energies = q6_restraint_energies(
        system, positions, topology, lambdas=lambdas, **common
    )

    def configure(openmm_system) -> None:
        apply_q6_boundary(
            openmm_system,
            system,
            topology,
            shake_solvent=False,
            **common,
        )

    restrained = MappingEngine(
        system, positions, lambdas, platform="Reference", configure_openmm=configure
    ).evaluate()
    plain = MappingEngine(system, positions, lambdas, platform="Reference").evaluate()
    assert restrained.mapping_energy - plain.mapping_energy == pytest.approx(
        energies["total_kcal_mol"], abs=1e-5
    )
    return energies, restrained.state_energies - plain.state_energies


def test_atom_restraint_is_anisotropic_and_state_weighted() -> None:
    system = _system(16.0, 16.0, states=2)
    topology = np.zeros((2, 3))
    positions = np.asarray([[1.0, 2.0, 0.0], [10.0, 0.0, 0.0]])
    atoms = (("1", "0.0", "0.0", "0.0", "2.0", "3.0", "4.0", "2"),)
    lambdas = np.asarray([0.25, 0.75])
    energies, gap = _compare(
        system,
        positions,
        topology,
        lambdas,
        atom_restraints=atoms,
    )
    expected = 0.5 * (2.0 * 1.0 + 3.0 * 4.0) * 0.75
    assert energies["atom_kcal_mol"] == pytest.approx(expected)
    assert gap[0] == pytest.approx(0.0, abs=1e-5)
    assert gap[1] == pytest.approx(expected / 0.75, abs=1e-5)


def test_wall_restraint_matches_q_inside_and_outside() -> None:
    system = _system(16.0, 1.008)
    sphere = Q6Sphere(20.0, 20.0, 0.0335, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    topology = np.zeros((2, 3))
    outside = np.asarray([[3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
    wall = (("1", "2", "2.0", "4.0", "0.5", "1.5", "0"),)
    energies, gap = _compare(
        system,
        outside,
        topology,
        np.asarray([1.0]),
        sphere=sphere,
        solute_atoms=0,
        wall_restraints=wall,
    )
    assert energies["wall_kcal_mol"] == pytest.approx(0.5 * 4.0 * 1.0 - 1.5)
    assert gap[0] == pytest.approx(0.0, abs=1e-5)

    inside = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    stored, _ = _compare(
        system,
        inside,
        topology,
        np.asarray([1.0]),
        sphere=sphere,
        solute_atoms=0,
        wall_restraints=(("1", "2", "2.0", "4.0", "0.5", "1.5", "1"),),
    )
    gap_in = 1.0 - 2.0
    exponential = np.exp(0.5 * gap_in)
    morse = 1.5 * (exponential * exponential - 2.0 * exponential)
    assert stored["wall_kcal_mol"] == pytest.approx(2.0 * morse)
