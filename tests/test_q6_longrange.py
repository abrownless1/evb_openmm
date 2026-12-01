from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

openmm = pytest.importorskip("openmm")

from evb_openmm.model import Atom, EVBSystem, LJType, NonbondedSettings  # noqa: E402
from evb_openmm.openmm_engine import MappingEngine  # noqa: E402
from evb_openmm.q6longrange import (  # noqa: E402
    Q6ChargeGroups,
    Q6LongRange,
    lrf_energy,
    polarisation_energy,
    polarisation_shells,
    read_q6_charge_groups,
    water_library_geometry,
)

WATER_TOPOLOGY = Path(__file__).parents[1] / "evb_water" / "wat_test.top"
needs_water_topology = pytest.mark.skipif(
    not WATER_TOPOLOGY.is_file(),
    reason="evb_water inputs are local and are not in the repository",
)


@needs_water_topology
def test_charge_groups_match_the_topology_count() -> None:
    groups = read_q6_charge_groups(WATER_TOPOLOGY)
    assert len(groups.atoms) == 1132
    assert groups.solute_groups == 6
    assert groups.atoms[6].tolist() == [25, 26, 27]


def test_polarisation_shells_follow_q_widths() -> None:
    shells = polarisation_shells(27.94)
    assert len(shells) == 3
    assert shells[0] == pytest.approx((27.94, 27.44))
    assert shells[1] == pytest.approx((27.44, 26.44))
    assert shells[2] == pytest.approx((26.44, 24.94))


def test_lrf_of_two_separated_charges_is_the_coulomb_energy() -> None:
    positions = np.asarray([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    groups = Q6ChargeGroups(
        (np.asarray([0]), np.asarray([1])),
        np.asarray([0, 1]),
        2,
    )
    energy, *_ = lrf_energy(
        positions,
        np.asarray([1.0, 1.0]),
        groups,
        cutoff=10.0,
        lrf_cutoff=99.0,
        coulomb=332.0,
    )
    assert energy == pytest.approx(332.0 / 20.0, abs=1e-8)

    lj = LJType("X", a=0.0, b=0.0, mass=16.0)
    system = EVBSystem(
        atoms=(
            Atom(0, "A", 16.0, (1.0,), ("X",)),
            Atom(1, "B", 16.0, (1.0,), ("X",)),
        ),
        lj_types=(lj,),
        nonbonded=NonbondedSettings(coulomb_constant=332.0, cutoff=10.0, q_cutoff=99.0),
    )
    correction = Q6LongRange(
        system,
        groups,
        cutoff=10.0,
        lrf_cutoff=99.0,
        solute_atoms=2,
        atoms_per_solvent=0,
        solvent_center=np.zeros(3),
        solvent_radius=30.0,
        solvent_density=0.0335,
        corrections=np.zeros(0),
        apply_lrf=True,
        apply_polarisation=False,
    )

    def configure(openmm_system) -> None:
        correction.install(openmm_system)

    engine = MappingEngine(
        system,
        positions,
        np.asarray([1.0]),
        platform="Reference",
        configure_openmm=configure,
    )
    correction.update(engine.context, positions, np.asarray([1.0]))
    plain = MappingEngine(
        system, positions, np.asarray([1.0]), platform="Reference"
    ).evaluate()
    actual = engine.evaluate()
    assert actual.mapping_energy - plain.mapping_energy == pytest.approx(332.0 / 20.0, abs=1e-5)


@needs_water_topology
def test_water_dipole_uses_the_last_topology_bond_and_angle() -> None:
    bond_length, angle = water_library_geometry(WATER_TOPOLOGY)
    assert bond_length == pytest.approx(1.5183)
    assert angle == pytest.approx(math.radians(104.52))


def test_polarisation_force_matches_the_numpy_energy() -> None:
    lj = LJType("X", a=0.0, b=0.0, mass=16.0)
    system = EVBSystem(
        atoms=(
            Atom(0, "S", 16.0, (-1.0,), ("X",)),
            Atom(1, "O", 16.0, (-0.834,), ("X",)),
            Atom(2, "H1", 1.008, (0.417,), ("X",)),
            Atom(3, "H2", 1.008, (0.417,), ("X",)),
        ),
        lj_types=(lj,),
        q_atoms=frozenset({0}),
        nonbonded=NonbondedSettings(
            coulomb_constant=332.0,
            cutoff=10.0,
            q_cutoff=99.0,
            reaction_field_dielectric=80.1,
        ),
    )
    positions = np.asarray(
        [[0.0, 0.0, 0.0], [26.0, 0.0, 0.0], [26.0, 1.0, 0.2], [26.0, 1.0, -0.2]]
    )
    bond_length, bond_angle = 1.5183, math.radians(104.52)
    expected, *_ = polarisation_energy(
        positions,
        center=np.zeros(3),
        solvent_radius=27.94,
        solute_atoms=1,
        atoms_per_solvent=3,
        oxygen_charge=-0.834,
        bond_length=bond_length,
        bond_angle=bond_angle,
        q_charge=-1.0,
        density=0.0335,
        dielectric=80.1,
        corrections=np.zeros(3),
    )
    correction = Q6LongRange(
        system,
        Q6ChargeGroups((), np.zeros(0, dtype=np.int64), 0),
        cutoff=10.0,
        lrf_cutoff=99.0,
        solute_atoms=1,
        atoms_per_solvent=3,
        solvent_center=np.zeros(3),
        solvent_radius=27.94,
        solvent_density=0.0335,
        corrections=np.zeros(3),
        apply_lrf=False,
        apply_polarisation=True,
        bond_length=bond_length,
        bond_angle=bond_angle,
    )

    def configure(openmm_system) -> None:
        correction.install(openmm_system)

    weights = np.asarray([1.0])
    engine = MappingEngine(
        system, positions, weights, platform="Reference", configure_openmm=configure
    )
    correction.update(engine.context, positions, weights)
    plain = MappingEngine(system, positions, weights, platform="Reference").evaluate()
    actual = engine.evaluate()
    assert expected == pytest.approx(correction.polarisation_kcal_mol, abs=1e-8)
    assert actual.mapping_energy - plain.mapping_energy == pytest.approx(expected, abs=1e-4)
