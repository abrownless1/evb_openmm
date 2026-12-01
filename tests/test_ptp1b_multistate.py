from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROTOCOL_DIRECTORY = Path(__file__).parents[1] / "ptp1b_multistate"
WATER_INPUTS = Path(__file__).parents[1] / "evb_water"
needs_water_system = pytest.mark.skipif(
    not (WATER_INPUTS / "wat_test.top").is_file(),
    reason="evb_water inputs are local and are not in the repository",
)
needs_enzyme_system = pytest.mark.skipif(
    not (WATER_INPUTS / "old_runs" / "run_5" / "wt_st2.top").is_file(),
    reason="evb_water enzyme inputs are local and are not in the repository",
)
sys.path.insert(0, str(PROTOCOL_DIRECTORY))

import protocol  # noqa: E402


@needs_water_system
def test_water_four_state_bonds_and_charge() -> None:
    built = protocol.build_system("water")
    reactive = built.reactive
    assert built.proton_repairs == 0
    assert built.charge_source == "provisional_hypothesis"
    assert np.allclose(built.charge_sums, built.charge_sums[0])
    assert protocol.bond_presence(built.system, reactive.bonds["ps"]) == (
        True,
        True,
        False,
        False,
    )
    assert protocol.bond_presence(built.system, reactive.bonds["po"]) == (
        False,
        True,
        False,
        True,
    )
    assert protocol.bond_presence(built.system, reactive.bonds["oh_water"]) == (
        True,
        True,
        True,
        False,
    )
    assert protocol.bond_presence(built.system, reactive.bonds["oh_asp"]) == (
        False,
        False,
        False,
        True,
    )
    assert built.system.n_states == 4
    assert built.system.couplings == ()


@needs_water_system
def test_state_dependent_exclusions_use_soft_repulsion() -> None:
    built = protocol.build_system("water")
    exclusions = built.system.exclusions
    dependent = set.union(*(set(item) for item in exclusions)) - set.intersection(
        *(set(item) for item in exclusions)
    )
    assert dependent
    assert dependent <= set(built.system.soft_pairs)
    nucleophile = built.reactive.topology_index["nucleophile_o"]
    phosphate = [
        built.reactive.topology_index[name]
        for name in ("phosphate_o1", "phosphate_o2", "phosphate_o3")
    ]
    geminal = {tuple(sorted((nucleophile, oxygen))) for oxygen in phosphate}
    assert geminal <= dependent
    assert geminal <= set(built.system.soft_pairs)


@needs_water_system
def test_close_attack_does_not_create_a_lennard_jones_wall() -> None:
    pytest.importorskip("openmm")
    from evb_openmm.openmm_engine import MappingEngine

    built = protocol.build_system("water")
    positions = built.positions.copy()
    oxygen = built.reactive.topology_index["nucleophile_o"]
    phosphorus = built.reactive.topology_index["phosphorus"]
    hydrogens = (
        built.reactive.topology_index["spectator_h"],
        built.reactive.topology_index["transferred_h"],
    )
    direction = positions[oxygen] - positions[phosphorus]
    direction /= np.linalg.norm(direction)
    displacement = positions[phosphorus] + 1.5 * direction - positions[oxygen]
    positions[oxygen] += displacement
    for hydrogen in hydrogens:
        positions[hydrogen] += displacement
    energies = MappingEngine(
        built.system,
        positions,
        np.asarray([1.0, 0.0, 0.0, 0.0]),
        platform="CPU",
    ).evaluate().state_energies
    assert np.isfinite(energies).all()
    assert abs(float(energies[1] - energies[0])) < 1500.0


@needs_water_system
def test_heavy_atom_restraint_keeps_the_nucleophile_near_phosphorus() -> None:
    pytest.importorskip("openmm")
    from openmm import unit

    from evb_openmm.openmm_engine import MappingEngine

    built = protocol.build_system("water")
    engine = MappingEngine(
        built.system,
        built.positions,
        np.asarray([1.0, 0.0, 0.0, 0.0]),
        platform="CPU",
        seed=20261117,
        restraint_k_kcal_per_a2=protocol.RESTRAINT_K_KCAL_PER_A2,
        restraint_flat_radius_angstrom=protocol.RESTRAINT_FLAT_RADIUS_A,
    )
    assert engine.restrained_atoms > 0
    assert engine.restrained_atoms < built.system.n_atoms
    engine.context.setVelocitiesToTemperature(300 * unit.kelvin, 20261117)
    engine.step(400)
    geometry = protocol.coordinates(protocol._context_positions(engine), built.reactive)
    assert geometry["r_op"] < 4.0
    assert geometry["r_ps"] < 4.0


@needs_enzyme_system
def test_enzyme_repairs_spectator_proton_torsion() -> None:
    built = protocol.build_system("enzyme")
    transferred = built.reactive.topology_index["transferred_h"]
    spectator = built.reactive.topology_index["spectator_h"]
    aspartate = built.reactive.topology_index["asp_od1"]
    repaired = [
        term
        for term in built.system.torsions
        if transferred in term.atoms and aspartate in term.atoms and spectator not in term.atoms
    ]
    nucleophile = built.reactive.topology_index["nucleophile_o"]
    assert built.proton_repairs >= 1
    assert repaired
    assert all(
        spectator not in term.atoms or nucleophile in term.atoms
        for term in built.system.torsions
    )


def test_two_target_calibration_is_refused(tmp_path: Path) -> None:
    reference = tmp_path / "reference.json"
    reference.write_text(
        '{"system": "water", "activation_free_energy_kcal_mol": 14.3, '
        '"reaction_free_energy_kcal_mol": -1.4, "frames": []}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="two target free energies"):
        protocol.fit_water_calibration(reference, tmp_path / "calibration.json")


def test_archived_enzyme_fit_is_rejected() -> None:
    specification = protocol.state_specification()
    shifts = np.zeros(4)
    shifts[3] = specification["archived_enzyme_fit_rejected"]["product_shift_kcal_mol"]
    amplitudes = {
        "reactant__product": specification["archived_enzyme_fit_rejected"][
            "constant_coupling_kcal_mol"
        ]
    }
    with pytest.raises(ValueError, match="archived enzyme"):
        protocol.assert_not_archived_fit(shifts, amplitudes, specification)


@needs_water_system
def test_openmm_reactant_window_has_four_finite_energies() -> None:
    pytest.importorskip("openmm")
    report = protocol.check_mapping("water", "CPU")
    energies = np.asarray(report["reactant_state_energies_kcal_mol"])
    assert energies.shape == (4,)
    assert np.isfinite(energies).all()
    assert float(np.ptp(energies)) > 1.0
