"""Methods that intentionally change the Q6 compatibility Hamiltonian.

Nothing in this module should be reported as a Q6-compatible result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt

from .analysis import build_hamiltonian, diagonalize_hamiltonian
from .model import EVBSystem, Mode, validate_positions
from .openmm_engine import ANGSTROM_TO_NM, KCAL_TO_KJ, _openmm
from .reference import coupling_matrix, evaluate_state, finite_difference_forces


@dataclass(frozen=True, slots=True)
class AdiabaticReference:
    energy: float
    coefficients: np.ndarray
    forces: np.ndarray


def require_experimental(system: EVBSystem) -> None:
    if system.mode is not Mode.EXPERIMENTAL:
        raise ValueError(
            "this operation changes the Q6 Hamiltonian; set mode='experimental' explicitly"
        )


def adiabatic_reference(
    system: EVBSystem, positions: npt.ArrayLike, *, force_step: float = 1e-5
) -> AdiabaticReference:
    """Slow arbitrary-state oracle using exact finite-difference ground forces."""

    require_experimental(system)
    xyz = validate_positions(system, positions)

    def ground_energy(trial: np.ndarray) -> float:
        diagonal = np.asarray(
            [evaluate_state(system, trial, state).total for state in range(system.n_states)]
        )
        matrix = build_hamiltonian(diagonal, coupling_matrix(system, trial))
        return float(diagonalize_hamiltonian(matrix).ground_energy)

    diagonal = np.asarray(
        [evaluate_state(system, xyz, state).total for state in range(system.n_states)]
    )
    result = diagonalize_hamiltonian(
        build_hamiltonian(diagonal, coupling_matrix(system, xyz))
    )
    return AdiabaticReference(
        energy=float(result.ground_energy),
        coefficients=np.asarray(result.ground_coefficients),
        forces=finite_difference_forces(ground_energy, xyz, force_step),
    )


def hellmann_feynman_weights(hamiltonian: npt.ArrayLike) -> np.ndarray:
    """Return ``c_i*c_j`` weights for an arbitrary-state force controller."""

    result = diagonalize_hamiltonian(hamiltonian)
    coefficients = np.asarray(result.ground_coefficients)
    return np.einsum("...i,...j->...ij", coefficients, coefficients)


def aggregate_forces(forces: Sequence[Any], name: str = "component") -> Any:
    """Aggregate several OpenMM Forces into one scalar collective variable."""

    openmm, _ = _openmm()
    if not forces:
        raise ValueError("at least one force is required")
    names = [f"{name}_{index}" for index in range(len(forces))]
    aggregate = openmm.CustomCVForce("+".join(names))
    for cv_name, force in zip(names, forces, strict=True):
        aggregate.addCollectiveVariable(cv_name, force)
    return aggregate


def build_two_state_adiabatic_force(
    h11_force: Any,
    h22_force: Any,
    h12_force: Any,
    *,
    degeneracy_regularization_kj_mol: float = 1e-8,
) -> Any:
    """Create a GPU-resident two-state lowest-eigenvalue CustomCVForce.

    Inputs are OpenMM Forces whose energies are H11, H22, and H12 in OpenMM
    units. OpenMM symbolically differentiates the eigenvalue expression, giving
    the Hellmann-Feynman force without host synchronization.
    """

    openmm, _ = _openmm()
    regularization = float(degeneracy_regularization_kj_mol) ** 2
    expression = (
        "0.5*(h11+h22)-0.5*sqrt((h11-h22)^2+4*h12^2+regularization);"
        f"regularization={regularization}"
    )
    force = openmm.CustomCVForce(expression)
    force.addCollectiveVariable("h11", h11_force)
    force.addCollectiveVariable("h22", h22_force)
    force.addCollectiveVariable("h12", h12_force)
    return force


def build_distance_coupling_force(
    atom_i: int,
    atom_j: int,
    *,
    amplitude_kcal_mol: float,
    mu_per_angstrom: float = 0.0,
    reference_angstrom: float = 0.0,
    eta_per_angstrom2: float = 0.0,
) -> Any:
    openmm, _ = _openmm()
    amplitude = amplitude_kcal_mol * KCAL_TO_KJ
    mu = mu_per_angstrom / ANGSTROM_TO_NM
    reference = reference_angstrom * ANGSTROM_TO_NM
    eta = eta_per_angstrom2 / ANGSTROM_TO_NM**2
    force = openmm.CustomBondForce(
        f"{amplitude}*exp(-{mu}*(r-{reference})-{eta}*(r-{reference})^2)"
    )
    force.addBond(atom_i, atom_j, [])
    return force


def build_pme_electrostatic_force(
    system: EVBSystem,
    state: int,
    *,
    cutoff_nm: float = 1.0,
    error_tolerance: float = 5e-4,
) -> Any:
    """Build the electrostatic part of one experimental PME diabatic state.

    State energies require separate reciprocal-space evaluations. Interpolated
    charges are not mathematically equivalent to an EVB energy combination.
    """

    require_experimental(system)
    if state < 0 or state >= system.n_states:
        raise IndexError("state index out of range")
    openmm, _ = _openmm()
    force = openmm.NonbondedForce()
    force.setNonbondedMethod(openmm.NonbondedForce.PME)
    force.setCutoffDistance(cutoff_nm)
    force.setEwaldErrorTolerance(error_tolerance)
    for atom in system.atoms:
        force.addParticle(atom.charges[state], 1.0, 0.0)
    special = set(system.exclusions[state]) | set(system.pairs14[state])
    for i, j in sorted(special):
        if (i, j) in system.exclusions[state]:
            charge_product = 0.0
        else:
            charge_product = (
                atom_charge(system, i, state)
                * atom_charge(system, j, state)
                * system.nonbonded.el14_scale
            )
        force.addException(i, j, charge_product, 1.0, 0.0)
    return force


def atom_charge(system: EVBSystem, atom: int, state: int) -> float:
    return system.atoms[atom].charges[state]
