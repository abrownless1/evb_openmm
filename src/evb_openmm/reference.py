"""Independent NumPy EVB energy and force evaluator.

This implementation favors explicit equations and auditability over speed. It
is the numerical oracle for custom OpenMM expressions and parser conversion.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .model import (
    EVBSystem,
    LJType,
    TorsionParameter,
    canonical_pair,
    validate_positions,
)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class StateEvaluation:
    total: float
    bond: float
    angle: float
    torsion: float
    improper: float
    electrostatic: float
    van_der_waals: float


@dataclass(frozen=True, slots=True)
class MappingEvaluation:
    mapping_energy: float
    state_energies: FloatArray
    state_forces: FloatArray
    mapping_forces: FloatArray
    components: tuple[StateEvaluation, ...]


def _displacement(
    positions: FloatArray, i: int, j: int, box: FloatArray | None = None
) -> FloatArray:
    value = positions[i] - positions[j]
    if box is not None:
        fractional = value @ np.linalg.inv(box)
        fractional -= np.round(fractional)
        value = fractional @ box
    return np.asarray(value)


def _distance(
    positions: FloatArray, i: int, j: int, box: FloatArray | None = None
) -> float:
    value = float(np.linalg.norm(_displacement(positions, i, j, box)))
    if value <= 1e-12:
        raise ValueError(f"atoms {i} and {j} occupy the same position")
    return value


def _angle(
    positions: FloatArray, i: int, j: int, k: int, box: FloatArray | None = None
) -> float:
    a = _displacement(positions, i, j, box)
    b = _displacement(positions, k, j, box)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if denominator <= 1e-14:
        raise ValueError("angle contains a zero-length vector")
    cosine = np.clip(np.dot(a, b) / denominator, -1.0, 1.0)
    return float(np.arccos(cosine))


def _dihedral(
    positions: FloatArray,
    i: int,
    j: int,
    k: int,
    atom_l: int,
    box: FloatArray | None = None,
) -> float:
    b0 = _displacement(positions, j, i, box)
    b1 = _displacement(positions, k, j, box)
    b2 = _displacement(positions, atom_l, k, box)
    norm = np.linalg.norm(b1)
    if norm <= 1e-14:
        raise ValueError("dihedral contains a zero-length central bond")
    b1 = b1 / norm
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    if np.linalg.norm(v) <= 1e-14 or np.linalg.norm(w) <= 1e-14:
        raise ValueError("dihedral is undefined for collinear terminal bonds")
    return float(np.arctan2(np.dot(np.cross(b1, v), w), np.dot(v, w)))


def _torsion_energy(parameter: TorsionParameter, phi: float) -> float:
    return parameter.force_constant / parameter.paths * (
        1.0 + np.cos(parameter.periodicity * phi - parameter.phase)
    )


def _lj_coefficients(first: LJType, second: LJType, pair14: bool, rule: str) -> tuple[float, float]:
    ai, bi = first.pair14 if pair14 else (first.a, first.b)
    aj, bj = second.pair14 if pair14 else (second.a, second.b)
    if rule == "geometric":
        return ai * aj, bi * bj

    # Convert sqrt(C12), sqrt(C6) to sigma/epsilon, apply Lorentz-Berthelot,
    # then convert back to C12/C6.
    def sigma_epsilon(a: float, b: float) -> tuple[float, float]:
        if a <= 0 or b <= 0:
            return 0.0, 0.0
        sigma = (a / b) ** (1.0 / 3.0)
        epsilon = b**4 / (4.0 * a * a)
        return sigma, epsilon

    sigma_i, epsilon_i = sigma_epsilon(ai, bi)
    sigma_j, epsilon_j = sigma_epsilon(aj, bj)
    if epsilon_i == 0 or epsilon_j == 0:
        return 0.0, 0.0
    sigma = 0.5 * (sigma_i + sigma_j)
    epsilon = float(np.sqrt(epsilon_i * epsilon_j))
    return 4.0 * epsilon * sigma**12, 4.0 * epsilon * sigma**6


def _electrostatic_energy(
    system: EVBSystem, charge_product: float, distance: float, *, pair14: bool
) -> float:
    settings = system.nonbonded
    scale = settings.el14_scale if pair14 else 1.0
    prefactor = settings.coulomb_constant * charge_product * scale / settings.dielectric
    if (
        settings.electrostatics.value == "q6_lrf"
        and settings.lrf_cutoff is not None
        and distance <= settings.lrf_cutoff
    ):
        # Pairwise reaction-field polynomial. Q6 charge-group LRF additionally
        # contains environment Taylor terms; see docs/compatibility.md.
        rc = settings.lrf_cutoff
        epsilon = settings.dielectric
        epsilon_rf = settings.reaction_field_dielectric
        k_rf = (epsilon_rf - epsilon) / ((2.0 * epsilon_rf + epsilon) * rc**3)
        c_rf = 3.0 * epsilon_rf / ((2.0 * epsilon_rf + epsilon) * rc)
        return prefactor * (1.0 / distance + k_rf * distance**2 - c_rf)
    return prefactor / distance


def evaluate_state(system: EVBSystem, positions: npt.ArrayLike, state: int) -> StateEvaluation:
    xyz = validate_positions(system, positions)
    box = None if system.box_vectors is None else np.asarray(system.box_vectors)
    if state < 0 or state >= system.n_states:
        raise IndexError("state index out of range")

    bond_energy = 0.0
    for term in system.bonds:
        parameter = term.parameters[state]
        if parameter is None:
            continue
        distance = _distance(xyz, *term.atoms, box)
        displacement = distance - parameter.equilibrium
        if parameter.morse_depth is None:
            bond_energy += 0.5 * parameter.force_constant * displacement**2
        else:
            alpha = np.sqrt(parameter.force_constant / (2.0 * parameter.morse_depth))
            bond_energy += parameter.morse_depth * (1.0 - np.exp(-alpha * displacement)) ** 2

    angle_energy = 0.0
    for term in system.angles:
        parameter = term.parameters[state]
        if parameter is not None:
            displacement = _angle(xyz, *term.atoms, box) - parameter.equilibrium
            angle_energy += 0.5 * parameter.force_constant * displacement**2

    torsion_energy = 0.0
    for term in system.torsions:
        parameter = term.parameters[state]
        if parameter is not None:
            torsion_energy += _torsion_energy(
                parameter, _dihedral(xyz, *term.atoms, box)
            )

    improper_energy = 0.0
    for term in system.impropers:
        parameter = term.parameters[state]
        if parameter is not None:
            improper_energy += _torsion_energy(
                parameter, _dihedral(xyz, *term.atoms, box)
            )

    electrostatic = 0.0
    van_der_waals = 0.0
    lj_types = system.lj_type_map()
    for i in range(system.n_atoms - 1):
        for j in range(i + 1, system.n_atoms):
            pair = canonical_pair(i, j)
            if pair in system.exclusions[state]:
                continue
            r = _distance(xyz, i, j, box)
            cutoff = (
                system.nonbonded.q_cutoff
                if i in system.q_atoms or j in system.q_atoms
                else system.nonbonded.cutoff
            )
            if cutoff is not None and r > cutoff:
                continue
            pair14 = pair in system.pairs14[state]
            electrostatic += _electrostatic_energy(
                system,
                system.atoms[i].charges[state] * system.atoms[j].charges[state],
                r,
                pair14=pair14,
            )
            first = lj_types[system.atoms[i].lj_types[state]]
            second = lj_types[system.atoms[j].lj_types[state]]
            c12, c6 = _lj_coefficients(
                first, second, pair14, system.nonbonded.combination_rule
            )
            if pair in system.soft_pairs:
                soft_c = first.soft_c * second.soft_c
                soft_alpha = first.soft_alpha * second.soft_alpha
                van_der_waals += soft_c * np.exp(-soft_alpha * r)
            else:
                van_der_waals += c12 / r**12 - c6 / r**6

    total = (
        bond_energy
        + angle_energy
        + torsion_energy
        + improper_energy
        + electrostatic
        + van_der_waals
        + system.state_shifts[state]
    )
    return StateEvaluation(
        total=float(total),
        bond=float(bond_energy),
        angle=float(angle_energy),
        torsion=float(torsion_energy),
        improper=float(improper_energy),
        electrostatic=float(electrostatic),
        van_der_waals=float(van_der_waals),
    )


def finite_difference_forces(
    energy: Callable[[FloatArray], float], positions: npt.ArrayLike, step: float = 1e-5
) -> FloatArray:
    xyz = np.asarray(positions, dtype=np.float64)
    forces = np.empty_like(xyz)
    for atom in range(xyz.shape[0]):
        for axis in range(3):
            plus = xyz.copy()
            minus = xyz.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            forces[atom, axis] = -(energy(plus) - energy(minus)) / (2.0 * step)
    return forces


def evaluate_mapping(
    system: EVBSystem,
    positions: npt.ArrayLike,
    lambdas: npt.ArrayLike,
    *,
    force_step: float = 1e-5,
) -> MappingEvaluation:
    xyz = validate_positions(system, positions)
    weights = np.asarray(lambdas, dtype=np.float64)
    if weights.shape != (system.n_states,):
        raise ValueError(f"lambdas must have shape ({system.n_states},)")
    if not np.all(np.isfinite(weights)):
        raise ValueError("lambdas must be finite")

    components = tuple(evaluate_state(system, xyz, state) for state in range(system.n_states))
    state_energies = np.asarray([item.total for item in components])
    state_forces = np.asarray(
        [
            finite_difference_forces(
                lambda trial, state=state: evaluate_state(system, trial, state).total,
                xyz,
                force_step,
            )
            for state in range(system.n_states)
        ]
    )
    return MappingEvaluation(
        mapping_energy=float(weights @ state_energies),
        state_energies=state_energies,
        state_forces=state_forces,
        mapping_forces=np.tensordot(weights, state_forces, axes=1),
        components=components,
    )


def coupling_matrix(system: EVBSystem, positions: npt.ArrayLike) -> FloatArray:
    xyz = validate_positions(system, positions)
    matrix = np.zeros((system.n_states, system.n_states), dtype=np.float64)
    for coupling in system.couplings:
        i, j = coupling.states
        matrix[i, j] = matrix[j, i] = coupling.value(xyz, system.box_vectors)
    return matrix
