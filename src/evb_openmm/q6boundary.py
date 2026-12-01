"""Q6 spherical boundary, positional restraints, and solvent SHAKE.

The formulas follow Q6 ``restrain_solvent``, ``p_restrain``, and ``fix_shell``
in ``nonbondene.f90``, ``bondene.f90``, and ``potene.f90``. Water polarisation
and the charge-group LRF Taylor expansion are not applied here.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import EVBSystem
from .openmm_engine import ANGSTROM_TO_NM, KCAL_TO_KJ

BOLTZMANN_KCAL_PER_K = 0.001986
SURFACE_FORCE_KCAL = 60.0
SHELL_FRACTION = 0.85
SHELL_FORCE_KCAL = 10.0
EXCLUDED_FORCE_KCAL = 200.0
HEAVY_MASS = 4.0


@dataclass(frozen=True, slots=True)
class Q6Sphere:
    exclusion_radius: float
    solvent_radius: float
    solvent_density: float
    solute_center: tuple[float, float, float]
    solvent_center: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Q6TopologyBoundary:
    solute_atoms: int
    atoms_per_solvent: int
    sphere: Q6Sphere | None


def read_q6_topology_boundary(path: str | Path) -> Q6TopologyBoundary:
    """Read the atom counts and, when present, the sphere record."""

    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    header = next(line for line in lines if "Total no. of atoms" in line)
    counts = [int(float(value)) for value in re.findall(r"[+-]?\d+(?:\.\d+)?", header.split("=")[0])]
    solute_atoms = counts[1]
    atoms_per_solvent = counts[2] if len(counts) > 2 else 0
    sphere_line = next((line for line in lines if "Exclusion, solvent radii" in line), None)
    if sphere_line is None:
        return Q6TopologyBoundary(solute_atoms, atoms_per_solvent, None)
    radii = [float(value) for value in re.findall(r"[+-]?\d+(?:\.\d+)?", sphere_line.split("=")[0])]
    solute_center = _center_after(lines, "Solute centre")
    solvent_center = _center_after(lines, "Solvent centre")
    return Q6TopologyBoundary(
        solute_atoms,
        atoms_per_solvent,
        Q6Sphere(
            radii[0],
            radii[1],
            radii[2],
            solute_center,
            solvent_center,
        ),
    )


def water_surface_parameters(
    solvent_radius: float,
    temperature_k: float,
    force_constant: float = SURFACE_FORCE_KCAL,
) -> tuple[float, float, float, float]:
    """Return Q's inward shift, Morse depth, Morse alpha, and harmonic constant.

    Depth and alpha are the defaults Q computes from the solvent radius when
    the input does not override them. Q prints both rounded to 0.01.
    """

    if solvent_radius <= 0 or temperature_k <= 0 or force_constant <= 0:
        raise ValueError("water surface parameters must be positive")
    shift = math.sqrt(BOLTZMANN_KCAL_PER_K * temperature_k / force_constant)
    depth = 0.26 * math.exp(-0.19 * (solvent_radius - 15.0)) + 0.74
    alpha = 0.2 / (1.0 + math.exp(0.4 * (solvent_radius - 25.0))) + 0.3
    return shift, depth, alpha, force_constant


def water_surface_energy(
    distances: np.ndarray,
    solvent_radius: float,
    temperature_k: float,
) -> np.ndarray:
    """Radial restraint energy, in kcal/mol, for distances from the solvent centre."""

    shift, depth, alpha, force = water_surface_parameters(solvent_radius, temperature_k)
    radius = np.asarray(distances, dtype=np.float64)
    db = radius - (solvent_radius - shift)
    exponential = np.exp(alpha * db)
    morse = depth * (exponential * exponential - 2.0 * exponential)
    wall = 0.5 * force * db * db - depth
    return np.where(db > 0.0, wall, np.where(radius > 0.0, morse, 0.0))


def apply_q6_boundary(
    openmm_system,
    system: EVBSystem,
    topology_positions: np.ndarray,
    *,
    sphere: Q6Sphere | None,
    solute_atoms: int,
    atoms_per_solvent: int,
    sequence_restraints: tuple[tuple[str, ...], ...],
    distance_restraints: tuple[tuple[str, ...], ...],
    shake_solvent: bool,
    temperature_k: float,
    angle_restraints: tuple[tuple[str, ...], ...] = (),
    atom_restraints: tuple[tuple[str, ...], ...] = (),
    wall_restraints: tuple[tuple[str, ...], ...] = (),
) -> dict[str, object]:
    """Add Q's boundary forces and solvent constraints to an OpenMM system."""

    positions = np.asarray(topology_positions, dtype=np.float64)
    summary: dict[str, object] = {
        "sequence_atoms": 0,
        "centre_restraints": 0,
        "distance_restraints": 0,
        "angle_restraints": 0,
        "atom_restraints": 0,
        "wall_restraints": 0,
        "shake_constraints": 0,
        "shell_atoms": 0,
        "excluded_atoms": 0,
        "water_surface_sites": 0,
    }
    sequence_atoms, geometric, mass_centred = _sequence_restraints(system, sequence_restraints)
    if sequence_atoms:
        _add_positional(
            openmm_system,
            positions,
            sequence_atoms,
            "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)",
        )
    masses = np.asarray([atom.mass for atom in system.atoms], dtype=np.float64)
    _add_centre_restraints(openmm_system, positions, geometric, mass_weighted=False, masses=masses)
    _add_centre_restraints(openmm_system, positions, mass_centred, mass_weighted=True, masses=masses)
    summary["sequence_atoms"] = len(sequence_atoms)
    summary["centre_restraints"] = len(geometric) + len(mass_centred)
    summary["distance_restraints"] = _add_distance_restraints(
        openmm_system, system.n_states, distance_restraints
    )
    summary["angle_restraints"] = _add_angle_restraints(
        openmm_system, system.n_states, angle_restraints
    )
    summary["atom_restraints"] = _add_atom_restraints(
        openmm_system, system, atom_restraints
    )
    summary["wall_restraints"] = _add_wall_restraints(
        openmm_system, system, sphere, wall_restraints
    )
    if sphere is not None:
        shell, excluded = _shell_atoms(system, positions, sphere, solute_atoms)
        if shell or excluded:
            _add_positional(
                openmm_system,
                positions,
                {**shell, **excluded},
                "0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)",
            )
        summary["shell_atoms"] = len(shell)
        summary["excluded_atoms"] = len(excluded)
        sites = _solvent_sites(system, solute_atoms, atoms_per_solvent)
        if sites:
            _add_water_surface(openmm_system, sphere, sites, temperature_k)
        summary["water_surface_sites"] = len(sites)
    if shake_solvent:
        summary["shake_constraints"] = _add_solvent_shake(
            openmm_system, system, solute_atoms
        )
    summary["shake_solvent"] = bool(shake_solvent)
    return summary


def q6_restraint_energies(
    system: EVBSystem,
    positions: np.ndarray,
    topology_positions: np.ndarray,
    *,
    sphere: Q6Sphere | None,
    solute_atoms: int,
    atoms_per_solvent: int,
    sequence_restraints: tuple[tuple[str, ...], ...],
    distance_restraints: tuple[tuple[str, ...], ...],
    temperature_k: float,
    lambdas: np.ndarray,
    angle_restraints: tuple[tuple[str, ...], ...] = (),
    atom_restraints: tuple[tuple[str, ...], ...] = (),
    wall_restraints: tuple[tuple[str, ...], ...] = (),
) -> dict[str, float]:
    """Restraint energies in kcal/mol at one geometry, without polarisation."""

    current = np.asarray(positions, dtype=np.float64)
    reference = np.asarray(topology_positions, dtype=np.float64)
    selected, geometric, mass_centred = _sequence_restraints(system, sequence_restraints)
    masses = np.asarray([atom.mass for atom in system.atoms], dtype=np.float64)
    sequence = _positional_energy(current, reference, selected)
    sequence += _centre_energy(current, reference, geometric, masses, mass_weighted=False)
    sequence += _centre_energy(current, reference, mass_centred, masses, mass_weighted=True)
    weights = np.asarray(lambdas, dtype=np.float64)
    distance = 0.0
    for row in distance_restraints:
        first, second, lower, upper, force, state = _distance_row(row)
        gap = _distance_gap(current[first], current[second], lower, upper)
        energy = 0.5 * force * gap * gap
        distance += energy * _restraint_weight(weights, state)
    angle = 0.0
    for row in angle_restraints:
        first, second, third, equilibrium, force, state = _angle_row(row)
        theta = _angle_radians(current[first], current[second], current[third])
        difference = theta - math.radians(equilibrium)
        energy = 0.5 * force * difference * difference
        angle += energy * _restraint_weight(weights, state)
    atom = 0.0
    for row in atom_restraints:
        index, target, constants, state = _atom_row(row, system.n_atoms)
        delta = current[index] - target
        energy = 0.5 * float(np.dot(constants, delta * delta))
        atom += energy * _restraint_weight(weights, state)
    wall = _wall_energy_sum(system, current, sphere, wall_restraints)
    radial = 0.0
    shell = 0.0
    if sphere is not None:
        sites = _solvent_sites(system, solute_atoms, atoms_per_solvent)
        if sites:
            center = np.asarray(sphere.solvent_center, dtype=np.float64)
            radii = np.linalg.norm(current[sites] - center, axis=1)
            radial = float(np.sum(water_surface_energy(radii, sphere.solvent_radius, temperature_k)))
        shell_atoms, excluded_atoms = _shell_atoms(system, reference, sphere, solute_atoms)
        shell = _positional_energy(current, reference, {**shell_atoms, **excluded_atoms})
    return {
        "sequence_kcal_mol": sequence,
        "distance_kcal_mol": distance,
        "angle_kcal_mol": angle,
        "atom_kcal_mol": atom,
        "wall_kcal_mol": wall,
        "solvent_radial_kcal_mol": radial,
        "shell_kcal_mol": shell,
        "total_kcal_mol": sequence + distance + angle + atom + wall + radial + shell,
    }


def _center_after(lines: list[str], label: str) -> tuple[float, float, float]:
    line = next(item for item in lines if label in item)
    values = [float(value) for value in re.findall(r"[+-]?\d+(?:\.\d+)?", line.split("=")[0])]
    return values[0], values[1], values[2]


def _sequence_restraints(
    system: EVBSystem, rows: tuple[tuple[str, ...], ...]
) -> tuple[dict[int, float], list[tuple[list[int], float]], list[tuple[list[int], float]]]:
    """Split sequence rows into per-atom, geometric-centre, and mass-centre restraints.

    A centre restraint uses the energy Q accumulates, ``0.5 k |mean displacement|^2``.
    The mean is uniform for ``to_centre`` 1 and mass-weighted for ``to_centre`` 2.
    Q's stored force for those two modes is not the gradient of that energy, so the
    dynamics follow the gradient.
    """

    selected: dict[int, float] = {}
    geometric: list[tuple[list[int], float]] = []
    mass_centred: list[tuple[list[int], float]] = []
    for row in rows:
        if len(row) < 5:
            raise ValueError("a sequence restraint needs atom_i atom_j fc H-flag to_centre")
        first = int(row[0]) - 1
        last = int(row[1]) - 1
        force = float(row[2])
        include_hydrogens = int(row[3]) == 1
        to_centre = int(float(row[4]))
        if to_centre not in {0, 1, 2}:
            raise ValueError("sequence restraint to_centre must be 0, 1, or 2")
        if not 0 <= first <= last < system.n_atoms:
            raise ValueError("sequence restraint atoms are outside the topology")
        indices = [
            index
            for index in range(first, last + 1)
            if include_hydrogens or system.atoms[index].mass >= HEAVY_MASS
        ]
        if to_centre == 0:
            for index in indices:
                selected[index] = force
        elif indices and to_centre == 1:
            geometric.append((indices, force))
        elif indices:
            mass_centred.append((indices, force))
    return selected, geometric, mass_centred


def _shell_atoms(
    system: EVBSystem,
    topology_positions: np.ndarray,
    sphere: Q6Sphere,
    solute_atoms: int,
) -> tuple[dict[int, float], dict[int, float]]:
    center = np.asarray(sphere.solute_center, dtype=np.float64)
    inner = SHELL_FRACTION * sphere.exclusion_radius
    shell: dict[int, float] = {}
    excluded: dict[int, float] = {}
    for index in range(min(solute_atoms, system.n_atoms)):
        radius = float(np.linalg.norm(topology_positions[index] - center))
        if radius > sphere.exclusion_radius:
            excluded[index] = EXCLUDED_FORCE_KCAL
        elif radius > inner:
            shell[index] = SHELL_FORCE_KCAL
    return shell, excluded


def _solvent_sites(system: EVBSystem, solute_atoms: int, atoms_per_solvent: int) -> list[int]:
    if atoms_per_solvent <= 0 or solute_atoms >= system.n_atoms:
        return []
    sites: list[int] = []
    for start in range(solute_atoms, system.n_atoms, atoms_per_solvent):
        molecule = range(start, min(start + atoms_per_solvent, system.n_atoms))
        heavy = [index for index in molecule if system.atoms[index].mass >= HEAVY_MASS]
        if len(heavy) == 1:
            sites.append(heavy[0])
    return sites


def _add_positional(openmm_system, positions: np.ndarray, atoms: dict[int, float], expression: str) -> None:
    import openmm

    force = openmm.CustomExternalForce(expression)
    force.addPerParticleParameter("k")
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")
    for index, strength in atoms.items():
        x, y, z = positions[index] * ANGSTROM_TO_NM
        force.addParticle(
            index,
            [strength * 100.0 * KCAL_TO_KJ, float(x), float(y), float(z)],
        )
    openmm_system.addForce(force)


def _add_water_surface(openmm_system, sphere: Q6Sphere, sites: list[int], temperature_k: float) -> None:
    import openmm

    shift, depth, alpha, force_constant = water_surface_parameters(
        sphere.solvent_radius, temperature_k
    )
    radius = "sqrt((x-cx)^2+(y-cy)^2+(z-cz)^2)"
    outside = f"step(({radius})-rbound)"
    gap = f"(({radius})-rbound)"
    force = openmm.CustomExternalForce(
        f"{outside}*(0.5*k*{gap}^2-depth)"
        f"+(1-{outside})*depth*(exp(2*alpha*{gap})-2*exp(alpha*{gap}))"
    )
    force.addGlobalParameter("rbound", (sphere.solvent_radius - shift) * ANGSTROM_TO_NM)
    force.addGlobalParameter("depth", depth * KCAL_TO_KJ)
    force.addGlobalParameter("alpha", alpha / ANGSTROM_TO_NM)
    force.addGlobalParameter("k", force_constant * 100.0 * KCAL_TO_KJ)
    force.addPerParticleParameter("cx")
    force.addPerParticleParameter("cy")
    force.addPerParticleParameter("cz")
    center = np.asarray(sphere.solvent_center, dtype=np.float64) * ANGSTROM_TO_NM
    for index in sites:
        force.addParticle(index, [float(center[0]), float(center[1]), float(center[2])])
    openmm_system.addForce(force)


def _add_distance_restraints(openmm_system, n_states: int, rows: tuple[tuple[str, ...], ...]) -> int:
    import openmm

    if not rows:
        return 0
    count = 0
    for row in rows:
        first, second, lower, upper, strength, state = _distance_row(row)
        if state == 0:
            weight = "+".join(f"lambda_{index}" for index in range(n_states)) or "1"
        elif 1 <= state <= n_states:
            weight = f"lambda_{state - 1}"
        else:
            raise ValueError("distance restraint state is outside the FEP")
        gap = "step(r-rhi)*(r-rhi)+step(rlo-r)*(rlo-r)"
        force = openmm.CustomBondForce(f"0.5*k*({gap})^2*({weight})")
        for index in range(n_states):
            force.addGlobalParameter(f"lambda_{index}", 1.0 if index == 0 else 0.0)
            force.addEnergyParameterDerivative(f"lambda_{index}")
        force.addPerBondParameter("rlo")
        force.addPerBondParameter("rhi")
        force.addPerBondParameter("k")
        force.addBond(
            first,
            second,
            [
                lower * ANGSTROM_TO_NM,
                upper * ANGSTROM_TO_NM,
                strength * 100.0 * KCAL_TO_KJ,
            ],
        )
        openmm_system.addForce(force)
        count += 1
    return count


def _restraint_weight(weights: np.ndarray, state: int) -> float:
    if state == 0:
        return float(np.sum(weights))
    if 1 <= state <= weights.size:
        return float(weights[state - 1])
    raise ValueError("restraint state is outside the FEP")


def _centre_energy(
    positions: np.ndarray,
    reference: np.ndarray,
    groups: list[tuple[list[int], float]],
    masses: np.ndarray,
    *,
    mass_weighted: bool,
) -> float:
    energy = 0.0
    for indices, force in groups:
        delta = positions[list(indices)] - reference[list(indices)]
        if mass_weighted:
            weight = masses[list(indices)]
            displacement = np.sum(delta * weight[:, None], axis=0) / np.sum(weight)
        else:
            displacement = np.mean(delta, axis=0)
        energy += 0.5 * force * float(np.dot(displacement, displacement))
    return energy


def _centre_expression(count: int, mass_weighted: bool) -> str:
    axes = (("x", "a"), ("y", "b"), ("z", "c"))
    pieces: list[str] = []
    for coordinate, reference in axes:
        if mass_weighted:
            total = "+".join(f"m{index}" for index in range(1, count + 1))
            numerator = "+".join(
                f"m{index}*({coordinate}{index}-{reference}{index})"
                for index in range(1, count + 1)
            )
            pieces.append(f"(({numerator})/({total}))^2")
        else:
            numerator = "+".join(
                f"({coordinate}{index}-{reference}{index})" for index in range(1, count + 1)
            )
            pieces.append(f"(({numerator})/{count})^2")
    return "0.5*k*(" + "+".join(pieces) + ")"


def _add_centre_restraints(
    openmm_system,
    positions: np.ndarray,
    groups: list[tuple[list[int], float]],
    *,
    mass_weighted: bool,
    masses: np.ndarray,
) -> None:
    import openmm

    grouped: dict[int, list[tuple[list[int], float]]] = {}
    for indices, force in groups:
        grouped.setdefault(len(indices), []).append((indices, force))
    for count, items in grouped.items():
        force = openmm.CustomCompoundBondForce(count, _centre_expression(count, mass_weighted))
        force.addPerBondParameter("k")
        for index in range(1, count + 1):
            force.addPerBondParameter(f"a{index}")
            force.addPerBondParameter(f"b{index}")
            force.addPerBondParameter(f"c{index}")
        if mass_weighted:
            for index in range(1, count + 1):
                force.addPerBondParameter(f"m{index}")
        for indices, strength in items:
            parameters = [strength * 100.0 * KCAL_TO_KJ]
            for atom in indices:
                parameters.extend(float(value) for value in positions[atom] * ANGSTROM_TO_NM)
            if mass_weighted:
                parameters.extend(float(masses[atom]) for atom in indices)
            force.addBond(list(indices), parameters)
        openmm_system.addForce(force)


def _add_angle_restraints(openmm_system, n_states: int, rows: tuple[tuple[str, ...], ...]) -> int:
    import openmm

    count = 0
    for row in rows:
        first, second, third, equilibrium, strength, state = _angle_row(row)
        if state == 0:
            weight = "+".join(f"lambda_{index}" for index in range(n_states)) or "1"
        elif 1 <= state <= n_states:
            weight = f"lambda_{state - 1}"
        else:
            raise ValueError("angle restraint state is outside the FEP")
        force = openmm.CustomAngleForce(f"0.5*k*(theta-theta0)^2*({weight})")
        for index in range(n_states):
            force.addGlobalParameter(f"lambda_{index}", 1.0 if index == 0 else 0.0)
            force.addEnergyParameterDerivative(f"lambda_{index}")
        force.addPerAngleParameter("theta0")
        force.addPerAngleParameter("k")
        force.addAngle(
            first,
            second,
            third,
            [math.radians(equilibrium), strength * KCAL_TO_KJ],
        )
        openmm_system.addForce(force)
        count += 1
    return count


def _lambda_expression(n_states: int, state: int, label: str) -> str:
    if state == 0:
        return "+".join(f"lambda_{index}" for index in range(n_states)) or "1"
    if 1 <= state <= n_states:
        return f"lambda_{state - 1}"
    raise ValueError(f"{label} state is outside the FEP")


def _add_atom_restraints(
    openmm_system, system: EVBSystem, rows: tuple[tuple[str, ...], ...]
) -> int:
    import openmm

    grouped: dict[int, list[tuple[int, np.ndarray, np.ndarray]]] = {}
    for row in rows:
        index, target, constants, state = _atom_row(row, system.n_atoms)
        grouped.setdefault(state, []).append((index, target, constants))
    for state, items in grouped.items():
        weight = _lambda_expression(system.n_states, state, "atom restraint")
        expression = (
            "0.5*(kx*(x1-x0)^2+ky*(y1-y0)^2+kz*(z1-z0)^2)"
            f"*({weight})"
        )
        force = openmm.CustomCompoundBondForce(1, expression)
        for index in range(system.n_states):
            force.addGlobalParameter(f"lambda_{index}", 1.0 if index == 0 else 0.0)
            force.addEnergyParameterDerivative(f"lambda_{index}")
        for name in ("kx", "ky", "kz", "x0", "y0", "z0"):
            force.addPerBondParameter(name)
        for index, target, constants in items:
            scaled = constants * 100.0 * KCAL_TO_KJ
            place = target * ANGSTROM_TO_NM
            force.addBond([index], [float(value) for value in (*scaled, *place)])
        openmm_system.addForce(force)
    return len(rows)


def _add_wall_restraints(
    openmm_system,
    system: EVBSystem,
    sphere: Q6Sphere | None,
    rows: tuple[tuple[str, ...], ...],
) -> int:
    import openmm

    if not rows:
        return 0
    if sphere is None:
        raise ValueError("wall restraints need the solvent centre from the topology")
    radius = "sqrt((x-cx)^2+(y-cy)^2+(z-cz)^2)"
    outside = f"step(({radius})-r0)"
    gap = f"(({radius})-r0)"
    expression = (
        f"{outside}*(0.5*k*{gap}^2-depth)"
        f"+(1-{outside})*depth*(exp(2*alpha*{gap})-2*exp(alpha*{gap}))"
    )
    center = np.asarray(sphere.solvent_center, dtype=np.float64) * ANGSTROM_TO_NM
    count = 0
    for row in rows:
        first, last, bound, strength, alpha, depth, hydrogens = _wall_row(row)
        indices = _restraint_atoms(system, first, last, hydrogens, "wall restraint")
        count += 1
        if not indices:
            continue
        force = openmm.CustomExternalForce(expression)
        force.addGlobalParameter("cx", float(center[0]))
        force.addGlobalParameter("cy", float(center[1]))
        force.addGlobalParameter("cz", float(center[2]))
        for name in ("r0", "k", "alpha", "depth"):
            force.addPerParticleParameter(name)
        parameters = [
            bound * ANGSTROM_TO_NM,
            strength * 100.0 * KCAL_TO_KJ,
            alpha / ANGSTROM_TO_NM,
            depth * KCAL_TO_KJ,
        ]
        for index in indices:
            force.addParticle(index, parameters)
        openmm_system.addForce(force)
    return count


def _atom_row(
    row: tuple[str, ...], n_atoms: int
) -> tuple[int, np.ndarray, np.ndarray, int]:
    if len(row) < 8:
        raise ValueError("an atom restraint needs atom_i x0 y0 z0 fcx fcy fcz state")
    index = int(row[0]) - 1
    if not 0 <= index < n_atoms:
        raise ValueError("an atom restraint atom is outside the topology")
    state = int(float(row[7]))
    if state < 0:
        raise ValueError("atom restraint state is outside the FEP")
    target = np.array([float(row[1]), float(row[2]), float(row[3])], dtype=np.float64)
    constants = np.array([float(row[4]), float(row[5]), float(row[6])], dtype=np.float64)
    return index, target, constants, state


def _wall_row(row: tuple[str, ...]) -> tuple[int, int, float, float, float, float, bool]:
    if len(row) < 7:
        raise ValueError("a wall restraint needs atom_i atom_j dist fc aMorse dMorse H-flag")
    return (
        int(row[0]) - 1,
        int(row[1]) - 1,
        float(row[2]),
        float(row[3]),
        float(row[4]),
        float(row[5]),
        int(float(row[6])) == 1,
    )


def _restraint_atoms(
    system: EVBSystem,
    first: int,
    last: int,
    include_hydrogens: bool,
    label: str,
) -> list[int]:
    if not 0 <= first <= last < system.n_atoms:
        raise ValueError(f"{label} atoms are outside the topology")
    return [
        index
        for index in range(first, last + 1)
        if include_hydrogens or system.atoms[index].mass >= HEAVY_MASS
    ]


def _one_wall_energy(
    distance: float, bound: float, strength: float, alpha: float, depth: float
) -> float:
    gap = distance - bound
    if gap > 0.0:
        return 0.5 * strength * gap * gap - depth
    exponential = math.exp(alpha * gap)
    return depth * (exponential * exponential - 2.0 * exponential)


def _wall_energy_sum(
    system: EVBSystem,
    positions: np.ndarray,
    sphere: Q6Sphere | None,
    rows: tuple[tuple[str, ...], ...],
) -> float:
    if not rows:
        return 0.0
    if sphere is None:
        raise ValueError("wall restraints need the solvent centre from the topology")
    center = np.asarray(sphere.solvent_center, dtype=np.float64)
    energy = 0.0
    for row in rows:
        first, last, bound, strength, alpha, depth, hydrogens = _wall_row(row)
        for index in _restraint_atoms(system, first, last, hydrogens, "wall restraint"):
            distance = float(np.linalg.norm(positions[index] - center))
            energy += _one_wall_energy(distance, bound, strength, alpha, depth)
    return energy


def _angle_row(row: tuple[str, ...]) -> tuple[int, int, int, float, float, int]:
    if len(row) < 6:
        raise ValueError("an angle restraint needs atom_i atom_j atom_k angle fc state")
    state = int(float(row[5]))
    if state < 0:
        raise ValueError("angle restraint state is outside the FEP")
    return (
        int(row[0]) - 1,
        int(row[1]) - 1,
        int(row[2]) - 1,
        float(row[3]),
        float(row[4]),
        state,
    )


def _angle_radians(first: np.ndarray, second: np.ndarray, third: np.ndarray) -> float:
    left = first - second
    right = third - second
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0.0:
        raise ValueError("an angle restraint has a zero-length bond")
    cosine = float(np.clip(np.dot(left, right) / denominator, -1.0, 1.0))
    return float(math.acos(cosine))


def _distance_row(row: tuple[str, ...]) -> tuple[int, int, float, float, float, int]:
    if len(row) < 6:
        raise ValueError("a distance restraint needs atom_i atom_j dist1 dist2 fc state")
    if ":" in row[0] or ":" in row[1]:
        raise ValueError(
            "a distance restraint uses residue:atom notation; give topology atom numbers"
        )
    return (
        int(row[0]) - 1,
        int(row[1]) - 1,
        float(row[2]),
        float(row[3]),
        float(row[4]),
        int(float(row[5])),
    )


def _distance_gap(first: np.ndarray, second: np.ndarray, lower: float, upper: float) -> float:
    distance = float(np.linalg.norm(first - second))
    if distance < lower:
        return distance - lower
    if distance > upper:
        return distance - upper
    return 0.0


def _positional_energy(
    positions: np.ndarray, reference: np.ndarray, atoms: dict[int, float]
) -> float:
    energy = 0.0
    for index, force in atoms.items():
        delta = positions[index] - reference[index]
        energy += 0.5 * force * float(np.dot(delta, delta))
    return energy


def _add_solvent_shake(openmm_system, system: EVBSystem, solute_atoms: int) -> int:
    seen: set[tuple[int, int]] = set()
    count = 0
    for bond in system.bonds:
        first, second = bond.atoms
        if first < solute_atoms or second < solute_atoms:
            continue
        if (
            system.atoms[first].mass >= HEAVY_MASS
            and system.atoms[second].mass >= HEAVY_MASS
        ):
            continue
        parameter = next((item for item in bond.parameters if item is not None), None)
        if parameter is None:
            continue
        pair = (min(first, second), max(first, second))
        if pair in seen:
            continue
        seen.add(pair)
        openmm_system.addConstraint(pair[0], pair[1], parameter.equilibrium * ANGSTROM_TO_NM)
        count += 1
    return count
