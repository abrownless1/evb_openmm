"""Conversion of formatted Q6 topology/FEP pairs into the EVB data model."""

from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

import numpy as np

from .model import (
    Angle,
    AngleParameter,
    Atom,
    Bond,
    BondParameter,
    Boundary,
    Coupling,
    Electrostatics,
    EVBSystem,
    LJType,
    Mode,
    NonbondedSettings,
    Torsion,
    TorsionParameter,
    canonical_pair,
)
from .q6io import Q6FEP, QTopologyNumeric, parse_q6_fep, read_q_topology_numeric


def _canonical_term(atoms: tuple[int, ...]) -> tuple[int, ...]:
    reverse = tuple(reversed(atoms))
    return min(atoms, reverse)


def _topology_parameters(
    topology: QTopologyNumeric,
) -> tuple[
    dict[int, BondParameter],
    dict[int, AngleParameter],
    dict[int, TorsionParameter],
    dict[int, TorsionParameter],
]:
    bonds = {
        int(code): BondParameter(float(force), float(equilibrium))
        for code, force, equilibrium in topology.bond_parameters
    }
    angles = {
        int(row[0]): AngleParameter(float(row[1]), np.deg2rad(float(row[2])))
        for row in topology.angle_parameters
    }
    torsions = {
        int(code): TorsionParameter(
            float(force),
            int(periodicity),
            np.deg2rad(float(phase)),
            float(paths),
        )
        for code, force, periodicity, phase, paths in topology.torsion_parameters
    }
    if topology.improper_type != 2:
        raise ValueError(
            "Q topology uses harmonic impropers, which are not supported by the "
            "portable EVB model"
        )
    impropers = {
        int(code): TorsionParameter(
            float(force),
            2,
            np.deg2rad(float(phase)),
        )
        for code, force, phase in topology.improper_parameters
    }
    return bonds, angles, torsions, impropers


def _fep_bond_parameters(fep: Q6FEP) -> dict[int, BondParameter]:
    result: dict[int, BondParameter] = {}
    for row in fep.sections.get("bond_types"):
        code = int(row[0])
        values = [float(value) for value in row[1:]]
        if len(values) == 2:
            result[code] = BondParameter(values[0], values[1])
        elif len(values) == 3:
            depth, alpha, equilibrium = values
            result[code] = BondParameter(
                force_constant=2.0 * depth * alpha * alpha,
                equilibrium=equilibrium,
                morse_depth=depth,
            )
        else:
            raise ValueError(f"invalid Q6 [bond_types] row: {' '.join(row)}")
    return result


def _fep_angle_parameters(fep: Q6FEP) -> dict[int, AngleParameter]:
    return {
        int(code): AngleParameter(float(force), np.deg2rad(float(equilibrium)))
        for code, force, equilibrium in fep.sections.get("angle_types")
    }


def _fep_torsion_parameters(fep: Q6FEP) -> dict[int, TorsionParameter]:
    return {
        int(code): TorsionParameter(
            float(force),
            int(float(periodicity)),
            np.deg2rad(float(phase)),
        )
        for code, force, periodicity, phase in fep.sections.get("torsion_types")
    }


def _base_bonded_terms(
    topology: QTopologyNumeric, states: int
) -> tuple[list[Bond], list[Angle], list[Torsion], list[Torsion]]:
    bond_parameters, angle_parameters, torsion_parameters, improper_parameters = (
        _topology_parameters(topology)
    )
    bonds = [
        Bond(
            (int(i), int(j)),
            (bond_parameters[int(code)],) * states,
        )
        for i, j, code in topology.bonds
    ]
    angles = [
        Angle(
            (int(i), int(j), int(k)),
            (angle_parameters[int(code)],) * states,
        )
        for i, j, k, code in topology.angles
    ]
    torsions = [
        Torsion(
            (int(i), int(j), int(k), int(atom_l)),
            (torsion_parameters[int(code)],) * states,
        )
        for i, j, k, atom_l, code in topology.torsions
    ]
    impropers = [
        Torsion(
            (int(i), int(j), int(k), int(atom_l)),
            (improper_parameters[int(code)],) * states,
        )
        for i, j, k, atom_l, code in topology.impropers
    ]
    return bonds, angles, torsions, impropers


def _replace_bonds(base: list[Bond], fep: Q6FEP) -> list[Bond]:
    changed: dict[tuple[int, int], Bond] = {}
    parameter_map = _fep_bond_parameters(fep)
    for row in fep.sections.get("change_bonds"):
        atoms = canonical_pair(int(row[0]) - 1, int(row[1]) - 1)
        parameters = tuple(
            None if int(code) == 0 else parameter_map[int(code)] for code in row[2:]
        )
        if len(parameters) != fep.states:
            raise ValueError("[change_bonds] state count does not match [FEP] states")
        changed[atoms] = Bond(atoms, parameters)
    return [
        term for term in base if canonical_pair(*term.atoms) not in changed
    ] + list(changed.values())


def _replace_angles(base: list[Angle], fep: Q6FEP) -> list[Angle]:
    changed: dict[tuple[int, ...], Angle] = {}
    parameter_map = _fep_angle_parameters(fep)
    for row in fep.sections.get("change_angles"):
        atoms = tuple(int(value) - 1 for value in row[:3])
        parameters = tuple(
            None if int(code) == 0 else parameter_map[int(code)] for code in row[3:]
        )
        if len(parameters) != fep.states:
            raise ValueError("[change_angles] state count does not match [FEP] states")
        changed[_canonical_term(atoms)] = Angle(atoms, parameters)
    return [
        term for term in base if _canonical_term(term.atoms) not in changed
    ] + list(changed.values())


def _replace_torsions(base: list[Torsion], fep: Q6FEP) -> list[Torsion]:
    parameter_map = _fep_torsion_parameters(fep)
    rows = fep.sections.get("change_torsions")
    changed_keys = {
        _canonical_term(tuple(int(value) - 1 for value in row[:4])) for row in rows
    }
    result = [term for term in base if _canonical_term(term.atoms) not in changed_keys]
    for row in rows:
        atoms = tuple(int(value) - 1 for value in row[:4])
        parameters = tuple(
            None if int(code) == 0 else parameter_map[int(code)] for code in row[4:]
        )
        if len(parameters) != fep.states:
            raise ValueError("[change_torsions] state count does not match [FEP] states")
        result.append(Torsion(atoms, parameters))
    return result


def _pair_classes(
    atom_count: int, bonds: list[Bond], state: int
) -> tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]]:
    adjacency: dict[int, set[int]] = defaultdict(set)
    for term in bonds:
        if term.parameters[state] is None:
            continue
        i, j = term.atoms
        adjacency[i].add(j)
        adjacency[j].add(i)

    exclusions: set[tuple[int, int]] = set()
    pairs14: set[tuple[int, int]] = set()
    for start in range(atom_count):
        distances = {start: 0}
        queue = deque([start])
        while queue:
            current = queue.popleft()
            if distances[current] == 3:
                continue
            for neighbor in adjacency[current]:
                if neighbor not in distances:
                    distances[neighbor] = distances[current] + 1
                    queue.append(neighbor)
        for other, distance in distances.items():
            if other <= start:
                continue
            pair = (start, other)
            if distance <= 2:
                exclusions.add(pair)
            elif distance == 3:
                pairs14.add(pair)
    return frozenset(exclusions), frozenset(pairs14)


def _lj_types(
    topology: QTopologyNumeric, fep: Q6FEP
) -> tuple[tuple[LJType, ...], dict[str, float]]:
    values: dict[str, LJType] = {
        name: LJType(
            name=name,
            a=float(topology.atom_type_a[index]),
            b=float(topology.atom_type_b[index]),
            mass=float(topology.atom_type_masses[index]),
            a14=float(topology.atom_type_a14[index]),
            b14=float(topology.atom_type_b14[index]),
        )
        for index, name in enumerate(topology.atom_type_names)
    }
    masses = {name: item.mass for name, item in values.items()}
    for row in fep.sections.get("atom_types"):
        if len(row) != 8:
            raise ValueError(f"invalid Q6 [atom_types] row: {' '.join(row)}")
        name = row[0]
        item = LJType(
            name=name,
            a=float(row[1]),
            b=float(row[2]),
            soft_c=float(row[3]),
            soft_alpha=float(row[4]),
            a14=float(row[5]),
            b14=float(row[6]),
            mass=float(row[7]),
        )
        values[name] = item
        masses[name] = item.mass
    return tuple(values.values()), masses


def convert_q6_system(
    topology_path: str | Path,
    fep_path: str | Path,
    *,
    environment_cutoff: float = 10.0,
    q_cutoff: float = 99.0,
) -> tuple[EVBSystem, np.ndarray]:
    """Convert a formatted Q topology and FEP file.

    The converter supports the records used by the supplied water model.
    Spherical solvent boundary restraints and full Q6 LRF Taylor terms are not
    represented, so converted sphere systems are suitable for short diagnostic
    runs rather than strict Q6 production parity.
    """

    topology = read_q_topology_numeric(topology_path)
    fep = parse_q6_fep(fep_path)
    lj_types, type_masses = _lj_types(topology, fep)

    charges = np.repeat(topology.charges[:, None], fep.states, axis=1)
    type_names = np.asarray(
        [topology.atom_type_names[index] for index in topology.atom_type_codes],
        dtype=object,
    )
    state_types = np.repeat(type_names[:, None], fep.states, axis=1)
    q_to_topology = fep.q_to_topology
    for row in fep.sections.get("change_charges"):
        atom = q_to_topology[int(row[0])] - 1
        charges[atom] = [float(value) for value in row[1:]]
    for row in fep.sections.get("change_atoms"):
        atom = q_to_topology[int(row[0])] - 1
        state_types[atom] = row[1:]

    atoms = tuple(
        Atom(
            index=index,
            name=f"A{index + 1}",
            mass=float(type_masses[str(type_names[index])]),
            charges=tuple(float(value) for value in charges[index]),
            lj_types=tuple(str(value) for value in state_types[index]),
        )
        for index in range(len(charges))
    )

    base_bonds, base_angles, base_torsions, impropers = _base_bonded_terms(
        topology, fep.states
    )
    base_exclusions, base_pairs14 = _pair_classes(
        len(atoms), base_bonds, state=0
    )
    derived_solute_exclusions = frozenset(
        pair for pair in base_exclusions if max(pair) < topology.solute_atoms
    )
    derived_solute_pairs14 = frozenset(
        pair for pair in base_pairs14 if max(pair) < topology.solute_atoms
    )
    if derived_solute_exclusions != topology.exclusions:
        raise ValueError(
            "bond-derived exclusions disagree with the Q topology's authoritative "
            "solute exclusion matrix"
        )
    extra_pairs14 = topology.pairs14 - derived_solute_pairs14
    missing_pairs14 = derived_solute_pairs14 - topology.pairs14
    if missing_pairs14:
        raise ValueError(
            "bond-derived 1-4 pairs are missing from the Q topology's solute 1-4 matrix"
        )
    bonds = _replace_bonds(base_bonds, fep)
    angles = _replace_angles(base_angles, fep)
    torsions = _replace_torsions(base_torsions, fep)
    pair_classes = tuple(
        _pair_classes(len(atoms), bonds, state) for state in range(fep.states)
    )
    exclusions = tuple(item[0] for item in pair_classes)
    pairs14 = tuple(
        item[1]
        | frozenset(pair for pair in extra_pairs14 if pair not in item[0])
        for item in pair_classes
    )

    q_atoms = frozenset(index - 1 for index in fep.topology_atoms)
    soft_pairs = frozenset(
        canonical_pair(
            q_to_topology[int(row[0])] - 1,
            q_to_topology[int(row[1])] - 1,
        )
        for row in fep.sections.get("soft_pairs")
    )
    couplings = tuple(
        Coupling(
            states=(int(row[0]) - 1, int(row[1]) - 1),
            atoms=(
                q_to_topology[int(row[2])] - 1,
                q_to_topology[int(row[3])] - 1,
            ),
            amplitude=float(row[4]),
            mu=float(row[5]),
        )
        for row in fep.sections.get("off_diagonals")
    )

    system = EVBSystem(
        atoms=atoms,
        lj_types=lj_types,
        bonds=tuple(bonds),
        angles=tuple(angles),
        torsions=tuple(torsions),
        impropers=tuple(impropers),
        exclusions=exclusions,
        pairs14=pairs14,
        soft_pairs=soft_pairs,
        couplings=couplings,
        q_atoms=q_atoms,
        nonbonded=NonbondedSettings(
            coulomb_constant=topology.coulomb_constant,
            cutoff=environment_cutoff,
            q_cutoff=q_cutoff,
            dielectric=1.0,
            reaction_field_dielectric=80.1,
            el14_scale=topology.el14_scale,
            combination_rule=topology.combination_rule,
            electrostatics=Electrostatics.CUTOFF,
        ),
        boundary=Boundary.SPHERE,
        mode=Mode.Q6_COMPAT,
        metadata=(
            ("source_topology", str(topology_path)),
            ("source_fep", str(fep_path)),
            ("topology_pair_matrices", "validated"),
            ("topology_extra_14_pairs", str(len(extra_pairs14))),
            ("sphere_boundary_restraint", "unsupported"),
            ("q6_lrf_taylor_terms", "unsupported"),
        ),
    )
    return system, topology.coordinates.copy()
