"""Four-state phosphoryl-transfer model for water calibration and enzyme prediction.

Dynamics sample lambda mixtures of four diabats on one OpenMM context. Couplings
are applied afterward. They are functions of the nucleophilic O-P distance, the
P-S distance, and the proton coordinate, and their amplitudes are fit to a
water QM/MM surface. The enzyme run uses that fit unchanged.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from evb_openmm.analysis import build_hamiltonian, diagonalize_hamiltonian
from evb_openmm.model import EVBSystem, Mode, canonical_pair
from evb_openmm.q6convert import _pair_classes, convert_q6_system
from evb_openmm.q6io import parse_q6_fep

DIRECTORY = Path(__file__).resolve().parent
REPOSITORY = DIRECTORY.parent
RESTRAINT_K_KCAL_PER_A2 = 50.0
RESTRAINT_FLAT_RADIUS_A = 0.5
STATE_NAMES = ("reactant", "associative", "dissociative", "product")
COORDINATES = ("r_op", "r_ps", "x_proton")


@dataclass(frozen=True, slots=True)
class ReactiveMap:
    topology_index: dict[str, int]
    q_topology: dict[int, int]
    bonds: dict[str, tuple[int, int]]
    state_bonds: tuple[frozenset[str], ...]
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class BuiltSystem:
    system: EVBSystem
    positions: np.ndarray
    reactive: ReactiveMap
    charge_source: str
    charge_sums: tuple[float, ...]
    phosphorus_adjustment: float
    proton_repairs: int
    limitations: tuple[str, ...]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def state_specification() -> dict[str, Any]:
    return load_json(DIRECTORY / "states.json")


def system_paths(kind: str) -> tuple[Path, Path]:
    if kind not in {"water", "enzyme"}:
        raise ValueError("kind must be water or enzyme")
    entry = load_json(DIRECTORY / "systems.json")[kind]
    return REPOSITORY / entry["topology"], REPOSITORY / entry["fep"]


def _reactive_map(fep_path: Path, specification: dict[str, Any]) -> ReactiveMap:
    fep = parse_q6_fep(fep_path)
    roles = specification["roles_q_index"]
    missing = [name for name, q_index in roles.items() if int(q_index) not in fep.q_to_topology]
    if missing:
        raise ValueError(f"FEP is missing reactive Q atoms: {missing}")
    q_topology = {
        int(q_index): topology - 1
        for q_index, topology in fep.q_to_topology.items()
    }
    if set(q_topology) != set(range(1, 18)):
        raise ValueError("this protocol expects the 17-atom PTP1B Q region")
    topology_index = {name: q_topology[int(q_index)] for name, q_index in roles.items()}
    bonds = {
        name: canonical_pair(
            topology_index[_role_for_q(roles, int(pair[0]))],
            topology_index[_role_for_q(roles, int(pair[1]))],
        )
        for name, pair in specification["bond_atoms_q_index"].items()
    }
    state_bonds = tuple(
        frozenset(specification["state_bonds"][name]) for name in STATE_NAMES
    )
    edges = tuple(
        (str(left), str(right)) for left, right in specification["edges"]
    )
    return ReactiveMap(topology_index, q_topology, bonds, state_bonds, edges)


def _role_for_q(roles: dict[str, int], q_index: int) -> str:
    matches = [name for name, value in roles.items() if int(value) == q_index]
    if len(matches) != 1:
        raise ValueError(f"Q atom {q_index} does not map to one reactive role")
    return matches[0]


def _repair_proton(terms: list[Any], reactive: ReactiveMap) -> tuple[list[Any], int]:
    """Point Asp-proton terms at the transferred hydrogen.

    The archived enzyme FEP attaches one product torsion to the spectator
    water hydrogen. Phosphate terms that contain the nucleophilic oxygen are
    left alone, because that hydrogen stays on the new phosphate OH.
    """

    spectator = reactive.topology_index["spectator_h"]
    transferred = reactive.topology_index["transferred_h"]
    aspartate = reactive.topology_index["asp_od1"]
    nucleophile = reactive.topology_index["nucleophile_o"]
    repaired: list[Any] = []
    count = 0
    for term in terms:
        atoms = tuple(term.atoms)
        if spectator in atoms and aspartate in atoms and nucleophile not in atoms:
            atoms = tuple(transferred if atom == spectator else atom for atom in atoms)
            term = type(term)(atoms, term.parameters)
            count += 1
        repaired.append(term)
    return repaired, count


def _consecutive_bonds(atoms: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    return tuple(
        canonical_pair(left, right) for left, right in zip(atoms, atoms[1:], strict=False)
    )


def _parameter_for_state(term: Any, state: int, reactive: ReactiveMap) -> Any:
    keys = [
        name
        for pair in _consecutive_bonds(tuple(term.atoms))
        for name, atoms in reactive.bonds.items()
        if pair == atoms
    ]
    reactant_parameter, product_parameter = term.parameters
    if any(key not in reactive.state_bonds[state] for key in keys):
        return None
    if not keys:
        return product_parameter if state == 3 else reactant_parameter
    reactant_ok = reactant_parameter is not None and all(
        key in reactive.state_bonds[0] for key in keys
    )
    product_ok = product_parameter is not None and all(
        key in reactive.state_bonds[3] for key in keys
    )
    if state != 3 and reactant_ok:
        return reactant_parameter
    if product_ok:
        return product_parameter
    if reactant_ok:
        return reactant_parameter
    return None


def _expand_terms(terms: list[Any], reactive: ReactiveMap) -> tuple[Any, ...]:
    expanded = []
    for term in terms:
        parameters = tuple(
            _parameter_for_state(term, state, reactive) for state in range(4)
        )
        if any(parameter is not None for parameter in parameters):
            expanded.append(type(term)(tuple(term.atoms), parameters))
    return tuple(expanded)


def _charge_file(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    fitted = DIRECTORY / "charges_qmmm.json"
    if fitted.exists():
        return fitted
    return DIRECTORY / "charges_provisional.json"


def _endpoint_charges(system: EVBSystem) -> tuple[np.ndarray, np.ndarray]:
    reactant = np.asarray([atom.charges[0] for atom in system.atoms], dtype=np.float64)
    product = np.asarray([atom.charges[1] for atom in system.atoms], dtype=np.float64)
    return reactant, product


def _charges_for_states(
    system: EVBSystem,
    reactive: ReactiveMap,
    charge_path: Path,
) -> tuple[np.ndarray, str, float]:
    reactant, product = _endpoint_charges(system)
    target = float(reactant.sum())
    payload = load_json(charge_path)
    source = str(payload["charge_source"])
    charges = np.column_stack((reactant, reactant, reactant, product))
    adjustment = 0.0
    if source == "qmmm":
        table = payload["q_charges"]
        for q_index in range(1, 18):
            row = table.get(str(q_index))
            if row is None or len(row) != 4 or any(value is None for value in row):
                raise ValueError(
                    f"charges_qmmm.json is missing four finite charges for Q atom {q_index}"
                )
            charges[reactive.q_topology[q_index], :] = [float(value) for value in row]
    elif source == "provisional_hypothesis":
        for q_text, value in payload["associative_q_charges"].items():
            charges[reactive.q_topology[int(q_text)], 1] = float(value)
        method = payload["dissociative"]["method"]
        if method != "product_sulfur_compensated_on_phosphorus":
            raise ValueError(f"unsupported dissociative charge method: {method}")
        sulfur = reactive.topology_index["sulfur"]
        phosphorus = reactive.topology_index["phosphorus"]
        charges[sulfur, 2] = product[sulfur]
        charges[phosphorus, 2] = reactant[phosphorus] + reactant[sulfur] - product[sulfur]
        adjustment = target - float(charges[:, 1].sum())
        charges[phosphorus, 1] += adjustment
    else:
        raise ValueError(f"unknown charge_source {source!r}")
    sums = charges.sum(axis=0)
    if not np.allclose(sums, target, atol=1e-6):
        raise ValueError(f"state charges do not conserve the reactant total: {sums}")
    return charges, source, adjustment


def _state_dependent_soft_pairs(
    exclusions: tuple[frozenset[tuple[int, int]], ...],
    existing: frozenset[tuple[int, int]],
) -> frozenset[tuple[int, int]]:
    """Replace r^-12 with Q's exponential repulsion where a bond exists in only some states.

    A pair excluded by a bond in one diabat is a normal Lennard-Jones pair in the
    others. At a bonding distance that r^-12 term is the multithousand kcal/mol
    wall. The soft pair is active only in states that do not exclude it.
    """

    excluded = [set(item) for item in exclusions]
    excluded_somewhere: set[tuple[int, int]] = set().union(*excluded)
    excluded_everywhere = set.intersection(*excluded) if excluded else set()
    return existing | frozenset(excluded_somewhere - excluded_everywhere)


def _lj_names(system: EVBSystem, reactive: ReactiveMap) -> list[tuple[str, str, str, str]]:
    sulfur = reactive.topology_index["sulfur"]
    names = []
    for atom in system.atoms:
        reactant, product = atom.lj_types
        dissociative = product if atom.index == sulfur else reactant
        names.append((reactant, reactant, dissociative, product))
    return names


def build_system(kind: str, charge_file: Path | None = None) -> BuiltSystem:
    specification = state_specification()
    topology, fep = system_paths(kind)
    base, positions = convert_q6_system(topology, fep)
    if base.n_states != 2:
        raise ValueError(f"{kind} FEP must contain the two endpoint states")
    reactive = _reactive_map(fep, specification)
    bonds, bond_repairs = _repair_proton(list(base.bonds), reactive)
    angles, angle_repairs = _repair_proton(list(base.angles), reactive)
    torsions, torsion_repairs = _repair_proton(list(base.torsions), reactive)
    impropers, improper_repairs = _repair_proton(list(base.impropers), reactive)
    expanded_bonds = list(_expand_terms(bonds, reactive))
    expanded_angles = _expand_terms(angles, reactive)
    expanded_torsions = _expand_terms(torsions, reactive)
    expanded_impropers = _expand_terms(impropers, reactive)
    pair_classes = tuple(
        _pair_classes(base.n_atoms, expanded_bonds, state) for state in range(4)
    )
    if pair_classes[0][0] != base.exclusions[0]:
        raise ValueError(
            "reactant exclusions changed while expanding the endpoint bonds"
        )
    extra_pairs14 = base.pairs14[0] - pair_classes[0][1]
    exclusions = tuple(item[0] for item in pair_classes)
    pairs14 = tuple(
        item[1] | frozenset(pair for pair in extra_pairs14 if pair not in item[0])
        for item in pair_classes
    )
    soft_pairs = _state_dependent_soft_pairs(exclusions, base.soft_pairs)
    charge_matrix, source, adjustment = _charges_for_states(
        base, reactive, _charge_file(charge_file)
    )
    lj_names = _lj_names(base, reactive)
    atoms = tuple(
        replace(
            atom,
            charges=tuple(float(value) for value in charge_matrix[atom.index]),
            lj_types=lj_names[atom.index],
        )
        for atom in base.atoms
    )
    limitations = (
        "four diabatic states; the original two-state FEP is only the endpoints",
        "intermediate charges are a labeled hypothesis until charges_qmmm.json exists",
        "couplings are fit to a water QM/MM surface and then transferred",
        "Q6 spherical boundary restraints are not implemented",
        "full Q6 local-reaction-field Taylor terms are not implemented",
        "the archived enzyme alpha and constant Hij are rejected",
        "pairs excluded in only some states use Q exponential repulsion in the others",
        "heavy atoms have a flat-bottom restraint to the prepared coordinates",
    )
    if source == "qmmm":
        limitations = tuple(
            item
            for item in limitations
            if not item.startswith("intermediate charges")
        )
    system = replace(
        base,
        atoms=atoms,
        bonds=tuple(expanded_bonds),
        angles=expanded_angles,
        torsions=expanded_torsions,
        impropers=expanded_impropers,
        exclusions=exclusions,
        pairs14=pairs14,
        soft_pairs=soft_pairs,
        couplings=(),
        state_shifts=(0.0, 0.0, 0.0, 0.0),
        mode=Mode.EXPERIMENTAL,
        metadata=base.metadata
        + (
            ("model", "four_state_phosphoryl_transfer"),
            ("system_kind", kind),
            ("charge_source", source),
            ("proton_repairs", str(bond_repairs + angle_repairs + torsion_repairs + improper_repairs)),
            ("state_dependent_soft_pairs", str(len(soft_pairs - base.soft_pairs))),
        ),
    )
    return BuiltSystem(
        system=system,
        positions=positions,
        reactive=reactive,
        charge_source=source,
        charge_sums=tuple(float(value) for value in charge_matrix.sum(axis=0)),
        phosphorus_adjustment=adjustment,
        proton_repairs=bond_repairs + angle_repairs + torsion_repairs + improper_repairs,
        limitations=limitations,
    )


def bond_presence(system: EVBSystem, atoms: tuple[int, int]) -> tuple[bool, ...]:
    wanted = canonical_pair(*atoms)
    for term in system.bonds:
        if canonical_pair(*term.atoms) == wanted:
            return tuple(parameter is not None for parameter in term.parameters)
    raise KeyError(f"bond {atoms} is not in the expanded system")


def coordinates(positions: np.ndarray, reactive: ReactiveMap) -> dict[str, float]:
    index = reactive.topology_index
    oxygen = positions[index["nucleophile_o"]]
    phosphorus = positions[index["phosphorus"]]
    sulfur = positions[index["sulfur"]]
    hydrogen = positions[index["transferred_h"]]
    aspartate = positions[index["asp_od1"]]
    r_op = float(np.linalg.norm(oxygen - phosphorus))
    r_ps = float(np.linalg.norm(sulfur - phosphorus))
    x_proton = float(
        np.linalg.norm(hydrogen - aspartate) - np.linalg.norm(hydrogen - oxygen)
    )
    return {"r_op": r_op, "r_ps": r_ps, "x_proton": x_proton}


def lambda_schedule(reactive: ReactiveMap, windows_per_edge: int) -> list[tuple[str, np.ndarray]]:
    if windows_per_edge < 2:
        raise ValueError("each edge needs at least its two endpoints")
    names = {name: index for index, name in enumerate(STATE_NAMES)}
    schedule: list[tuple[str, np.ndarray]] = []
    for left, right in reactive.edges:
        label = f"{left}__{right}"
        for weight in np.linspace(1.0, 0.0, windows_per_edge):
            lambdas = np.zeros(4, dtype=np.float64)
            lambdas[names[left]] = float(weight)
            lambdas[names[right]] = float(1.0 - weight)
            schedule.append((label, lambdas))
    return schedule


def select_platform(requested: str) -> tuple[str, str | None]:
    import openmm

    available = {
        openmm.Platform.getPlatform(index).getName()
        for index in range(openmm.Platform.getNumPlatforms())
    }
    order = [requested] if requested != "auto" else ["CUDA", "HIP", "OpenCL", "CPU"]
    errors: list[str] = []
    for name in order:
        if name not in available:
            errors.append(f"{name} is not installed")
            continue
        try:
            platform = openmm.Platform.getPlatformByName(name)
            probe = openmm.System()
            probe.addParticle(1.0)
            integrator = openmm.VerletIntegrator(0.001)
            context = openmm.Context(probe, integrator, platform)
            del context, integrator
            reason = "; ".join(errors) if errors else None
            return name, reason
        except openmm.OpenMMException as exc:
            errors.append(f"{name} unavailable: {exc}")
    raise RuntimeError("; ".join(errors))


def _context_positions(engine: Any) -> np.ndarray:
    from openmm import unit

    from evb_openmm.openmm_engine import ANGSTROM_TO_NM

    state = engine.context.getState(getPositions=True)
    return (
        state.getPositions(asNumpy=True).value_in_unit(unit.nanometer) / ANGSTROM_TO_NM
    )


def check_mapping(kind: str, platform: str, charge_file: Path | None = None) -> dict[str, Any]:
    from evb_openmm.openmm_engine import MappingEngine

    built = build_system(kind, charge_file)
    selected, fallback = select_platform(platform)
    engine = MappingEngine(
        built.system,
        built.positions,
        np.asarray([1.0, 0.0, 0.0, 0.0]),
        platform=selected,
        seed=20261117,
        restraint_k_kcal_per_a2=RESTRAINT_K_KCAL_PER_A2,
        restraint_flat_radius_angstrom=RESTRAINT_FLAT_RADIUS_A,
    )
    evaluation = engine.evaluate()
    geometry = coordinates(built.positions, built.reactive)
    report = {
        "kind": kind,
        "atoms": built.system.n_atoms,
        "states": list(STATE_NAMES),
        "charge_source": built.charge_source,
        "charge_sums": list(built.charge_sums),
        "phosphorus_adjustment": built.phosphorus_adjustment,
        "proton_repairs": built.proton_repairs,
        "platform": selected,
        "platform_fallback": fallback,
        "reactant_state_energies_kcal_mol": evaluation.state_energies.tolist(),
        "geometry_angstrom": geometry,
        "positional_restraint_kcal_per_a2": RESTRAINT_K_KCAL_PER_A2,
        "positional_restraint_flat_radius_angstrom": RESTRAINT_FLAT_RADIUS_A,
        "restrained_heavy_atoms": engine.restrained_atoms,
        "limitations": list(built.limitations),
        "status": "mapping_check",
    }
    del engine
    return report


def run_mapping(kind: str, arguments: argparse.Namespace) -> dict[str, Any]:
    from openmm import unit

    from evb_openmm.openmm_engine import MappingEngine

    built = build_system(kind, arguments.charges)
    selected, fallback = select_platform(arguments.platform)
    schedule = lambda_schedule(built.reactive, arguments.windows_per_edge)
    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    restraint_k = arguments.restraint_k_kcal_per_a2
    pre = MappingEngine(
        built.system,
        built.positions,
        np.asarray([1.0, 0.0, 0.0, 0.0]),
        temperature_k=arguments.temperature,
        platform=selected,
        seed=arguments.seed,
        restraint_k_kcal_per_a2=restraint_k,
        restraint_flat_radius_angstrom=arguments.restraint_flat_radius_angstrom,
    )
    if arguments.minimize_iterations:
        from openmm import LocalEnergyMinimizer

        LocalEnergyMinimizer.minimize(
            pre.context, 10.0, int(arguments.minimize_iterations)
        )
    pre.context.setVelocitiesToTemperature(
        arguments.temperature * unit.kelvin, arguments.seed
    )
    pre.step(arguments.pre_equilibration_steps)
    positions_by_state = {0: _context_positions(pre)}
    del pre

    records: list[dict[str, Any]] = []
    elapsed = np.zeros(len(schedule))
    previous_edge = ""
    positions = positions_by_state[0]
    for window, (edge, lambdas) in enumerate(schedule):
        if edge != previous_edge:
            left = STATE_NAMES.index(edge.split("__")[0])
            positions = positions_by_state.get(left, positions_by_state[0])
            previous_edge = edge
        engine = MappingEngine(
            built.system,
            positions,
            lambdas,
            temperature_k=arguments.temperature,
            platform=selected,
            seed=arguments.seed + window + 1,
            restraint_positions=built.positions,
            restraint_k_kcal_per_a2=restraint_k,
            restraint_flat_radius_angstrom=arguments.restraint_flat_radius_angstrom,
        )
        engine.context.setVelocitiesToTemperature(
            arguments.temperature * unit.kelvin, arguments.seed + window + 1
        )
        started = perf_counter()
        engine.step(arguments.equilibration_steps)
        for sample in range(arguments.samples_per_window):
            engine.step(arguments.sample_interval)
            evaluation = engine.evaluate()
            geometry = coordinates(_context_positions(engine), built.reactive)
            records.append(
                {
                    "edge": edge,
                    "lambdas": lambdas.copy(),
                    "state_energies": evaluation.state_energies.copy(),
                    **geometry,
                }
            )
        positions = _context_positions(engine)
        elapsed[window] = perf_counter() - started
        del engine
        pure = np.flatnonzero(np.isclose(lambdas, 1.0))
        if len(pure) == 1:
            positions_by_state[int(pure[0])] = positions

    state_energies = np.asarray([row["state_energies"] for row in records])
    lambdas = np.asarray([row["lambdas"] for row in records])
    geometry = {name: np.asarray([row[name] for row in records]) for name in COORDINATES}
    np.savez_compressed(
        output / "samples.npz",
        state_energies_kcal_mol=state_energies,
        lambdas=lambdas,
        edges=np.asarray([row["edge"] for row in records]),
        **{f"{name}_angstrom": values for name, values in geometry.items()},
    )
    report: dict[str, Any] = {
        "kind": kind,
        "status": "sampled_awaiting_water_qmmm_calibration"
        if kind == "water"
        else "sampled_awaiting_transferred_calibration",
        "atoms": built.system.n_atoms,
        "charge_source": built.charge_source,
        "charge_sums": list(built.charge_sums),
        "phosphorus_adjustment": built.phosphorus_adjustment,
        "proton_repairs": built.proton_repairs,
        "positional_restraint_kcal_per_a2": restraint_k,
        "positional_restraint_flat_radius_angstrom": arguments.restraint_flat_radius_angstrom,
        "minimization_iterations": int(arguments.minimize_iterations),
        "platform": selected,
        "platform_fallback": fallback,
        "windows": len(schedule),
        "frames": len(records),
        "seconds_by_window": elapsed.tolist(),
        "coordinate_ranges_angstrom": {
            name: [float(values.min()), float(values.max())] for name, values in geometry.items()
        },
        "pure_state_mapping": _pure_state_summary(state_energies, lambdas),
        "limitations": list(built.limitations),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def _pure_state_summary(state_energies: np.ndarray, lambdas: np.ndarray) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for state, name in enumerate(STATE_NAMES):
        selected = np.isclose(lambdas[:, state], 1.0)
        if not np.any(selected):
            continue
        gaps = state_energies[selected] - state_energies[selected, 0:1]
        summary[name] = {
            "frames": int(np.sum(selected)),
            "mean_gap_from_reactant_kcal_mol": gaps.mean(axis=0).tolist(),
        }
    return summary


def coupling_matrix_from_geometry(
    specification: dict[str, Any],
    amplitudes: dict[str, float],
    geometry: dict[str, np.ndarray] | dict[str, float],
) -> np.ndarray:
    frames = len(next(iter(geometry.values()))) if isinstance(next(iter(geometry.values())), np.ndarray) else 1
    scalar = frames == 1 and not isinstance(next(iter(geometry.values())), np.ndarray)
    matrix = np.zeros((frames, 4, 4), dtype=np.float64)
    names = {name: index for index, name in enumerate(STATE_NAMES)}
    for item in specification["couplings"]:
        left, right = item["pair"]
        key = f"{left}__{right}"
        amplitude = float(amplitudes.get(key, 0.0))
        exponent = np.zeros(frames, dtype=np.float64)
        for name, center in item["coordinates"].items():
            values = np.asarray(geometry[name], dtype=np.float64).reshape(frames)
            displacement = values - float(center["reference"])
            exponent += float(center["mu"]) * displacement * displacement
        value = amplitude * np.exp(-exponent)
        i, j = names[left], names[right]
        matrix[:, i, j] = value
        matrix[:, j, i] = value
    return matrix[0] if scalar else matrix


def validate_reference(payload: dict[str, Any], specification: dict[str, Any]) -> None:
    if payload.get("system") != "water":
        raise ValueError("couplings are calibrated on the water reaction only")
    frames = payload.get("frames", [])
    two_number_keys = {
        "activation_free_energy_kcal_mol",
        "reaction_free_energy_kcal_mol",
        "alpha_kcal_mol",
        "coupling_kcal_mol",
    }
    if not frames:
        if two_number_keys & set(payload):
            raise ValueError(
                "two target free energies cannot identify four states and five "
                "coordinate-dependent couplings"
            )
        raise ValueError(
            "water_reference.json has no QM/MM frames; refusing to invent a barrier"
        )
    required = specification["minimum_qmmm_frames"]
    complete = [
        frame
        for frame in frames
        if frame.get("adiabatic_kcal_mol") is not None
        and frame.get("diabatic_kcal_mol") is not None
    ]
    if len(complete) < required:
        raise ValueError(
            f"need at least {required} water QM/MM frames with diabatic and "
            f"adiabatic energies; found {len(complete)}"
        )
    stacked = {name: np.asarray([float(frame[name]) for frame in complete]) for name in COORDINATES}
    if float(np.ptp(stacked["r_op"])) < 0.8 or float(np.ptp(stacked["r_ps"])) < 0.8:
        raise ValueError("QM/MM frames must span at least 0.8 Å in both r_op and r_ps")
    if float(stacked["x_proton"].min()) > -0.3 or float(stacked["x_proton"].max()) < 0.3:
        raise ValueError("QM/MM frames must cover proton positions on both water and Asp")


def _archived_fit(specification: dict[str, Any]) -> tuple[float, float]:
    rejected = specification["archived_enzyme_fit_rejected"]
    return (
        float(rejected["product_shift_kcal_mol"]),
        float(rejected["constant_coupling_kcal_mol"]),
    )


def assert_not_archived_fit(
    shifts: np.ndarray,
    amplitudes: dict[str, float],
    specification: dict[str, Any],
) -> None:
    product_shift, constant_coupling = _archived_fit(specification)
    uses_constant = any(abs(value - constant_coupling) < 1e-3 for value in amplitudes.values())
    uses_shift = abs(float(shifts[3]) - product_shift) < 1e-3
    if uses_constant and uses_shift:
        raise ValueError(
            "this calibration reproduces the archived enzyme alpha and constant Hij; "
            "those values were fit to enzyme targets and are rejected"
        )
    cap = float(specification["max_coupling_kcal_mol"])
    if any(value > cap + 1e-8 for value in amplitudes.values()):
        raise ValueError(f"a coupling amplitude exceeds the cap of {cap} kcal/mol")


def fit_water_calibration(
    reference_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    from scipy.optimize import least_squares

    specification = state_specification()
    payload = load_json(reference_path)
    validate_reference(payload, specification)
    frames = [
        frame
        for frame in payload["frames"]
        if frame.get("adiabatic_kcal_mol") is not None
        and frame.get("diabatic_kcal_mol") is not None
    ]
    diabats = np.asarray([frame["diabatic_kcal_mol"] for frame in frames], dtype=np.float64)
    targets = np.asarray([frame["adiabatic_kcal_mol"] for frame in frames], dtype=np.float64)
    geometry = {name: np.asarray([frame[name] for frame in frames]) for name in COORDINATES}
    keys = [f"{left}__{right}" for left, right in specification["edges"]]
    cap = float(specification["max_coupling_kcal_mol"])

    def residuals(parameters: np.ndarray) -> np.ndarray:
        shifts = np.zeros(4)
        shifts[1:] = parameters[:3]
        amplitudes = dict(zip(keys, parameters[3:], strict=True))
        couplings = coupling_matrix_from_geometry(specification, amplitudes, geometry)
        shifted = diabats + shifts
        hamiltonian = build_hamiltonian(shifted, couplings)
        ground = diagonalize_hamiltonian(hamiltonian).ground_energy
        return np.asarray(ground - targets)

    initial = np.asarray([0.0, 0.0, 0.0, *([8.0] * len(keys))], dtype=np.float64)
    lower = np.asarray([-200.0, -200.0, -200.0, *([0.0] * len(keys))])
    upper = np.asarray([200.0, 200.0, 200.0, *([cap] * len(keys))])
    fitted = least_squares(residuals, initial, bounds=(lower, upper), method="trf")
    shifts = np.zeros(4)
    shifts[1:] = fitted.x[:3]
    amplitudes = {key: float(value) for key, value in zip(keys, fitted.x[3:], strict=True)}
    assert_not_archived_fit(shifts, amplitudes, specification)
    rmse = float(np.sqrt(np.mean(np.square(residuals(fitted.x)))))
    charge_source = "qmmm" if (DIRECTORY / "charges_qmmm.json").exists() else "provisional_hypothesis"
    report = {
        "status": "fitted_to_qmmm_surface",
        "system": "water",
        "charge_source": charge_source,
        "prediction_allowed": charge_source == "qmmm" and rmse <= 5.0,
        "shifts_kcal_mol": shifts.tolist(),
        "amplitudes_kcal_mol": amplitudes,
        "rmse_kcal_mol": rmse,
        "n_frames": len(frames),
        "max_coupling_kcal_mol": cap,
        "optimizer_success": bool(fitted.success),
        "coupling_centers": specification["couplings"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def ground_energies(
    state_energies: np.ndarray,
    geometry: dict[str, np.ndarray],
    calibration: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    specification = state_specification()
    shifts = np.asarray(calibration["shifts_kcal_mol"], dtype=np.float64)
    amplitudes = {str(key): float(value) for key, value in calibration["amplitudes_kcal_mol"].items()}
    assert_not_archived_fit(shifts, amplitudes, specification)
    couplings = coupling_matrix_from_geometry(specification, amplitudes, geometry)
    hamiltonian = build_hamiltonian(state_energies, couplings, shifts)
    result = diagonalize_hamiltonian(hamiltonian)
    return np.asarray(result.ground_energy), np.asarray(result.ground_coefficients)


def predict_from_samples(samples_path: Path, calibration_path: Path, output_path: Path) -> dict[str, Any]:
    calibration = load_json(calibration_path)
    if calibration.get("system") != "water" or calibration.get("status") != "fitted_to_qmmm_surface":
        raise ValueError("enzyme prediction requires a completed water QM/MM calibration")
    samples = np.load(samples_path)
    geometry = {name: samples[f"{name}_angstrom"] for name in COORDINATES}
    ground, coefficients = ground_energies(
        samples["state_energies_kcal_mol"], geometry, calibration
    )
    associative = coefficients[:, 1] ** 2
    dissociative = coefficients[:, 2] ** 2
    report = {
        "status": "enzyme_prediction" if calibration.get("prediction_allowed") else "hypothesis",
        "calibration_rmse_kcal_mol": calibration["rmse_kcal_mol"],
        "charge_source": calibration["charge_source"],
        "frames": int(len(ground)),
        "mean_associative_weight": float(np.mean(associative)),
        "mean_dissociative_weight": float(np.mean(dissociative)),
        "ground_energy_range_kcal_mol": [float(np.min(ground)), float(np.max(ground))],
        "limitations": [
            "weights are populations of the sampled windows, not a converged free-energy profile",
            "Q6 spherical boundary restraints are not implemented",
            "full Q6 local-reaction-field Taylor terms are not implemented",
            "the water calibration was transferred and not refit on the enzyme",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def select_qmmm_frames(samples_path: Path, output_path: Path, count: int) -> dict[str, Any]:
    samples = np.load(samples_path)
    geometry = np.column_stack([samples[f"{name}_angstrom"] for name in COORDINATES])
    scale = np.std(geometry, axis=0)
    scale[scale < 1e-8] = 1.0
    standardized = (geometry - geometry.mean(axis=0)) / scale
    chosen = [int(np.lexsort(standardized.T)[0])]
    while len(chosen) < min(count, len(standardized)):
        distances = np.min(
            np.linalg.norm(standardized[:, None, :] - standardized[chosen][None, :, :], axis=2),
            axis=1,
        )
        distances[chosen] = -1.0
        chosen.append(int(np.argmax(distances)))
    frames = []
    for index in chosen:
        frames.append(
            {
                "sample_index": index,
                "r_op": float(geometry[index, 0]),
                "r_ps": float(geometry[index, 1]),
                "x_proton": float(geometry[index, 2]),
                "diabatic_kcal_mol": samples["state_energies_kcal_mol"][index].tolist(),
                "adiabatic_kcal_mol": None,
            }
        )
    payload = {
        "system": "water",
        "source": "",
        "frames": frames,
        "instructions": (
            "Replace adiabatic_kcal_mol with the water QM/MM ground-state energy "
            "at this geometry, set source, and save as water_reference.json. "
            "Diabatic energies are the classical four-state values and can be "
            "replaced by QM/MM diabatic energies for the same four valence states."
        ),
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"frames": len(frames), "output": str(output_path)}


def add_run_arguments(parser: argparse.ArgumentParser, default_output: Path) -> None:
    parser.add_argument("--platform", default="auto")
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--windows-per-edge", type=int, default=5)
    parser.add_argument("--pre-equilibration-steps", type=int, default=200)
    parser.add_argument(
        "--minimize-iterations",
        type=int,
        default=0,
        help="energy-minimization iterations before dynamics; use this when the prepared coordinates contain steric clashes",
    )
    parser.add_argument("--equilibration-steps", type=int, default=50)
    parser.add_argument("--samples-per-window", type=int, default=2)
    parser.add_argument("--sample-interval", type=int, default=20)
    parser.add_argument("--charges", type=Path, default=None)
    parser.add_argument(
        "--restraint-k-kcal-per-a2",
        type=float,
        default=RESTRAINT_K_KCAL_PER_A2,
        help="flat-bottom restraint on heavy atoms, applied outside the free radius; 0 disables it",
    )
    parser.add_argument(
        "--restraint-flat-radius-angstrom",
        type=float,
        default=RESTRAINT_FLAT_RADIUS_A,
    )
    parser.add_argument("--output", type=Path, default=default_output)
