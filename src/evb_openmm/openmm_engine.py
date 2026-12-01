"""Single-context OpenMM implementation of Q6-style mapping dynamics."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from .model import (
    Boundary,
    Electrostatics,
    EVBSystem,
    LJType,
    canonical_pair,
    validate_positions,
)
from .reference import _lj_coefficients

KCAL_TO_KJ = 4.184
ANGSTROM_TO_NM = 0.1
COULOMB_Q_TO_OPENMM = KCAL_TO_KJ * ANGSTROM_TO_NM
COMMON_FORCE_GROUP = 31


class OpenMMUnavailableError(ImportError):
    pass


def _openmm() -> tuple[Any, Any]:
    try:
        import openmm
        from openmm import unit
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise OpenMMUnavailableError(
            "OpenMM is optional; install evb-openmm[openmm] to use the GPU engine"
        ) from exc
    return openmm, unit


def _lambda_names(n_states: int) -> list[str]:
    return [f"lambda_{state}" for state in range(n_states)]


def _weighted(terms: Iterable[str], names: list[str]) -> str:
    return "+".join(f"{weight}*({term})" for weight, term in zip(names, terms, strict=True))


def _add_globals(force: Any, system: EVBSystem) -> None:
    for state, name in enumerate(_lambda_names(system.n_states)):
        force.addGlobalParameter(name, 1.0 if state == 0 else 0.0)
        force.addEnergyParameterDerivative(name)


def _reaction_field_constants(system: EVBSystem, cutoff_nm: float) -> tuple[float, float]:
    epsilon = system.nonbonded.dielectric
    epsilon_rf = system.nonbonded.reaction_field_dielectric
    k_rf = (epsilon_rf - epsilon) / ((2.0 * epsilon_rf + epsilon) * cutoff_nm**3)
    c_rf = 3.0 * epsilon_rf / ((2.0 * epsilon_rf + epsilon) * cutoff_nm)
    return k_rf, c_rf


def _coulomb_term(
    system: EVBSystem,
    charge_product: str,
    *,
    use_lrf: bool,
    cutoff_nm: float | None,
    scale: float = 1.0,
) -> str:
    prefactor = (
        system.nonbonded.coulomb_constant
        * COULOMB_Q_TO_OPENMM
        * scale
        / system.nonbonded.dielectric
    )
    if use_lrf and cutoff_nm is not None:
        k_rf, c_rf = _reaction_field_constants(system, cutoff_nm)
        return (
            f"{prefactor}*{charge_product}*(1/r+{k_rf}*r^2-{c_rf})"
            f"*step({cutoff_nm}-r)"
        )
    term = f"{prefactor}*{charge_product}/r"
    return term if cutoff_nm is None else f"({term})*step({cutoff_nm}-r)"


def _normal_lj_term(system: EVBSystem, state: int) -> str:
    if system.nonbonded.combination_rule == "geometric":
        return f"a{state}1*a{state}2/r^12-b{state}1*b{state}2/r^6"
    return (
        f"4*sqrt(e{state}1*e{state}2)"
        f"*(((s{state}1+s{state}2)/(2*r))^12-((s{state}1+s{state}2)/(2*r))^6)"
    )


def _common_lj_term(system: EVBSystem) -> str:
    if system.nonbonded.combination_rule == "geometric":
        return "a1*a2/r^12-b1*b2/r^6"
    return "4*sqrt(e1*e2)*(((s1+s2)/(2*r))^12-((s1+s2)/(2*r))^6)"


def _sigma_epsilon(lj: LJType) -> tuple[float, float]:
    if lj.a <= 0 or lj.b <= 0:
        return 0.0, 0.0
    sigma_angstrom = (lj.a / lj.b) ** (1.0 / 3.0)
    epsilon_kcal = lj.b**4 / (4.0 * lj.a * lj.a)
    return sigma_angstrom * ANGSTROM_TO_NM, epsilon_kcal * KCAL_TO_KJ


def _pair_sigma_epsilon(c12: float, c6: float) -> tuple[float, float]:
    if c12 <= 0 or c6 <= 0:
        return 1.0, 0.0
    sigma = (c12 / c6) ** (1.0 / 6.0) * ANGSTROM_TO_NM
    epsilon = c6 * c6 / (4.0 * c12) * KCAL_TO_KJ
    return sigma, epsilon


def _uses_standard_common_environment(system: EVBSystem) -> bool:
    environment_count = system.n_atoms - len(system.q_atoms)
    return (
        environment_count > 1
        and system.nonbonded.combination_rule == "arithmetic"
        and system.nonbonded.electrostatics is Electrostatics.CUTOFF
    )


def _add_standard_environment_nonbonded(
    omm_system: Any,
    system: EVBSystem,
    env_atoms: set[int],
    common_special: set[tuple[int, int]],
    all_exclusions: set[tuple[int, int]],
    lj_map: dict[str, LJType],
) -> None:
    """Use OpenMM's optimized kernel for a state-invariant LB environment."""

    openmm, _ = _openmm()
    force = openmm.NonbondedForce()
    force.setName("EVB common environment (optimized)")
    for atom in system.atoms:
        if atom.index in env_atoms:
            sigma, epsilon = _sigma_epsilon(lj_map[atom.lj_types[0]])
            force.addParticle(atom.charges[0], sigma, epsilon)
        else:
            force.addParticle(0.0, 1.0, 0.0)

    for i, j in sorted(all_exclusions):
        if (i, j) not in common_special:
            force.addException(i, j, 0.0, 1.0, 0.0)
            continue
        if (i, j) in system.exclusions[0]:
            force.addException(i, j, 0.0, 1.0, 0.0)
            continue
        pair14 = (i, j) in system.pairs14[0]
        first = lj_map[system.atoms[i].lj_types[0]]
        second = lj_map[system.atoms[j].lj_types[0]]
        c12, c6 = _lj_coefficients(
            first, second, pair14, system.nonbonded.combination_rule
        )
        sigma, epsilon = _pair_sigma_epsilon(c12, c6)
        scale = system.nonbonded.el14_scale if pair14 else 1.0
        charge_product = system.atoms[i].charges[0] * system.atoms[j].charges[0] * scale
        force.addException(i, j, charge_product, sigma, epsilon)

    cutoff = system.nonbonded.cutoff
    if cutoff is None:
        force.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    else:
        method = (
            openmm.NonbondedForce.CutoffPeriodic
            if system.boundary is Boundary.PERIODIC
            else openmm.NonbondedForce.CutoffNonPeriodic
        )
        force.setNonbondedMethod(method)
        force.setCutoffDistance(cutoff * ANGSTROM_TO_NM)
        # epsilon_rf=1 gives plain Coulomb forces plus a constant -q_i*q_j/rc.
        force.setReactionFieldDielectric(1.0)
    force.setForceGroup(COMMON_FORCE_GROUP)
    omm_system.addForce(force)

    if cutoff is not None:
        charges = np.asarray([system.atoms[index].charges[0] for index in env_atoms])
        regular_pair_charge = 0.5 * (float(np.sum(charges)) ** 2 - float(charges @ charges))
        regular_pair_charge -= sum(
            system.atoms[i].charges[0] * system.atoms[j].charges[0]
            for i, j in common_special
        )
        shift_kcal = (
            system.nonbonded.coulomb_constant
            * regular_pair_charge
            / (system.nonbonded.dielectric * cutoff)
        )
        if abs(shift_kcal) > 1e-14:
            correction = openmm.CustomExternalForce(str(shift_kcal * KCAL_TO_KJ))
            correction.addParticle(next(iter(env_atoms)), [])
            correction.setForceGroup(COMMON_FORCE_GROUP)
            omm_system.addForce(correction)


def _add_bonded_forces(omm_system: Any, system: EVBSystem) -> None:
    openmm, _ = _openmm()
    lambdas = _lambda_names(system.n_states)
    optimize_common = _uses_standard_common_environment(system)

    if system.bonds:
        variable_bonds = list(system.bonds)
        if optimize_common:
            common_harmonic = openmm.HarmonicBondForce()
            common_morse = openmm.CustomBondForce(
                "D*(1-exp(-alpha*(r-r0)))^2"
            )
            for name in ("D", "alpha", "r0"):
                common_morse.addPerBondParameter(name)
            variable_bonds = []
            for term in system.bonds:
                parameter = term.parameters[0]
                if all(item == parameter for item in term.parameters):
                    if parameter is None:
                        continue
                    if parameter.morse_depth is None:
                        common_harmonic.addBond(
                            *term.atoms,
                            parameter.equilibrium * ANGSTROM_TO_NM,
                            parameter.force_constant
                            * KCAL_TO_KJ
                            / ANGSTROM_TO_NM**2,
                        )
                    else:
                        depth = parameter.morse_depth * KCAL_TO_KJ
                        k = (
                            parameter.force_constant
                            * KCAL_TO_KJ
                            / ANGSTROM_TO_NM**2
                        )
                        common_morse.addBond(
                            *term.atoms,
                            (
                                depth,
                                float(np.sqrt(k / (2.0 * depth))),
                                parameter.equilibrium * ANGSTROM_TO_NM,
                            ),
                        )
                else:
                    variable_bonds.append(term)
            if common_harmonic.getNumBonds():
                common_harmonic.setUsesPeriodicBoundaryConditions(
                    system.boundary is Boundary.PERIODIC
                )
                common_harmonic.setForceGroup(COMMON_FORCE_GROUP)
                omm_system.addForce(common_harmonic)
            if common_morse.getNumBonds():
                common_morse.setUsesPeriodicBoundaryConditions(
                    system.boundary is Boundary.PERIODIC
                )
                common_morse.setForceGroup(COMMON_FORCE_GROUP)
                omm_system.addForce(common_morse)

    if system.bonds and variable_bonds:
        terms = [
            f"(1-morse{s})*0.5*k{s}*(r-r0{s})^2"
            f"+morse{s}*D{s}*(1-exp(-alpha{s}*(r-r0{s})))^2"
            for s in range(system.n_states)
        ]
        force = openmm.CustomBondForce(_weighted(terms, lambdas))
        _add_globals(force, system)
        for state in range(system.n_states):
            for name in ("k", "r0", "morse", "D", "alpha"):
                force.addPerBondParameter(f"{name}{state}")
        for term in variable_bonds:
            parameters: list[float] = []
            for parameter in term.parameters:
                if parameter is None:
                    parameters.extend((0.0, 0.1, 0.0, 1.0, 0.0))
                elif parameter.morse_depth is None:
                    parameters.extend(
                        (
                            parameter.force_constant * KCAL_TO_KJ / ANGSTROM_TO_NM**2,
                            parameter.equilibrium * ANGSTROM_TO_NM,
                            0.0,
                            1.0,
                            0.0,
                        )
                    )
                else:
                    depth = parameter.morse_depth * KCAL_TO_KJ
                    k = parameter.force_constant * KCAL_TO_KJ / ANGSTROM_TO_NM**2
                    parameters.extend(
                        (
                            k,
                            parameter.equilibrium * ANGSTROM_TO_NM,
                            1.0,
                            depth,
                            float(np.sqrt(k / (2.0 * depth))),
                        )
                    )
            force.addBond(*term.atoms, parameters)
        force.setUsesPeriodicBoundaryConditions(system.boundary is Boundary.PERIODIC)
        omm_system.addForce(force)

    if system.angles:
        variable_angles = list(system.angles)
        if optimize_common:
            common_angles = openmm.HarmonicAngleForce()
            variable_angles = []
            for term in system.angles:
                parameter = term.parameters[0]
                if all(item == parameter for item in term.parameters):
                    if parameter is not None:
                        common_angles.addAngle(
                            *term.atoms,
                            parameter.equilibrium,
                            parameter.force_constant * KCAL_TO_KJ,
                        )
                else:
                    variable_angles.append(term)
            if common_angles.getNumAngles():
                common_angles.setUsesPeriodicBoundaryConditions(
                    system.boundary is Boundary.PERIODIC
                )
                common_angles.setForceGroup(COMMON_FORCE_GROUP)
                omm_system.addForce(common_angles)

    if system.angles and variable_angles:
        force = openmm.CustomAngleForce(
            _weighted(
                [f"0.5*k{s}*(theta-theta0{s})^2" for s in range(system.n_states)],
                lambdas,
            )
        )
        _add_globals(force, system)
        for state in range(system.n_states):
            force.addPerAngleParameter(f"k{state}")
            force.addPerAngleParameter(f"theta0{state}")
        for term in variable_angles:
            parameters = [
                value
                for parameter in term.parameters
                for value in (
                    0.0 if parameter is None else parameter.force_constant * KCAL_TO_KJ,
                    0.0 if parameter is None else parameter.equilibrium,
                )
            ]
            force.addAngle(*term.atoms, parameters)
        force.setUsesPeriodicBoundaryConditions(system.boundary is Boundary.PERIODIC)
        omm_system.addForce(force)

    all_torsions = (*system.torsions, *system.impropers)
    if all_torsions:
        variable_torsions = list(all_torsions)
        if optimize_common:
            common_torsions = openmm.PeriodicTorsionForce()
            variable_torsions = []
            for term in all_torsions:
                parameter = term.parameters[0]
                if all(item == parameter for item in term.parameters):
                    if parameter is not None:
                        common_torsions.addTorsion(
                            *term.atoms,
                            abs(parameter.periodicity),
                            parameter.phase
                            - parameter.periodicity * np.pi,
                            parameter.force_constant
                            * KCAL_TO_KJ
                            / parameter.paths,
                        )
                else:
                    variable_torsions.append(term)
            if common_torsions.getNumTorsions():
                common_torsions.setUsesPeriodicBoundaryConditions(
                    system.boundary is Boundary.PERIODIC
                )
                common_torsions.setForceGroup(COMMON_FORCE_GROUP)
                omm_system.addForce(common_torsions)

    if all_torsions and variable_torsions:
        force = openmm.CustomTorsionForce(
            _weighted(
                [
                    f"k{s}/paths{s}*(1+cos(periodicity{s}*(theta+3.141592653589793)-phase{s}))"
                    for s in range(system.n_states)
                ],
                lambdas,
            )
        )
        _add_globals(force, system)
        for state in range(system.n_states):
            for name in ("k", "periodicity", "phase", "paths"):
                force.addPerTorsionParameter(f"{name}{state}")
        for term in variable_torsions:
            parameters = [
                value
                for parameter in term.parameters
                for value in (
                    0.0 if parameter is None else parameter.force_constant * KCAL_TO_KJ,
                    1.0 if parameter is None else float(parameter.periodicity),
                    0.0 if parameter is None else parameter.phase,
                    1.0 if parameter is None else parameter.paths,
                )
            ]
            force.addTorsion(*term.atoms, parameters)
        force.setUsesPeriodicBoundaryConditions(system.boundary is Boundary.PERIODIC)
        omm_system.addForce(force)


def _reactive_nonbonded_categories(
    system: EVBSystem,
) -> list[tuple[set[int], set[int], float | None, bool]]:
    all_atoms = set(range(system.n_atoms))
    q_atoms = set(system.q_atoms)
    env_atoms = all_atoms - q_atoms
    use_lrf = system.nonbonded.electrostatics is Electrostatics.Q6_LRF
    categories: list[tuple[set[int], set[int], float | None, bool]] = []
    if q_atoms and env_atoms:
        categories.append(
            (
                q_atoms,
                env_atoms,
                system.nonbonded.q_cutoff or system.nonbonded.cutoff,
                use_lrf,
            )
        )
    return categories


def _add_nonbonded_forces(omm_system: Any, system: EVBSystem) -> None:
    openmm, _ = _openmm()
    lambdas = _lambda_names(system.n_states)
    lj_map = system.lj_type_map()
    special_pairs = set().union(*system.exclusions, *system.pairs14, system.soft_pairs)
    q_atoms = set(system.q_atoms)
    env_atoms = set(range(system.n_atoms)) - q_atoms
    common_special = {pair for pair in special_pairs if set(pair) <= env_atoms}
    q_pairs = {
        canonical_pair(i, j)
        for i in q_atoms
        for j in q_atoms
        if i < j
    }
    reactive_special = (special_pairs - common_special) | q_pairs
    nonbonded_exclusions = common_special | reactive_special
    optimized_common = _uses_standard_common_environment(system)

    # Protein-protein, protein-solvent, and solvent-solvent interactions are
    # state invariant in Q6. Evaluate this dominant term once, rather than once
    # per diabatic state.
    if optimized_common:
        _add_standard_environment_nonbonded(
            omm_system,
            system,
            env_atoms,
            common_special,
            nonbonded_exclusions,
            lj_map,
        )
    elif len(env_atoms) > 1:
        cutoff_angstrom = system.nonbonded.cutoff
        cutoff_nm = None if cutoff_angstrom is None else cutoff_angstrom * ANGSTROM_TO_NM
        use_lrf = system.nonbonded.electrostatics is Electrostatics.Q6_LRF
        common_expression = (
            _coulomb_term(
                system,
                "q1*q2",
                use_lrf=use_lrf,
                cutoff_nm=cutoff_nm,
            )
            + "+"
            + _common_lj_term(system)
        )
        lambda_sum = "+".join(lambdas)
        common_force = openmm.CustomNonbondedForce(
            f"({lambda_sum})*({common_expression})"
        )
        _add_globals(common_force, system)
        common_force.addPerParticleParameter("q")
        if system.nonbonded.combination_rule == "geometric":
            common_force.addPerParticleParameter("a")
            common_force.addPerParticleParameter("b")
        else:
            common_force.addPerParticleParameter("s")
            common_force.addPerParticleParameter("e")
        for atom in system.atoms:
            lj = lj_map[atom.lj_types[0]]
            parameters = [atom.charges[0]]
            if system.nonbonded.combination_rule == "geometric":
                parameters.extend(
                    (
                        lj.a * np.sqrt(KCAL_TO_KJ * ANGSTROM_TO_NM**12),
                        lj.b * np.sqrt(KCAL_TO_KJ * ANGSTROM_TO_NM**6),
                    )
                )
            else:
                parameters.extend(_sigma_epsilon(lj))
            common_force.addParticle(parameters)
        for i, j in sorted(nonbonded_exclusions):
            common_force.addExclusion(i, j)
        common_force.addInteractionGroup(env_atoms, env_atoms)
        if cutoff_nm is None:
            common_force.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        else:
            method = (
                openmm.CustomNonbondedForce.CutoffPeriodic
                if system.boundary is Boundary.PERIODIC
                else openmm.CustomNonbondedForce.CutoffNonPeriodic
            )
            common_force.setNonbondedMethod(method)
            common_force.setCutoffDistance(cutoff_nm)
        common_force.setForceGroup(COMMON_FORCE_GROUP)
        omm_system.addForce(common_force)

    for group_a, group_b, cutoff_angstrom, use_lrf in _reactive_nonbonded_categories(system):
        cutoff_nm = None if cutoff_angstrom is None else cutoff_angstrom * ANGSTROM_TO_NM
        state_terms = [
            _coulomb_term(
                system,
                f"q{state}1*q{state}2",
                use_lrf=use_lrf,
                cutoff_nm=cutoff_nm,
            )
            + "+"
            + _normal_lj_term(system, state)
            for state in range(system.n_states)
        ]
        force = openmm.CustomNonbondedForce(_weighted(state_terms, lambdas))
        _add_globals(force, system)
        for state in range(system.n_states):
            force.addPerParticleParameter(f"q{state}")
            if system.nonbonded.combination_rule == "geometric":
                force.addPerParticleParameter(f"a{state}")
                force.addPerParticleParameter(f"b{state}")
            else:
                force.addPerParticleParameter(f"s{state}")
                force.addPerParticleParameter(f"e{state}")
        for atom in system.atoms:
            parameters: list[float] = []
            for state in range(system.n_states):
                parameters.append(atom.charges[state])
                lj = lj_map[atom.lj_types[state]]
                if system.nonbonded.combination_rule == "geometric":
                    parameters.extend(
                        (
                            lj.a * np.sqrt(KCAL_TO_KJ * ANGSTROM_TO_NM**12),
                            lj.b * np.sqrt(KCAL_TO_KJ * ANGSTROM_TO_NM**6),
                        )
                    )
                else:
                    parameters.extend(_sigma_epsilon(lj))
            force.addParticle(parameters)
        for i, j in sorted(nonbonded_exclusions):
            force.addExclusion(i, j)
        force.addInteractionGroup(group_a, group_b)
        if cutoff_nm is None:
            force.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        else:
            method = (
                openmm.CustomNonbondedForce.CutoffPeriodic
                if system.boundary is Boundary.PERIODIC
                else openmm.CustomNonbondedForce.CutoffNonPeriodic
            )
            force.setNonbondedMethod(method)
            force.setCutoffDistance(cutoff_nm)
        omm_system.addForce(force)

    common_correction_pairs = [
        pair
        for pair in sorted(common_special)
        if pair not in system.exclusions[0]
    ]
    if common_correction_pairs and not optimized_common:
        cutoff = system.nonbonded.cutoff
        cutoff_nm = 1.0e6 if cutoff is None else cutoff * ANGSTROM_TO_NM
        common_correction = openmm.CustomBondForce(
            f"({'+'.join(lambdas)})*active*step({cutoff_nm}-r)"
            f"*({system.nonbonded.coulomb_constant * COULOMB_Q_TO_OPENMM}"
            f"*qq/{system.nonbonded.dielectric}/r"
            "+(1-soft)*(c12/r^12-c6/r^6)+soft*soft_c*exp(-soft_alpha*r))"
        )
        _add_globals(common_correction, system)
        for name in ("active", "qq", "c12", "c6", "soft", "soft_c", "soft_alpha"):
            common_correction.addPerBondParameter(name)
        for i, j in common_correction_pairs:
            pair14 = (i, j) in system.pairs14[0]
            first = lj_map[system.atoms[i].lj_types[0]]
            second = lj_map[system.atoms[j].lj_types[0]]
            c12, c6 = _lj_coefficients(
                first, second, pair14, system.nonbonded.combination_rule
            )
            soft = (i, j) in system.soft_pairs
            scale = system.nonbonded.el14_scale if pair14 else 1.0
            common_correction.addBond(
                i,
                j,
                (
                    1.0,
                    system.atoms[i].charges[0] * system.atoms[j].charges[0] * scale,
                    c12 * KCAL_TO_KJ * ANGSTROM_TO_NM**12,
                    c6 * KCAL_TO_KJ * ANGSTROM_TO_NM**6,
                    float(soft),
                    first.soft_c * second.soft_c * KCAL_TO_KJ,
                    first.soft_alpha * second.soft_alpha / ANGSTROM_TO_NM,
                ),
            )
        common_correction.setForceGroup(COMMON_FORCE_GROUP)
        common_correction.setUsesPeriodicBoundaryConditions(
            system.boundary is Boundary.PERIODIC
        )
        omm_system.addForce(common_correction)

    correction_pairs = [
        pair
        for pair in sorted(reactive_special)
        if any(pair not in system.exclusions[state] for state in range(system.n_states))
    ]
    if correction_pairs:
        correction_terms: list[str] = []
        for state in range(system.n_states):
            # State-specific cutoff is applied per pair through a parameter.
            correction_terms.append(
                f"active{state}*step(rc{state}-r)"
                f"*({system.nonbonded.coulomb_constant * COULOMB_Q_TO_OPENMM}"
                f"*qq{state}/{system.nonbonded.dielectric}/r"
                f"+(1-soft{state})*(c12_{state}/r^12-c6_{state}/r^6)"
                f"+soft{state}*soft_c{state}*exp(-soft_alpha{state}*r))"
            )
        force = openmm.CustomBondForce(_weighted(correction_terms, lambdas))
        _add_globals(force, system)
        for state in range(system.n_states):
            for name in (
                "active",
                "rc",
                "qq",
                "c12_",
                "c6_",
                "soft",
                "soft_c",
                "soft_alpha",
            ):
                force.addPerBondParameter(f"{name}{state}")
        for i, j in correction_pairs:
            pair = canonical_pair(i, j)
            parameters: list[float] = []
            for state in range(system.n_states):
                active = pair not in system.exclusions[state]
                pair14 = pair in system.pairs14[state]
                first = lj_map[system.atoms[i].lj_types[state]]
                second = lj_map[system.atoms[j].lj_types[state]]
                c12, c6 = _lj_coefficients(
                    first, second, pair14, system.nonbonded.combination_rule
                )
                soft = pair in system.soft_pairs
                cutoff = (
                    system.nonbonded.q_cutoff
                    if {i, j} <= system.q_atoms
                    else system.nonbonded.cutoff
                )
                rc_nm = 1.0e6 if cutoff is None else cutoff * ANGSTROM_TO_NM
                scale = system.nonbonded.el14_scale if pair14 else 1.0
                parameters.extend(
                    (
                        float(active),
                        rc_nm,
                        system.atoms[i].charges[state]
                        * system.atoms[j].charges[state]
                        * scale,
                        c12 * KCAL_TO_KJ * ANGSTROM_TO_NM**12,
                        c6 * KCAL_TO_KJ * ANGSTROM_TO_NM**6,
                        float(soft),
                        first.soft_c * second.soft_c * KCAL_TO_KJ,
                        first.soft_alpha * second.soft_alpha / ANGSTROM_TO_NM,
                    )
                )
            force.addBond(i, j, parameters)
        force.setUsesPeriodicBoundaryConditions(system.boundary is Boundary.PERIODIC)
        omm_system.addForce(force)


def _add_heavy_atom_restraints(
    omm_system: Any,
    system: EVBSystem,
    positions_angstrom: np.ndarray,
    k_kcal_per_angstrom2: float,
    flat_radius_angstrom: float = 0.5,
) -> int:
    """Flat-bottom harmonic restraints on non-hydrogen atoms.

    Motion inside ``flat_radius_angstrom`` of the prepared coordinates is free.
    Beyond that radius the force constant holds atoms that would otherwise
    diffuse out of the reactive cluster.
    """

    if k_kcal_per_angstrom2 < 0 or flat_radius_angstrom < 0:
        raise ValueError("positional restraint parameters cannot be negative")
    if k_kcal_per_angstrom2 == 0:
        return 0
    openmm, _ = _openmm()
    force = openmm.CustomExternalForce(
        "0.5*k*max(0, sqrt((x-x0)^2+(y-y0)^2+(z-z0)^2)-r0)^2"
    )
    force.addPerParticleParameter("k")
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")
    force.addPerParticleParameter("r0")
    # 0.5*k_kcal*r_A^2 = 0.5*(k_kcal*100*kJ/kcal)*r_nm^2.
    k_openmm = k_kcal_per_angstrom2 * 100.0 * KCAL_TO_KJ
    radius_nm = flat_radius_angstrom * ANGSTROM_TO_NM
    restrained = 0
    for atom in system.atoms:
        if atom.mass <= 1.5:
            continue
        x, y, z = positions_angstrom[atom.index] * ANGSTROM_TO_NM
        force.addParticle(
            atom.index,
            [k_openmm, float(x), float(y), float(z), radius_nm],
        )
        restrained += 1
    if restrained:
        omm_system.addForce(force)
    return restrained


def build_openmm_system(system: EVBSystem) -> Any:
    """Build one OpenMM System whose global lambdas select a mapping window."""

    openmm, _ = _openmm()
    if system.nonbonded.electrostatics is Electrostatics.PME:
        raise ValueError("PME changes the model and is available only through experimental.py")
    omm_system = openmm.System()
    for atom in system.atoms:
        omm_system.addParticle(atom.mass)
    if system.boundary is Boundary.PERIODIC:
        assert system.box_vectors is not None
        vectors_nm = np.asarray(system.box_vectors) * ANGSTROM_TO_NM
        omm_system.setDefaultPeriodicBoxVectors(
            *(openmm.Vec3(*vector) for vector in vectors_nm)
        )
    _add_bonded_forces(omm_system, system)
    _add_nonbonded_forces(omm_system, system)

    if any(system.state_shifts):
        lambdas = _lambda_names(system.n_states)
        expression = _weighted(
            [str(shift * KCAL_TO_KJ) for shift in system.state_shifts], lambdas
        )
        force = openmm.CustomCVForce(expression)
        _add_globals(force, system)
        omm_system.addForce(force)
    return omm_system


@dataclass(frozen=True, slots=True)
class OpenMMEvaluation:
    mapping_energy: float
    forces: np.ndarray
    state_energies: np.ndarray


class MappingEngine:
    """Own an OpenMM Context without synchronizing during integration."""

    def __init__(
        self,
        system: EVBSystem,
        positions: npt.ArrayLike,
        lambdas: npt.ArrayLike,
        *,
        temperature_k: float = 300.0,
        timestep_fs: float = 1.0,
        friction_per_ps: float = 1.0,
        platform: str | None = None,
        precision: str = "mixed",
        seed: int = 20261117,
        restraint_positions: npt.ArrayLike | None = None,
        restraint_k_kcal_per_a2: float = 0.0,
        restraint_flat_radius_angstrom: float = 0.5,
        configure_openmm: Callable[[Any], None] | None = None,
    ) -> None:
        openmm, unit = _openmm()
        self.model = system
        self._unweighted_common_environment = _uses_standard_common_environment(system)
        self.system = build_openmm_system(system)
        reference = (
            validate_positions(system, positions)
            if restraint_positions is None
            else validate_positions(system, restraint_positions)
        )
        self.restrained_atoms = _add_heavy_atom_restraints(
            self.system,
            system,
            reference,
            restraint_k_kcal_per_a2,
            restraint_flat_radius_angstrom,
        )
        if configure_openmm is not None:
            configure_openmm(self.system)
        self.integrator = openmm.LangevinMiddleIntegrator(
            temperature_k * unit.kelvin,
            friction_per_ps / unit.picosecond,
            timestep_fs * unit.femtosecond,
        )
        self.integrator.setRandomNumberSeed(seed)
        properties: dict[str, str] = {}
        try:
            if platform is not None:
                selected = openmm.Platform.getPlatformByName(platform)
                if platform in {"CUDA", "OpenCL", "HIP"}:
                    properties["Precision"] = precision
                self.context = openmm.Context(
                    self.system, self.integrator, selected, properties
                )
            else:
                self.context = openmm.Context(self.system, self.integrator)
        except openmm.OpenMMException as exc:
            requested = platform or "default"
            raise RuntimeError(
                f"OpenMM could not initialize the {requested!r} platform: {exc}"
            ) from exc
        xyz = validate_positions(system, positions)
        self.context.setPositions(xyz * ANGSTROM_TO_NM * unit.nanometer)
        self.set_lambdas(lambdas)

    def set_lambdas(self, lambdas: npt.ArrayLike) -> None:
        values = np.asarray(lambdas, dtype=np.float64)
        if values.shape != (self.model.n_states,):
            raise ValueError(f"lambdas must have shape ({self.model.n_states},)")
        if self._unweighted_common_environment and not np.isclose(
            np.sum(values), 1.0, atol=1e-12
        ):
            raise ValueError(
                "optimized arithmetic environment forces require lambdas that sum to one"
            )
        for name, value in zip(_lambda_names(self.model.n_states), values, strict=True):
            self.context.setParameter(name, float(value))

    def step(self, steps: int) -> None:
        if steps < 0:
            raise ValueError("steps must be non-negative")
        self.integrator.step(steps)

    def evaluate(self) -> OpenMMEvaluation:
        _, unit = _openmm()
        state = self.context.getState(
            getEnergy=True, getForces=True, getParameterDerivatives=True
        )
        energy = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) / KCAL_TO_KJ
        forces = (
            state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer
            )
            * ANGSTROM_TO_NM
            / KCAL_TO_KJ
        )
        derivatives = state.getEnergyParameterDerivatives()
        common_energy = 0.0
        if self._unweighted_common_environment:
            common_state = self.context.getState(
                getEnergy=True, groups={COMMON_FORCE_GROUP}
            )
            common_energy = (
                common_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                / KCAL_TO_KJ
            )
        state_energies = np.asarray(
            [
                derivatives[name] / KCAL_TO_KJ + common_energy
                for name in _lambda_names(self.model.n_states)
            ]
        )
        return OpenMMEvaluation(float(energy), np.asarray(forces), state_energies)
