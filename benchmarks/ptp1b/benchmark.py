"""Prepare and benchmark a fully solvated PTP1B catalytic domain.

This is a scaling benchmark, not a parameterized PTP1B EVB reaction model.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.request import urlretrieve

import numpy as np
import openmm
from openmm import app, unit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evb_openmm.model import (  # noqa: E402
    Angle,
    AngleParameter,
    Atom,
    Bond,
    BondParameter,
    Boundary,
    EVBSystem,
    LJType,
    NonbondedSettings,
    Torsion,
    TorsionParameter,
)
from evb_openmm.openmm_engine import MappingEngine  # noqa: E402

PDB_URL = "https://files.rcsb.org/download/1PTU.pdb"
CATALYTIC_RESIDUES = {"181", "215", "221"}


def _platform(name: str, precision: str) -> tuple[Any, dict[str, str]]:
    platform = openmm.Platform.getPlatformByName(name)
    properties: dict[str, str] = {}
    if name in {"CUDA", "HIP", "OpenCL"}:
        properties["Precision"] = precision
    return platform, properties


def prepare_ptp1b(
    pdb_path: Path, *, padding_nm: float, ionic_strength_molar: float
) -> tuple[app.Topology, Any, openmm.System, frozenset[int]]:
    try:
        from pdbfixer import PDBFixer
    except ImportError as exc:
        raise RuntimeError(
            "Install PDBFixer with: pip install "
            "'pdbfixer @ git+https://github.com/openmm/pdbfixer.git'"
        ) from exc

    random.seed(20261117)
    np.random.seed(20261117)

    if not pdb_path.exists():
        pdb_path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(PDB_URL, pdb_path)

    fixer = PDBFixer(filename=str(pdb_path))
    chain_indices = [
        index for index, chain in enumerate(fixer.topology.chains()) if chain.id != "A"
    ]
    fixer.removeChains(chain_indices)
    fixer.removeHeterogens(False)
    fixer.findMissingResidues()
    # Residues 1 and 299-321 are unresolved termini, not internal gaps.
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)

    forcefield = app.ForceField("amber14-all.xml", "amber14/tip3pfb.xml")
    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.addSolvent(
        forcefield,
        model="tip3p",
        padding=padding_nm * unit.nanometer,
        ionicStrength=ionic_strength_molar * unit.molar,
    )
    native_system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=0.8 * unit.nanometer,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    q_atoms = frozenset(
        atom.index
        for atom in modeller.topology.atoms()
        if atom.residue.chain.id == "A" and atom.residue.id in CATALYTIC_RESIDUES
    )
    if not q_atoms:
        raise RuntimeError("failed to identify the PTP1B catalytic residues")
    return modeller.topology, modeller.positions, native_system, q_atoms


def _lj_coefficients_from_sigma_epsilon(
    sigma_angstrom: float, epsilon_kcal: float
) -> tuple[float, float]:
    if sigma_angstrom <= 0 or epsilon_kcal <= 0:
        return 0.0, 0.0
    return (
        float(np.sqrt(4.0 * epsilon_kcal * sigma_angstrom**12)),
        float(np.sqrt(4.0 * epsilon_kcal * sigma_angstrom**6)),
    )


def convert_openmm_system(
    topology: app.Topology,
    positions: Any,
    native_system: openmm.System,
    q_atoms: frozenset[int],
    *,
    states: int,
    cutoff_angstrom: float = 8.0,
) -> tuple[EVBSystem, np.ndarray]:
    """Convert the standard Amber/OpenMM force terms used by this benchmark."""

    nonbonded = next(
        force
        for force in native_system.getForces()
        if isinstance(force, openmm.NonbondedForce)
    )
    bond_force = next(
        force
        for force in native_system.getForces()
        if isinstance(force, openmm.HarmonicBondForce)
    )
    angle_force = next(
        force
        for force in native_system.getForces()
        if isinstance(force, openmm.HarmonicAngleForce)
    )
    torsion_force = next(
        force
        for force in native_system.getForces()
        if isinstance(force, openmm.PeriodicTorsionForce)
    )

    topology_atoms = list(topology.atoms())
    lj_types_by_key: dict[tuple[float, float, float], LJType] = {}
    atom_lj_names: list[str] = []
    charges: list[float] = []
    masses: list[float] = []
    lj14_scale = float(np.sqrt(0.5))
    for index in range(native_system.getNumParticles()):
        mass = native_system.getParticleMass(index).value_in_unit(unit.dalton)
        charge, sigma, epsilon = nonbonded.getParticleParameters(index)
        charge_value = charge.value_in_unit(unit.elementary_charge)
        sigma_angstrom = sigma.value_in_unit(unit.angstrom)
        epsilon_kcal = epsilon.value_in_unit(unit.kilocalorie_per_mole)
        key = (round(sigma_angstrom, 10), round(epsilon_kcal, 10), round(mass, 6))
        if key not in lj_types_by_key:
            a, b = _lj_coefficients_from_sigma_epsilon(sigma_angstrom, epsilon_kcal)
            name = f"T{len(lj_types_by_key)}"
            lj_types_by_key[key] = LJType(
                name=name,
                a=a,
                b=b,
                a14=a * lj14_scale,
                b14=b * lj14_scale,
                mass=mass,
            )
        atom_lj_names.append(lj_types_by_key[key].name)
        charges.append(charge_value)
        masses.append(mass)

    atoms = tuple(
        Atom(
            index=index,
            name=topology_atoms[index].name,
            mass=masses[index],
            charges=(charges[index],) * states,
            lj_types=(atom_lj_names[index],) * states,
        )
        for index in range(len(topology_atoms))
    )

    bonds: list[Bond] = []
    for index in range(bond_force.getNumBonds()):
        first, second, length, force_constant = bond_force.getBondParameters(index)
        parameter = BondParameter(
            force_constant=force_constant.value_in_unit(
                unit.kilocalorie_per_mole / unit.angstrom**2
            ),
            equilibrium=length.value_in_unit(unit.angstrom),
        )
        bonds.append(Bond((first, second), (parameter,) * states))

    angles: list[Angle] = []
    for index in range(angle_force.getNumAngles()):
        first, second, third, theta, force_constant = angle_force.getAngleParameters(index)
        parameter = AngleParameter(
            force_constant=force_constant.value_in_unit(
                unit.kilocalorie_per_mole / unit.radian**2
            ),
            equilibrium=theta.value_in_unit(unit.radian),
        )
        angles.append(Angle((first, second, third), (parameter,) * states))

    torsions: list[Torsion] = []
    for index in range(torsion_force.getNumTorsions()):
        first, second, third, fourth, periodicity, phase, force_constant = (
            torsion_force.getTorsionParameters(index)
        )
        parameter = TorsionParameter(
            force_constant=force_constant.value_in_unit(unit.kilocalorie_per_mole),
            periodicity=int(periodicity),
            phase=phase.value_in_unit(unit.radian),
        )
        torsions.append(
            Torsion((first, second, third, fourth), (parameter,) * states)
        )

    exclusions: set[tuple[int, int]] = set()
    pairs14: set[tuple[int, int]] = set()
    electrostatic_scales: list[float] = []
    for index in range(nonbonded.getNumExceptions()):
        first, second, charge_product, _, epsilon = nonbonded.getExceptionParameters(index)
        pair = (min(first, second), max(first, second))
        charge_value = charge_product.value_in_unit(unit.elementary_charge**2)
        epsilon_value = epsilon.value_in_unit(unit.kilocalorie_per_mole)
        if abs(charge_value) < 1e-14 and abs(epsilon_value) < 1e-14:
            exclusions.add(pair)
        else:
            pairs14.add(pair)
            denominator = charges[first] * charges[second]
            if abs(denominator) > 1e-10:
                electrostatic_scales.append(charge_value / denominator)
    el14_scale = (
        float(np.median(electrostatic_scales)) if electrostatic_scales else 1.0 / 1.2
    )

    box = topology.getPeriodicBoxVectors()
    if box is None:
        raise RuntimeError("solvated PTP1B topology has no periodic box")
    box_vectors = tuple(
        tuple(float(component) for component in vector.value_in_unit(unit.angstrom))
        for vector in box
    )
    model = EVBSystem(
        atoms=atoms,
        lj_types=tuple(lj_types_by_key.values()),
        bonds=tuple(bonds),
        angles=tuple(angles),
        torsions=tuple(torsions),
        exclusions=tuple(frozenset(exclusions) for _ in range(states)),
        pairs14=tuple(frozenset(pairs14) for _ in range(states)),
        q_atoms=q_atoms,
        nonbonded=NonbondedSettings(
            cutoff=cutoff_angstrom,
            q_cutoff=cutoff_angstrom,
            el14_scale=el14_scale,
            combination_rule="arithmetic",
        ),
        boundary=Boundary.PERIODIC,
        box_vectors=box_vectors,
        state_shifts=(0.0,) * states,
        metadata=(
            ("benchmark", "PTP1B 1PTU protein-only solvated scaling"),
            ("chemistry_validated", "false"),
        ),
    )
    xyz = np.asarray(positions.value_in_unit(unit.angstrom), dtype=np.float64)
    return model, xyz


def benchmark_native(
    system: openmm.System,
    positions: Any,
    *,
    platform_name: str,
    precision: str,
    steps: int,
    warmup: int,
) -> dict[str, float]:
    integrator = openmm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, 1.0 * unit.femtosecond
    )
    platform, properties = _platform(platform_name, precision)
    start = perf_counter()
    context = openmm.Context(system, integrator, platform, properties)
    context.setPositions(positions)
    context.setVelocitiesToTemperature(300.0 * unit.kelvin, 20261117)
    setup_seconds = perf_counter() - start
    integrator.step(warmup)
    start = perf_counter()
    integrator.step(steps)
    elapsed = perf_counter() - start
    del context, integrator
    return {
        "setup_seconds": setup_seconds,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "ns_per_day": steps * 1e-6 / elapsed * 86400.0,
    }


def benchmark_evb(
    model: EVBSystem,
    positions: np.ndarray,
    *,
    platform_name: str,
    precision: str,
    steps: int,
    warmup: int,
) -> dict[str, float]:
    lambdas = np.full(model.n_states, 1.0 / model.n_states)
    start = perf_counter()
    engine = MappingEngine(
        model,
        positions,
        lambdas,
        platform=platform_name,
        precision=precision,
        timestep_fs=1.0,
    )
    engine.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 20261117)
    setup_seconds = perf_counter() - start
    engine.step(warmup)
    start = perf_counter()
    engine.step(steps)
    elapsed = perf_counter() - start
    return {
        "setup_seconds": setup_seconds,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "ns_per_day": steps * 1e-6 / elapsed * 86400.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--platform", default="CPU")
    parser.add_argument("--precision", default="mixed")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--padding-nm", type=float, default=0.7)
    parser.add_argument("--ionic-strength", type=float, default=0.05)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    arguments = parser.parse_args()

    topology, positions, native_system, q_atoms = prepare_ptp1b(
        Path(__file__).with_name("1ptu.pdb"),
        padding_nm=arguments.padding_nm,
        ionic_strength_molar=arguments.ionic_strength,
    )
    report: dict[str, Any] = {
        "structure": "1PTU chain A; peptide and heterogens removed",
        "chemistry_validated": False,
        "platform": arguments.platform,
        "precision": arguments.precision,
        "atoms": topology.getNumAtoms(),
        "residues": topology.getNumResidues(),
        "q_atoms": len(q_atoms),
        "steps": arguments.steps,
        "warmup": arguments.warmup,
    }
    report["native_openmm"] = benchmark_native(
        native_system,
        positions,
        platform_name=arguments.platform,
        precision=arguments.precision,
        steps=arguments.steps,
        warmup=arguments.warmup,
    )
    for states in (1, 2):
        model, xyz = convert_openmm_system(
            topology, positions, native_system, q_atoms, states=states
        )
        report[f"evb_{states}_state"] = benchmark_evb(
            model,
            xyz,
            platform_name=arguments.platform,
            precision=arguments.precision,
            steps=arguments.steps,
            warmup=arguments.warmup,
        )
    one_state = report["evb_1_state"]["steps_per_second"]
    two_state = report["evb_2_state"]["steps_per_second"]
    native = report["native_openmm"]["steps_per_second"]
    report["ratios"] = {
        "two_state_vs_one_state_cost": one_state / two_state,
        "two_state_vs_native_cost": native / two_state,
    }
    arguments.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
