"""Command-line validation and benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .analysis import build_hamiltonian, diagonalize_hamiltonian, qfep_profile
from .audit import Severity, audit_q6_directory, format_audit
from .openmm_engine import MappingEngine, OpenMMUnavailableError
from .q6io import load_example, parse_q6_md
from .reference import coupling_matrix, evaluate_mapping


def _lambdas(directory: Path, states: int) -> np.ndarray:
    md_path = directory / "run.inp"
    if md_path.exists():
        values = np.asarray(parse_q6_md(md_path).lambdas, dtype=np.float64)
        if values.shape == (states,):
            return values
    return np.full(states, 1.0 / states)


def validate(directory: Path, platform: str | None) -> int:
    system, positions = load_example(directory)
    lambdas = _lambdas(directory, system.n_states)
    reference = evaluate_mapping(system, positions, lambdas)
    hamiltonian = build_hamiltonian(
        reference.state_energies,
        coupling_matrix(system, positions),
    )
    eigensystem = diagonalize_hamiltonian(hamiltonian)
    report: dict[str, object] = {
        "mode": system.mode.value,
        "atoms": system.n_atoms,
        "states": system.n_states,
        "lambdas": lambdas.tolist(),
        "reference_mapping_kcal_mol": reference.mapping_energy,
        "state_energies_kcal_mol": reference.state_energies.tolist(),
        "evb_eigenvalues_kcal_mol": eigensystem.eigenvalues.tolist(),
    }
    try:
        engine = MappingEngine(system, positions, lambdas, platform=platform)
        actual = engine.evaluate()
        energy_error = actual.mapping_energy - reference.mapping_energy
        force_error = float(np.max(np.abs(actual.forces - reference.mapping_forces)))
        report["openmm"] = {
            "platform": platform or "default",
            "mapping_kcal_mol": actual.mapping_energy,
            "energy_error_kcal_mol": energy_error,
            "max_force_error_kcal_mol_angstrom": force_error,
            "passed": abs(energy_error) <= 1e-5 and force_error <= 1e-4,
        }
    except (OpenMMUnavailableError, RuntimeError) as exc:
        report["openmm"] = {"available": False, "message": str(exc)}
    print(json.dumps(report, indent=2))
    openmm_report = report["openmm"]
    return 1 if isinstance(openmm_report, dict) and openmm_report.get("passed") is False else 0


def benchmark(directory: Path, steps: int, platform: str | None) -> int:
    system, positions = load_example(directory)
    lambdas = _lambdas(directory, system.n_states)
    start = perf_counter()
    repeats = max(1, min(100, steps))
    for _ in range(repeats):
        evaluate_mapping(system, positions, lambdas)
    reference_seconds = (perf_counter() - start) / repeats
    report: dict[str, object] = {
        "reference_seconds_per_evaluation": reference_seconds,
        "steps": steps,
    }
    try:
        engine = MappingEngine(system, positions, lambdas, platform=platform)
        engine.step(min(10, steps))
        start = perf_counter()
        engine.step(steps)
        elapsed = perf_counter() - start
        timestep_fs = 1.0
        ns_per_day = steps * timestep_fs * 1e-6 / elapsed * 86400.0
        report["openmm"] = {
            "platform": platform or "default",
            "seconds": elapsed,
            "ns_per_day": ns_per_day,
            "steps_per_second": steps / elapsed,
        }
    except (OpenMMUnavailableError, RuntimeError) as exc:
        report["openmm"] = {"available": False, "message": str(exc)}
    print(json.dumps(report, indent=2))
    return 0


def profile(path: Path, arguments: argparse.Namespace) -> int:
    data = np.load(path)
    energies = np.asarray(data["state_energies_kcal_mol"], dtype=np.float64)
    lambdas = np.asarray(data["lambdas"], dtype=np.float64)
    if arguments.alpha is None:
        shifts = np.zeros(energies.shape[1])
    else:
        values = [float(item) for item in arguments.alpha.split(",")]
        if len(values) == 1 and energies.shape[1] >= 2:
            shifts = np.zeros(energies.shape[1])
            shifts[1] = values[0]
        elif len(values) == energies.shape[1]:
            shifts = np.asarray(values, dtype=np.float64)
        else:
            raise SystemExit("alpha must be one state-2 shift or one value per state")
    coefficients = None
    if arguments.coefficients is not None:
        coefficients = np.asarray(
            [float(item) for item in arguments.coefficients.split(",")],
            dtype=np.float64,
        )
    report = qfep_profile(
        energies,
        lambdas,
        alpha=shifts,
        coupling=arguments.hij,
        temperature_k=arguments.temperature,
        bins=arguments.bins,
        min_points=arguments.min_points,
        skip=arguments.skip,
        coefficients=coefficients,
    )
    print(json.dumps(report, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evb-openmm")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate", help="compare reference and OpenMM")
    validate_parser.add_argument("directory", type=Path)
    validate_parser.add_argument("--platform")
    benchmark_parser = subparsers.add_parser("benchmark", help="benchmark mapping dynamics")
    benchmark_parser.add_argument("directory", type=Path)
    benchmark_parser.add_argument("--steps", type=int, default=1000)
    benchmark_parser.add_argument("--platform")
    audit_parser = subparsers.add_parser(
        "audit-q6", help="audit a Q6 workflow for missing or inconsistent inputs"
    )
    audit_parser.add_argument("directory", type=Path)
    profile_parser = subparsers.add_parser(
        "profile",
        help="Qfep-style free energy from samples.npz",
    )
    profile_parser.add_argument("samples", type=Path)
    profile_parser.add_argument(
        "--alpha",
        help="state-2 shift, or a comma-separated shift for every state",
    )
    profile_parser.add_argument("--hij", type=float, default=0.0)
    profile_parser.add_argument("--temperature", type=float, default=300.0)
    profile_parser.add_argument("--bins", type=int, default=50)
    profile_parser.add_argument("--min-points", type=int, default=1)
    profile_parser.add_argument("--skip", type=int, default=0)
    profile_parser.add_argument(
        "--coefficients",
        help="comma-separated gap coefficients; default is 1,-1 for two states",
    )
    arguments = parser.parse_args(argv)
    if arguments.command == "validate":
        return validate(arguments.directory, arguments.platform)
    if arguments.command == "profile":
        return profile(arguments.samples, arguments)
    if arguments.command == "audit-q6":
        audit = audit_q6_directory(arguments.directory)
        print(format_audit(audit))
        return 2 if audit.maximum_severity is Severity.ERROR else 0
    return benchmark(arguments.directory, arguments.steps, arguments.platform)


if __name__ == "__main__":
    raise SystemExit(main())
