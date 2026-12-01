"""Short, reproducible diagnostic run for the supplied PTP1B water reaction.

This is intentionally a smoke test, not a converged free-energy calculation.
The converted Q sphere currently lacks Q6's boundary and full LRF terms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evb_openmm.analysis import KB_KCAL_PER_MOL_K, two_state_ground_energy
from evb_openmm.openmm_engine import ANGSTROM_TO_NM, MappingEngine
from evb_openmm.q6convert import convert_q6_system
from evb_openmm.storage import collect_provenance


def _platform(requested: str) -> tuple[str, str | None]:
    import openmm

    available = [
        openmm.Platform.getPlatform(index).getName()
        for index in range(openmm.Platform.getNumPlatforms())
    ]
    if requested in available:
        try:
            platform = openmm.Platform.getPlatformByName(requested)
            # A listed plugin can still have no usable device.
            probe = openmm.System()
            probe.addParticle(1.0)
            integrator = openmm.VerletIntegrator(0.001)
            context = openmm.Context(probe, integrator, platform)
            del context, integrator
            return requested, None
        except openmm.OpenMMException as exc:
            return "CPU", f"{requested} unavailable: {exc}"
    return "CPU", f"{requested} is not an installed OpenMM platform"


def _positions(engine: MappingEngine) -> np.ndarray:
    from openmm import unit

    state = engine.context.getState(getPositions=True)
    return (
        state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        / ANGSTROM_TO_NM
    )


def _target_profile(
    state_energies: np.ndarray,
    u_kn: np.ndarray,
    counts: np.ndarray,
    free_energies: np.ndarray,
    *,
    alpha: float,
    coupling: float,
    beta: float,
    bins: int = 12,
) -> dict[str, object]:
    from scipy.special import logsumexp

    shifted_second = state_energies[:, 1] + alpha
    target = two_state_ground_energy(
        state_energies[:, 0], shifted_second, coupling
    )
    log_denominator = logsumexp(
        np.log(counts)[:, None] + free_energies[:, None] - u_kn,
        axis=0,
    )
    log_weights = -beta * target - log_denominator
    log_weights -= logsumexp(log_weights)
    weights = np.exp(log_weights)
    gap = state_energies[:, 0] - shifted_second
    histogram, edges = np.histogram(gap, bins=bins, weights=weights)
    centers = 0.5 * (edges[:-1] + edges[1:])
    with np.errstate(divide="ignore"):
        free_energy = -np.log(histogram) / beta
    finite = np.isfinite(free_energy)
    if np.any(finite):
        free_energy[finite] -= np.min(free_energy[finite])
    effective_sample_size = float(1.0 / np.sum(weights * weights))
    return {
        "alpha_kcal_mol": alpha,
        "coupling_kcal_mol": coupling,
        "gap_range_kcal_mol": [float(np.min(gap)), float(np.max(gap))],
        "crossing_sampled": bool(np.min(gap) <= 0.0 <= np.max(gap)),
        "bin_centers_kcal_mol": centers.tolist(),
        "free_energy_kcal_mol": [
            None if not np.isfinite(value) else float(value) for value in free_energy
        ],
        "effective_sample_size": effective_sample_size,
        "profile_validation_passed": effective_sample_size
        >= max(50.0, 0.1 * len(weights)),
    }


def run(arguments: argparse.Namespace) -> dict[str, object]:
    from openmm import unit
    from pymbar import MBAR

    source = arguments.input.resolve()
    topology = source / arguments.topology
    fep = source / "PTP1B_st2.fep"
    system, initial_positions = convert_q6_system(topology, fep)
    selected_platform, fallback_reason = _platform(arguments.platform)

    pre_engine = MappingEngine(
        system,
        initial_positions,
        [0.5, 0.5],
        temperature_k=arguments.temperature,
        platform=selected_platform,
        seed=arguments.seed,
    )
    pre_engine.context.setVelocitiesToTemperature(
        arguments.temperature * unit.kelvin, arguments.seed
    )
    pre_engine.step(arguments.pre_equilibration_steps)
    starting_positions = _positions(pre_engine)
    del pre_engine

    scalar_lambdas = np.linspace(1.0, 0.0, arguments.windows)
    center = int(np.argmin(np.abs(scalar_lambdas - 0.5)))
    frames_by_window: dict[int, list[np.ndarray]] = {}
    elapsed_by_window = np.zeros(arguments.windows)

    def sample_window(
        window: int, positions: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray]:
        first_weight = scalar_lambdas[window]
        lambdas = np.asarray([first_weight, 1.0 - first_weight])
        engine = MappingEngine(
            system,
            positions,
            lambdas,
            temperature_k=arguments.temperature,
            platform=selected_platform,
            seed=arguments.seed + window + 1,
        )
        engine.context.setVelocitiesToTemperature(
            arguments.temperature * unit.kelvin, arguments.seed + window + 1
        )
        started = perf_counter()
        engine.step(arguments.equilibration_steps)
        window_frames: list[np.ndarray] = []
        for _ in range(arguments.samples_per_window):
            engine.step(arguments.sample_interval)
            window_frames.append(engine.evaluate().state_energies)
        final_positions = _positions(engine)
        elapsed_by_window[window] = perf_counter() - started
        del engine
        return window_frames, final_positions

    frames_by_window[center], center_positions = sample_window(
        center, starting_positions
    )
    branch_positions = center_positions
    for window in range(center - 1, -1, -1):
        frames_by_window[window], branch_positions = sample_window(
            window, branch_positions
        )
    branch_positions = center_positions
    for window in range(center + 1, arguments.windows):
        frames_by_window[window], branch_positions = sample_window(
            window, branch_positions
        )

    state_energies = np.asarray(
        [
            frame
            for window in range(arguments.windows)
            for frame in frames_by_window[window]
        ]
    )
    sampled_window_array = np.repeat(
        np.arange(arguments.windows), arguments.samples_per_window
    )
    beta = 1.0 / (KB_KCAL_PER_MOL_K * arguments.temperature)
    mapping_energies = np.asarray(
        [
            first_weight * state_energies[:, 0]
            + (1.0 - first_weight) * state_energies[:, 1]
            for first_weight in scalar_lambdas
        ]
    )
    u_kn = beta * mapping_energies
    counts = np.bincount(sampled_window_array, minlength=arguments.windows)
    mbar = MBAR(u_kn, counts, verbose=False)
    free_energy_result = mbar.compute_free_energy_differences()
    overlap = np.asarray(mbar.compute_overlap()["matrix"])
    delta = np.asarray(free_energy_result["Delta_f"]) / beta
    uncertainty = np.asarray(free_energy_result["dDelta_f"]) / beta
    minimum_overlap = float(
        min(overlap[index, index + 1] for index in range(arguments.windows - 1))
    )
    overlap_passed = minimum_overlap >= 0.03

    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "samples.npz",
        state_energies_kcal_mol=state_energies,
        sampled_windows=sampled_window_array,
        lambda_first_state=scalar_lambdas,
        reduced_potentials=u_kn,
        overlap=overlap,
    )
    provenance = collect_provenance(
        [topology, fep],
        mode="q6_compat_diagnostic",
        parameters=vars(arguments),
        seed=arguments.seed,
    )
    report: dict[str, object] = {
        "status": "diagnostic_only",
        "atoms": system.n_atoms,
        "q_atoms": len(system.q_atoms),
        "platform": selected_platform,
        "platform_fallback": fallback_reason,
        "windows": arguments.windows,
        "frames_per_window": arguments.samples_per_window,
        "pre_equilibration_ps": arguments.pre_equilibration_steps / 1000.0,
        "equilibration_ps_per_window": arguments.equilibration_steps / 1000.0,
        "production_ps_per_window": (
            arguments.samples_per_window * arguments.sample_interval / 1000.0
        ),
        "seconds_by_window": elapsed_by_window.tolist(),
        "overlap_validation_passed": overlap_passed,
        "endpoint_mapping_delta_g_kcal_mol": (
            float(delta[0, -1]) if overlap_passed else None
        ),
        "endpoint_mapping_uncertainty_kcal_mol": (
            float(uncertainty[0, -1]) if overlap_passed else None
        ),
        "unvalidated_endpoint_mapping_delta_g_kcal_mol": float(delta[0, -1]),
        "unvalidated_endpoint_mapping_uncertainty_kcal_mol": float(
            uncertainty[0, -1]
        ),
        "minimum_adjacent_mbar_overlap": minimum_overlap,
        "raw_state_energy_gap_range_kcal_mol": [
            float(np.min(state_energies[:, 0] - state_energies[:, 1])),
            float(np.max(state_energies[:, 0] - state_energies[:, 1])),
        ],
        "profiles": [
            _target_profile(
                state_energies,
                u_kn,
                counts,
                np.asarray(mbar.f_k),
                alpha=0.0,
                coupling=1.0,
                beta=beta,
            ),
            _target_profile(
                state_energies,
                u_kn,
                counts,
                np.asarray(mbar.f_k),
                alpha=-46.410751,
                coupling=96.841245,
                beta=beta,
            ),
        ],
        "limitations": [
            "short smoke test; not a converged barrier or reaction free energy",
            "Q6 spherical boundary restraints are not implemented",
            "full Q6 local-reaction-field Taylor terms are not implemented",
            "two sequential branches start from one short midpoint pre-equilibration",
        ],
        "provenance": {
            "package_version": provenance.package_version,
            "python_version": provenance.python_version,
            "platform": provenance.platform,
            "source_hashes": provenance.source_hashes,
            "seed": provenance.seed,
        },
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("evb_water"))
    parser.add_argument("--topology", default="wat_test.top")
    parser.add_argument(
        "--output", type=Path, default=Path("evb_water/new_code_short_test")
    )
    parser.add_argument("--platform", default="OpenCL")
    parser.add_argument("--temperature", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=20261117)
    parser.add_argument("--windows", type=int, default=11)
    parser.add_argument("--pre-equilibration-steps", type=int, default=500)
    parser.add_argument("--equilibration-steps", type=int, default=100)
    parser.add_argument("--samples-per-window", type=int, default=5)
    parser.add_argument("--sample-interval", type=int, default=20)
    report = run(parser.parse_args())
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
