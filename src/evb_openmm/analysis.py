"""Qfep-style Hamiltonian analysis and convergence diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
KB_KCAL_PER_MOL_K = 0.00198720425864083


@dataclass(frozen=True, slots=True)
class EigenResult:
    eigenvalues: FloatArray
    eigenvectors: FloatArray

    @property
    def ground_energy(self) -> FloatArray:
        return self.eigenvalues[..., 0]

    @property
    def ground_coefficients(self) -> FloatArray:
        return self.eigenvectors[..., :, 0]


@dataclass(frozen=True, slots=True)
class ReplicaEstimate:
    mean: float
    standard_error: float
    confidence_95: tuple[float, float]
    n_replicas: int


@dataclass(frozen=True, slots=True)
class Profile:
    coordinate: FloatArray
    free_energy: FloatArray
    counts: npt.NDArray[np.int64]


def build_hamiltonian(
    diagonal_energies: npt.ArrayLike,
    couplings: npt.ArrayLike,
    state_shifts: npt.ArrayLike | None = None,
) -> FloatArray:
    """Construct one or a batch of real symmetric EVB Hamiltonians."""

    diagonal = np.asarray(diagonal_energies, dtype=np.float64)
    if diagonal.ndim < 1:
        raise ValueError("diagonal_energies must end in a state dimension")
    n_states = diagonal.shape[-1]
    off_diagonal = np.asarray(couplings, dtype=np.float64)
    if off_diagonal.shape[-2:] != (n_states, n_states):
        raise ValueError("couplings must end in an n_states by n_states matrix")
    if not np.allclose(off_diagonal, np.swapaxes(off_diagonal, -1, -2), atol=1e-12):
        raise ValueError("EVB couplings must form a symmetric matrix")
    target_shape = np.broadcast_shapes(diagonal.shape[:-1], off_diagonal.shape[:-2])
    matrix = np.broadcast_to(off_diagonal, (*target_shape, n_states, n_states)).copy()
    shifted = np.broadcast_to(diagonal, (*target_shape, n_states)).copy()
    if state_shifts is not None:
        shifts = np.asarray(state_shifts, dtype=np.float64)
        if shifts.shape != (n_states,):
            raise ValueError("state_shifts must have one value per state")
        shifted += shifts
    indices = np.arange(n_states)
    matrix[..., indices, indices] = shifted
    return matrix


def diagonalize_hamiltonian(hamiltonian: npt.ArrayLike) -> EigenResult:
    matrix = np.asarray(hamiltonian, dtype=np.float64)
    if matrix.ndim < 2 or matrix.shape[-1] != matrix.shape[-2]:
        raise ValueError("Hamiltonian must be square")
    if not np.allclose(matrix, np.swapaxes(matrix, -1, -2), atol=1e-12):
        raise ValueError("Hamiltonian must be symmetric")
    values, vectors = np.linalg.eigh(matrix)
    return EigenResult(values, vectors)


def two_state_ground_energy(
    first: npt.ArrayLike,
    second: npt.ArrayLike,
    coupling: npt.ArrayLike,
) -> FloatArray:
    first_array, second_array, coupling_array = np.broadcast_arrays(
        np.asarray(first, dtype=np.float64),
        np.asarray(second, dtype=np.float64),
        np.asarray(coupling, dtype=np.float64),
    )
    return 0.5 * (first_array + second_array) - np.sqrt(
        0.25 * (first_array - second_array) ** 2 + coupling_array**2
    )


def energy_gap(diagonal_energies: npt.ArrayLike, coefficients: npt.ArrayLike | None = None) -> FloatArray:
    energies = np.asarray(diagonal_energies, dtype=np.float64)
    if energies.shape[-1] < 2:
        raise ValueError("an energy-gap coordinate needs at least two states")
    if coefficients is None:
        result = energies[..., 0] - energies[..., 1]
    else:
        weights = np.asarray(coefficients, dtype=np.float64)
        if weights.shape != (energies.shape[-1],):
            raise ValueError("reaction-coordinate coefficients have the wrong shape")
        result = energies @ weights
    return np.asarray(result)


def histogram_profile(
    coordinate: npt.ArrayLike,
    *,
    temperature_k: float = 300.0,
    bins: int | npt.ArrayLike = 100,
    weights: npt.ArrayLike | None = None,
) -> Profile:
    values = np.asarray(coordinate, dtype=np.float64)
    counts, edges = np.histogram(values, bins=bins, weights=weights)
    raw_counts, _ = np.histogram(values, bins=edges)
    probability = counts / np.sum(counts)
    with np.errstate(divide="ignore"):
        free_energy = -KB_KCAL_PER_MOL_K * temperature_k * np.log(probability)
    finite = np.isfinite(free_energy)
    if np.any(finite):
        free_energy[finite] -= np.min(free_energy[finite])
    centers = 0.5 * (edges[:-1] + edges[1:])
    return Profile(centers, free_energy, raw_counts.astype(np.int64))


def replica_estimate(values: Sequence[float]) -> ReplicaEstimate:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError("at least two independent replica estimates are required")
    mean = float(np.mean(array))
    standard_error = float(np.std(array, ddof=1) / np.sqrt(array.size))
    half_width = 1.96 * standard_error
    return ReplicaEstimate(mean, standard_error, (mean - half_width, mean + half_width), array.size)


def forward_reverse_hysteresis(forward: npt.ArrayLike, reverse: npt.ArrayLike) -> FloatArray:
    first = np.asarray(forward, dtype=np.float64)
    second = np.asarray(reverse, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError("forward and reverse profiles must have the same shape")
    return first - second


def overlap_matrix(reduced_potentials: npt.ArrayLike) -> FloatArray:
    """Estimate state overlap from sample-by-state reduced potentials.

    Rows are configurations and columns are states. The returned symmetric
    Bhattacharyya matrix is a diagnostic, not a replacement for MBAR's overlap
    matrix when sample counts by state are available.
    """

    potentials = np.asarray(reduced_potentials, dtype=np.float64)
    if potentials.ndim != 2:
        raise ValueError("reduced_potentials must be a samples by states matrix")
    shifted = -potentials - np.max(-potentials, axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities, axis=1, keepdims=True)
    normalized = probabilities / np.sum(probabilities, axis=0, keepdims=True)
    return np.sqrt(normalized).T @ np.sqrt(normalized)


def adjacent_overlap_warnings(overlap: npt.ArrayLike, threshold: float = 0.03) -> list[tuple[int, int]]:
    matrix = np.asarray(overlap, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("overlap must be square")
    return [
        (state, state + 1)
        for state in range(matrix.shape[0] - 1)
        if matrix[state, state + 1] < threshold
    ]


def mbar_free_energies(
    reduced_potentials: npt.ArrayLike, samples_per_state: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Return dimensionless relative free energies and their uncertainties."""

    try:
        from pymbar import MBAR
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("install evb-openmm[analysis] to use MBAR") from exc
    u_kn = np.asarray(reduced_potentials, dtype=np.float64)
    n_k = np.asarray(samples_per_state, dtype=np.int64)
    if u_kn.ndim != 2 or n_k.shape != (u_kn.shape[0],):
        raise ValueError("expected state-by-sample potentials and one count per state")
    result = MBAR(u_kn, n_k).compute_free_energy_differences()
    delta = np.asarray(result["Delta_f"])
    uncertainty = np.asarray(result["dDelta_f"])
    return delta[0], uncertainty[0]


def _logsumexp(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=np.float64)
    if finite.size == 0:
        raise ValueError("a free-energy average needs at least one sample")
    peak = float(np.max(finite))
    return peak + float(np.log(np.sum(np.exp(finite - peak))))


def _perturbation(delta: np.ndarray, rt: float) -> float:
    """Qfep's -RT ln <exp(-ΔV/RT)> for one leg between neighboring windows."""

    return -rt * (_logsumexp(-delta / rt) - math.log(delta.size))


def qfep_profile(
    state_energies: npt.ArrayLike,
    lambdas: npt.ArrayLike,
    *,
    alpha: npt.ArrayLike,
    coupling: float,
    temperature_k: float = 300.0,
    bins: int = 50,
    min_points: int = 1,
    skip: int = 0,
    coefficients: npt.ArrayLike | None = None,
) -> dict[str, object]:
    """Qfep's perturbation summary and binned EVB profile for a constant H12.

    Samples are grouped by λ in the order they appear, then sorted by the
    first λ so neighboring windows are neighbors on the mapping coordinate.
    ``alpha`` is added to the diabatic energies before the gap and the ground
    state are evaluated. The coupling is constant, which is the Qfep input
    ``i j A 0 0 0``. A geometry-dependent coupling needs the distance at every
    sample, and these arrays do not carry it.
    """

    energies = np.asarray(state_energies, dtype=np.float64)
    weights = np.asarray(lambdas, dtype=np.float64)
    if energies.ndim != 2 or weights.shape != energies.shape:
        raise ValueError("state energies and lambdas must be samples by states")
    if bins < 1 or min_points < 1 or skip < 0:
        raise ValueError("bins and min_points must be positive and skip must be non-negative")
    n_states = energies.shape[1]
    shifts = np.asarray(alpha, dtype=np.float64)
    if shifts.shape != (n_states,):
        raise ValueError("alpha must have one value per state")
    if temperature_k <= 0:
        raise ValueError("temperature must be positive")
    coordinate = (
        np.asarray([1.0, -1.0], dtype=np.float64)
        if coefficients is None and n_states == 2
        else np.zeros(n_states)
        if coefficients is None
        else np.asarray(coefficients, dtype=np.float64)
    )
    if coordinate.shape != (n_states,):
        raise ValueError("reaction-coordinate coefficients have the wrong shape")
    groups = _lambda_groups(weights)
    usable: list[tuple[np.ndarray, np.ndarray]] = []
    for values, rows in groups:
        kept = rows[skip:]
        if kept.size == 0:
            raise ValueError(
                f"a window at λ={values.tolist()} has {rows.size} samples and cannot skip {skip}"
            )
        usable.append((values, kept))
    usable.sort(key=lambda item: tuple(float(value) for value in item[0]))
    shifted = energies + shifts
    rt = KB_KCAL_PER_MOL_K * temperature_k
    window_rows: list[dict[str, object]] = []
    free_energy = np.zeros(len(usable))
    forward = np.zeros(len(usable))
    reverse = np.zeros(len(usable))
    for index in range(len(usable) - 1):
        origin, rows = usable[index]
        destination = usable[index + 1][0]
        sampled = shifted[rows]
        delta = sampled @ (destination - origin)
        forward[index] = _perturbation(delta, rt)
    for index in range(len(usable) - 1, 0, -1):
        origin, rows = usable[index]
        destination = usable[index - 1][0]
        sampled = shifted[rows]
        delta = sampled @ (destination - origin)
        reverse[index] = _perturbation(delta, rt)
    for index in range(1, len(usable)):
        free_energy[index] = free_energy[index - 1] + 0.5 * (
            forward[index - 1] - reverse[index]
        )
    gaps = shifted @ coordinate
    ground = np.empty(energies.shape[0])
    coefficients_squared = np.zeros((energies.shape[0], min(2, n_states)))
    for index in range(energies.shape[0]):
        matrix = np.diag(shifted[index])
        if n_states >= 2 and coupling != 0.0:
            matrix[0, 1] = matrix[1, 0] = coupling
        values, vectors = np.linalg.eigh(matrix)
        ground[index] = values[0]
        if n_states >= 2:
            coefficients_squared[index, 0] = vectors[0, 0] ** 2
            coefficients_squared[index, 1] = vectors[1, 0] ** 2
    occupied = np.concatenate([rows for _, rows in usable])
    gap_min = float(np.min(gaps[occupied]))
    gap_max = float(np.max(gaps[occupied]))
    width = 0.0 if math.isclose(gap_min, gap_max) else (gap_max - gap_min) / bins
    accumulated = np.zeros(bins)
    counts = np.zeros(bins, dtype=np.int64)
    state_one = np.zeros(bins)
    state_two = np.zeros(bins)
    for values, rows in usable:
        window_index = next(
            position for position, item in enumerate(usable) if np.allclose(item[0], values)
        )
        if width == 0.0:
            assigned = np.zeros(rows.size, dtype=np.int64)
        else:
            assigned = np.floor((gaps[rows] - gap_min) / width).astype(np.int64)
            assigned = np.minimum(bins - 1, assigned)
        for bin_index in range(bins):
            members = rows[assigned == bin_index]
            if members.size < min_points:
                continue
            mapping = shifted[members] @ values
            gap_term = ground[members] - mapping
            average_gap = float(np.mean(gap_term))
            correction = _perturbation(gap_term - average_gap, rt) + average_gap
            profile_value = free_energy[window_index] + correction
            accumulated[bin_index] += profile_value * members.size
            counts[bin_index] += members.size
            state_one[bin_index] += float(np.sum(coefficients_squared[members, 0]))
            if n_states >= 2:
                state_two[bin_index] += float(np.sum(coefficients_squared[members, 1]))
        window_rows.append(
            {
                "lambda": values.tolist(),
                "samples": int(rows.size),
                "free_energy_kcal_mol": float(free_energy[window_index]),
            }
        )
    bin_rows: list[dict[str, object]] = []
    for bin_index in range(bins):
        if counts[bin_index] < min_points:
            continue
        center = gap_min if width == 0.0 else gap_min + (bin_index + 0.5) * width
        free = accumulated[bin_index] / counts[bin_index]
        bin_rows.append(
            {
                "gap_kcal_mol": float(center),
                "free_energy_kcal_mol": float(free),
                "points": int(counts[bin_index]),
                "c1_squared": float(state_one[bin_index] / counts[bin_index]),
                "c2_squared": float(state_two[bin_index] / counts[bin_index]),
            }
        )
    if bin_rows:
        baseline = min(float(row["free_energy_kcal_mol"]) for row in bin_rows)
        for row in bin_rows:
            row["normalized_kcal_mol"] = float(row["free_energy_kcal_mol"]) - baseline
        reactant = float(bin_rows[0]["free_energy_kcal_mol"])
        product = float(bin_rows[-1]["free_energy_kcal_mol"])
        barrier = max(float(row["free_energy_kcal_mol"]) for row in bin_rows) - reactant
        reaction = product - reactant
    else:
        barrier = float("nan")
        reaction = float("nan")
    return {
        "temperature_k": temperature_k,
        "rt_kcal_mol": rt,
        "alpha": shifts.tolist(),
        "coupling_kcal_mol": float(coupling),
        "windows": window_rows,
        "bins": bin_rows,
        "reaction_free_energy_kcal_mol": reaction,
        "activation_free_energy_kcal_mol": barrier,
    }


def _lambda_groups(lambdas: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    start = 0
    for index in range(1, lambdas.shape[0] + 1):
        if index == lambdas.shape[0] or not np.allclose(lambdas[index], lambdas[start]):
            groups.append((lambdas[start].copy(), np.arange(start, index)))
            start = index
    return groups
