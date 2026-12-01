"""Mapping-window execution helpers."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import numpy.typing as npt

from .model import EVBSystem
from .openmm_engine import MappingEngine
from .storage import EnergySeries


@dataclass(frozen=True, slots=True)
class WindowResult:
    series: EnergySeries
    elapsed_seconds: float
    ns_per_day: float


def linear_lambda_schedule(n_states: int, windows: int) -> np.ndarray:
    if n_states != 2:
        raise ValueError("the linear schedule is defined only for two states")
    if windows < 2:
        raise ValueError("at least two windows are required")
    first = np.linspace(1.0, 0.0, windows)
    return np.column_stack((first, 1.0 - first))


def run_window(
    system: EVBSystem,
    positions: npt.ArrayLike,
    lambdas: npt.ArrayLike,
    *,
    steps: int,
    report_interval: int,
    timestep_fs: float = 1.0,
    temperature_k: float = 300.0,
    platform: str | None = None,
    seed: int = 20261117,
) -> WindowResult:
    if steps <= 0 or report_interval <= 0:
        raise ValueError("steps and report_interval must be positive")
    engine = MappingEngine(
        system,
        positions,
        lambdas,
        timestep_fs=timestep_fs,
        temperature_k=temperature_k,
        platform=platform,
        seed=seed,
    )
    values = np.asarray(lambdas, dtype=np.float64)
    frame_steps: list[int] = []
    mapping: list[float] = []
    state_energies: list[np.ndarray] = []
    start = perf_counter()
    completed = 0
    while completed < steps:
        increment = min(report_interval, steps - completed)
        engine.step(increment)
        completed += increment
        result = engine.evaluate()
        frame_steps.append(completed)
        mapping.append(result.mapping_energy)
        state_energies.append(result.state_energies)
    elapsed = perf_counter() - start
    simulated_ns = steps * timestep_fs * 1e-6
    series = EnergySeries(
        steps=np.asarray(frame_steps, dtype=np.int64),
        lambdas=np.repeat(values[None, :], len(frame_steps), axis=0),
        state_energies=np.asarray(state_energies),
        mapping_energies=np.asarray(mapping),
    )
    return WindowResult(series, elapsed, simulated_ns / elapsed * 86400.0)
