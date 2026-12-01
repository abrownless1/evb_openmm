"""Portable energy records, checkpoints, and provenance."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True, slots=True)
class Provenance:
    package_version: str
    python_version: str
    platform: str
    source_hashes: Mapping[str, str]
    seed: int | None
    mode: str
    parameters: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class EnergySeries:
    steps: npt.NDArray[np.int64]
    lambdas: npt.NDArray[np.float64]
    state_energies: npt.NDArray[np.float64]
    mapping_energies: npt.NDArray[np.float64]
    couplings: npt.NDArray[np.float64] | None = None

    def validate(self) -> None:
        frames = self.steps.shape[0]
        if self.steps.ndim != 1:
            raise ValueError("steps must be one dimensional")
        if self.lambdas.shape[0] != frames or self.state_energies.shape[0] != frames:
            raise ValueError("energy arrays have inconsistent frame counts")
        if self.mapping_energies.shape != (frames,):
            raise ValueError("mapping_energies must contain one value per frame")
        if self.lambdas.shape != self.state_energies.shape:
            raise ValueError("lambdas and state_energies must have matching shapes")
        if self.couplings is not None and self.couplings.shape[0] != frames:
            raise ValueError("couplings have an inconsistent frame count")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_provenance(
    source_files: list[str | Path],
    *,
    mode: str,
    parameters: Mapping[str, Any],
    seed: int | None,
) -> Provenance:
    from . import __version__

    return Provenance(
        package_version=__version__,
        python_version=sys.version,
        platform=platform.platform(),
        source_hashes={str(path): sha256(path) for path in source_files},
        seed=seed,
        mode=mode,
        parameters=dict(parameters),
    )


def save_energy_series(
    path: str | Path, series: EnergySeries, provenance: Provenance
) -> None:
    series.validate()
    destination = Path(path)
    metadata = json.dumps(asdict(provenance), sort_keys=True)
    arrays = {
        "steps": series.steps,
        "lambdas": series.lambdas,
        "state_energies": series.state_energies,
        "mapping_energies": series.mapping_energies,
        "metadata": np.asarray(metadata),
    }
    if series.couplings is not None:
        arrays["couplings"] = series.couplings
    if destination.suffix.lower() in {".h5", ".hdf5"}:
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("install evb-openmm[analysis] for HDF5 output") from exc
        with h5py.File(destination, "w") as handle:
            for name, value in arrays.items():
                if name == "metadata":
                    handle.attrs[name] = metadata
                else:
                    handle.create_dataset(name, data=value, compression="gzip", shuffle=True)
    else:
        np.savez_compressed(destination, **arrays)


def load_energy_series(path: str | Path) -> tuple[EnergySeries, Provenance]:
    source = Path(path)
    if source.suffix.lower() in {".h5", ".hdf5"}:
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover
            raise ImportError("install evb-openmm[analysis] for HDF5 input") from exc
        with h5py.File(source, "r") as handle:
            arrays = {key: np.asarray(value) for key, value in handle.items()}
            metadata = handle.attrs["metadata"]
    else:
        with np.load(source, allow_pickle=False) as handle:
            arrays = {key: np.asarray(handle[key]) for key in handle.files if key != "metadata"}
            metadata = str(handle["metadata"])
    series = EnergySeries(
        steps=arrays["steps"],
        lambdas=arrays["lambdas"],
        state_energies=arrays["state_energies"],
        mapping_energies=arrays["mapping_energies"],
        couplings=arrays.get("couplings"),
    )
    series.validate()
    provenance = Provenance(**json.loads(metadata))
    return series, provenance


def save_checkpoint(
    path: str | Path,
    *,
    positions: npt.ArrayLike,
    velocities: npt.ArrayLike,
    box_vectors: npt.ArrayLike | None,
    step: int,
    time_fs: float,
    seed: int | None,
    metadata: Mapping[str, Any],
) -> None:
    positions_array = np.asarray(positions, dtype=np.float64)
    velocities_array = np.asarray(velocities, dtype=np.float64)
    if positions_array.shape != velocities_array.shape or positions_array.shape[-1] != 3:
        raise ValueError("positions and velocities must have matching (atoms, 3) shapes")
    np.savez_compressed(
        path,
        positions=positions_array,
        velocities=velocities_array,
        box_vectors=np.asarray([] if box_vectors is None else box_vectors, dtype=np.float64),
        step=np.asarray(step, dtype=np.int64),
        time_fs=np.asarray(time_fs),
        seed=np.asarray(-1 if seed is None else seed, dtype=np.int64),
        metadata=np.asarray(json.dumps(dict(metadata), sort_keys=True)),
    )


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as handle:
        seed = int(handle["seed"])
        box = np.asarray(handle["box_vectors"])
        return {
            "positions": np.asarray(handle["positions"]),
            "velocities": np.asarray(handle["velocities"]),
            "box_vectors": None if box.size == 0 else box,
            "step": int(handle["step"]),
            "time_fs": float(handle["time_fs"]),
            "seed": None if seed < 0 else seed,
            "metadata": json.loads(str(handle["metadata"])),
        }
