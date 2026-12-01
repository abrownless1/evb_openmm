"""Equilibration inputs are ordered by the restart the mapping root names."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_PATH = Path(__file__).parents[1] / "experiments" / "run_evb_water_inputs.py"
SAMPLE = Path("/Users/abrownless3/Documents/Fall2025/NASA/EVB/sample_dir/rep_1")


def _module():
    spec = importlib.util.spec_from_file_location("run_evb_water_inputs", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def runner():
    return _module()


def _write_stage(
    directory: Path,
    name: str,
    final: str,
    *,
    restart: str | None,
    steps: int,
) -> None:
    restart_line = "" if restart is None else f"restart {restart}\n"
    (directory / name).write_text(
        "\n".join(
            (
                "[MD]",
                f"steps {steps}",
                "stepsize 1",
                "temperature 300",
                "[cut-offs]",
                "solute_solute 10",
                "q_atom 99",
                "[files]",
                restart_line.rstrip("\n"),
                "topology wat.top",
                f"final {final}",
                "fep wat.fep",
                "[lambdas]",
                "0.5 0.5",
                "",
            )
        ),
        encoding="utf-8",
    )


def test_chain_prefers_the_named_writer_and_skips_side_inputs(tmp_path: Path, runner) -> None:
    equilibration = tmp_path / "equil"
    windows = tmp_path / "windows"
    equilibration.mkdir()
    windows.mkdir()
    _write_stage(equilibration, "dyn_cold.inp", "dyn_cold.re", restart=None, steps=10)
    _write_stage(
        equilibration, "dyn_warm.inp", "dyn_warm.re", restart="dyn_cold.re", steps=20
    )
    _write_stage(equilibration, "dyn_eq.inp", "dyn_eq.re", restart="dyn_warm.re", steps=30)
    _write_stage(
        equilibration,
        "dyn_alt.inp",
        "dyn_eq.re",
        restart="dyn_warm.re",
        steps=999,
    )
    _write_stage(
        equilibration,
        "dyn_side.inp",
        "dyn_side.re",
        restart="dyn_warm.re",
        steps=40,
    )
    (equilibration / "qfep.inp").write_text("[FEP]\nstates 2\n", encoding="utf-8")
    _write_stage(windows, "fep_000_0.500.inp", "fep_000.re", restart="dyn_eq.re", steps=5)
    _write_stage(windows, "fep_001_0.480.inp", "fep_001.re", restart="fep_000.re", steps=5)

    mapping = runner._load_windows(windows)
    candidates, ignored = runner._load_equilibration(equilibration)
    stages, skipped = runner._select_equilibration(candidates, mapping)
    ordered = runner._branch_order([*stages, *mapping])

    assert ignored == ["qfep.inp"]
    assert [stage.path.name for stage in stages] == [
        "dyn_cold.inp",
        "dyn_warm.inp",
        "dyn_eq.inp",
    ]
    assert skipped == ["dyn_alt.inp", "dyn_side.inp"]
    assert [window.path.name for window in ordered] == [
        "dyn_cold.inp",
        "dyn_warm.inp",
        "dyn_eq.inp",
        "fep_000_0.500.inp",
        "fep_001_0.480.inp",
    ]


def test_missing_equilibration_restart_names_the_files_that_exist(tmp_path: Path, runner) -> None:
    equilibration = tmp_path / "equil"
    windows = tmp_path / "windows"
    equilibration.mkdir()
    windows.mkdir()
    _write_stage(equilibration, "dyn_cold.inp", "dyn_cold.re", restart=None, steps=10)
    _write_stage(windows, "fep_000_0.500.inp", "fep_000.re", restart="dyn_eq.re", steps=5)
    candidates, _ignored = runner._load_equilibration(equilibration)
    mapping = runner._load_windows(windows)
    with pytest.raises(ValueError, match="do not write restart dyn_eq.re"):
        runner._select_equilibration(candidates, mapping)


def test_mapping_without_an_external_restart_is_rejected(tmp_path: Path, runner) -> None:
    equilibration = tmp_path / "equil"
    windows = tmp_path / "windows"
    equilibration.mkdir()
    windows.mkdir()
    _write_stage(equilibration, "dyn_cold.inp", "dyn_cold.re", restart=None, steps=10)
    _write_stage(windows, "fep_000_0.500.inp", "fep_000.re", restart="fep_000.re", steps=5)
    _write_stage(windows, "fep_001_0.480.inp", "fep_001.re", restart="fep_000.re", steps=5)
    candidates, _ignored = runner._load_equilibration(equilibration)
    mapping = runner._load_windows(windows)
    with pytest.raises(ValueError, match="no equilibration chain"):
        runner._select_equilibration(candidates, mapping)


def test_equilibrated_npz_round_trip(tmp_path: Path, runner) -> None:
    positions = np.arange(12, dtype=np.float64).reshape(4, 3)
    corrections = np.asarray([0.1, -0.2], dtype=np.float64)
    path = tmp_path / "equilibrated.npz"
    np.savez_compressed(
        path,
        positions_angstrom=positions,
        polarisation_corrections=corrections,
    )
    loaded_positions, loaded_corrections = runner._read_start(path)
    assert loaded_positions.shape == positions.shape
    assert np.allclose(loaded_positions, positions)
    assert loaded_corrections is not None
    assert np.allclose(loaded_corrections, corrections)
    bare = tmp_path / "positions.npz"
    np.savez_compressed(bare, coordinates=positions)
    with pytest.raises(ValueError, match="positions_angstrom"):
        runner._read_start(bare)


@pytest.mark.skipif(not (SAMPLE / "1-equil").is_dir(), reason="local Q example is absent")
def test_sample_replica_uses_the_numbered_equilibration_chain(runner) -> None:
    mapping = runner._load_windows(SAMPLE / "2-evb")
    candidates, ignored = runner._load_equilibration(SAMPLE / "1-equil")
    stages, skipped = runner._select_equilibration(candidates, mapping)
    names = [stage.path.name for stage in stages]
    assert ignored == []
    assert names[:9] == [
        "dyn_min_wat_noshake.inp",
        "dyn_min_wat.inp",
        "dyn_min_wat_eq.inp",
        "dyn_cool.inp",
        "dyn_min.inp",
        "dyn_warm30k.inp",
        "dyn_warm150k.inp",
        "dyn_warm300k.inp",
        "dyn_eq300k_1.inp",
    ]
    assert names[-1] == "dyn_eq300k_20.inp"
    assert len(names) == 28
    assert stages[0].restart == ""
    assert stages[0].md.temperature_k == 1.0
    assert stages[0].md.timestep_fs == 0.1
    assert stages[0].shake_solvent is False
    assert set(skipped) == {"dyn_evb.inp", "dyn_eq300k.inp"}
    ordered = runner._branch_order([*stages, *mapping])
    assert ordered[len(stages)].path.name == "fep_000_0.500.inp"
    assert ordered[len(stages)].restart == "dyn_eq300k_20.re"
