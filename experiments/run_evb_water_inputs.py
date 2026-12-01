"""Sample every Q window file in a directory.

Each ``fep_*.inp`` supplies the topology, the FEP file, λ, the temperature,
and the timestep. The run applies Q's sequence, distance, angle, atom, and wall
restraints, the solvent surface restraint, shell restraints, solvent SHAKE,
charge-group LRF, and water polarisation with the Born correction. Dynamics
use a Langevin thermostat. The first stage draws velocities, and later stages
continue them. A Q restart's velocity record is not read.

``--equilibration`` runs the Q MD inputs that prepare those windows. The
chain whose final restart is the one named by the mapping root is propagated
first, and the windows continue from those coordinates. Without that
directory, the root window starts from the topology, or from ``--restart``
when that file is given. ``--restart`` accepts a Q ``.re`` file or an
``equilibrated.npz`` written by an earlier run. Later windows start from the
coordinates of the stage named by their ``restart`` line.

From the repository root:

    python experiments/run_evb_water_inputs.py --platform CPU --steps 50
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from evb_openmm.openmm_engine import ANGSTROM_TO_NM, MappingEngine
from evb_openmm.q6boundary import (
    apply_q6_boundary,
    q6_restraint_energies,
    read_q6_topology_boundary,
)
from evb_openmm.q6convert import convert_q6_system
from evb_openmm.q6io import (
    Q6MDInput,
    parse_q6_md,
    read_q6_polarisation_corrections,
    read_q6_restart,
)
from evb_openmm.q6longrange import (
    LRF_CUTOFF_DEFAULT,
    Q6ChargeGroups,
    Q6LongRange,
    polarisation_shells,
    read_q6_charge_groups,
    water_library_geometry,
)

REPOSITORY = Path(__file__).resolve().parents[1]
DEFAULT_INPUTS = REPOSITORY / "evb_water" / "inputs"
DEFAULT_OUTPUT = REPOSITORY / "evb_water" / "inputs_sample"


@dataclass(frozen=True, slots=True)
class WindowInput:
    path: Path
    md: Q6MDInput
    restart: str
    final: str
    sequence_restraints: tuple[tuple[str, ...], ...]
    distance_restraints: tuple[tuple[str, ...], ...]
    angle_restraints: tuple[tuple[str, ...], ...]
    atom_restraints: tuple[tuple[str, ...], ...]
    wall_restraints: tuple[tuple[str, ...], ...]
    shake_solvent: bool
    lrf: str
    bath_coupling: str


def _file_field(md: Q6MDInput, key: str, path: Path, *, required: bool = True) -> str:
    for row in md.raw.get("files"):
        if row and row[0].lower() == key and len(row) >= 2:
            return row[1]
    if not required:
        return ""
    raise ValueError(f"{path.name} is missing {key} in [files]")


def _window_from_path(path: Path, *, require_restart: bool) -> WindowInput:
    md = parse_q6_md(path)
    if not md.lambdas:
        raise ValueError(f"{path.name} has no [lambdas] row")
    return WindowInput(
        path=path,
        md=md,
        restart=_file_field(md, "restart", path, required=require_restart),
        final=_file_field(md, "final", path),
        sequence_restraints=md.raw.get("sequence_restraints"),
        distance_restraints=md.raw.get("distance_restraints"),
        angle_restraints=md.raw.get("angle_restraints"),
        atom_restraints=md.raw.get("atom_restraints"),
        wall_restraints=md.raw.get("wall_restraints"),
        shake_solvent=(md.raw.scalar("md", "shake_solvent", "on") or "on").lower() != "off",
        lrf=md.raw.scalar("md", "lrf", "off") or "off",
        bath_coupling=md.raw.scalar("md", "bath_coupling", "") or "",
    )


def _load_windows(inputs: Path) -> list[WindowInput]:
    paths = sorted(inputs.glob("fep_*.inp"))
    if not paths:
        raise ValueError(f"no fep_*.inp files in {inputs}")
    windows = [_window_from_path(path, require_restart=True) for path in paths]
    finals = [window.final for window in windows]
    if len(finals) != len(set(finals)):
        raise ValueError("two window files write the same final restart name")
    return windows


def _load_equilibration(inputs: Path) -> tuple[list[WindowInput], list[str]]:
    """Load MD stages, and list inputs that are not dynamics files."""

    paths = sorted(path for path in inputs.glob("*.inp") if path.is_file())
    if not paths:
        raise ValueError(f"no .inp files in {inputs}")
    windows: list[WindowInput] = []
    ignored: list[str] = []
    for path in paths:
        md = parse_q6_md(path)
        if not md.lambdas or not md.raw.get("md"):
            ignored.append(path.name)
            continue
        windows.append(_window_from_path(path, require_restart=False))
    if not windows:
        raise ValueError(f"no equilibration MD inputs in {inputs}")
    return windows, ignored


def _branch_order(windows: list[WindowInput]) -> list[WindowInput]:
    """Root window first, then each restart chain that begins there."""

    finals = [window.final for window in windows]
    if len(finals) != len(set(finals)):
        raise ValueError("two window files write the same final restart name")
    by_final = {window.final: window for window in windows}
    children: dict[str, list[WindowInput]] = {window.final: [] for window in windows}
    roots: list[WindowInput] = []
    for window in windows:
        parent = by_final.get(window.restart)
        if parent is None or parent is window:
            roots.append(window)
        else:
            children[parent.final].append(window)
    ordered: list[WindowInput] = []

    def visit(window: WindowInput) -> None:
        ordered.append(window)
        for child in sorted(children[window.final], key=lambda item: item.path.name):
            visit(child)

    for root in sorted(roots, key=lambda item: item.path.name):
        visit(root)
    if len(ordered) != len(windows):
        raise ValueError("window restart links do not cover every input file")
    return ordered


def _external_restarts(mapping: list[WindowInput]) -> list[str]:
    """Restart names the mapping set does not itself produce."""

    finals = {window.final for window in mapping}
    targets: list[str] = []
    for window in mapping:
        if window.restart and window.restart not in finals and window.restart not in targets:
            targets.append(window.restart)
    return targets


def _choose_writer(candidates: list[WindowInput], final_name: str) -> WindowInput:
    """Prefer the input whose name is the restart it writes."""

    stem = Path(final_name).stem
    matching = [window for window in candidates if window.path.stem == stem]
    pool = matching or candidates
    return max(pool, key=lambda window: (window.md.steps, window.path.name))


def _chain_ending_at(windows: list[WindowInput], target_final: str) -> list[WindowInput]:
    """Walk from a restart name back to the stage that starts the chain."""

    by_final: dict[str, list[WindowInput]] = {}
    for window in windows:
        by_final.setdefault(window.final, []).append(window)
    if target_final not in by_final:
        available = ", ".join(sorted(by_final))
        raise ValueError(
            f"equilibration inputs do not write restart {target_final}. They write: {available}"
        )
    chosen: list[WindowInput] = []
    seen: set[Path] = set()
    final = target_final
    while final and final in by_final:
        writer = _choose_writer(by_final[final], final)
        if writer.path in seen:
            raise ValueError(f"equilibration restart cycle at {writer.path.name}")
        seen.add(writer.path)
        chosen.append(writer)
        final = writer.restart
    chosen.reverse()
    return chosen


def _select_equilibration(
    candidates: list[WindowInput],
    mapping: list[WindowInput],
) -> tuple[list[WindowInput], list[str]]:
    """Keep the stages that produce the restart named by the mapping windows."""

    targets = _external_restarts(mapping)
    if not targets:
        raise ValueError(
            "the mapping inputs do not name a restart written outside the mapping set, "
            "so there is no equilibration chain to run"
        )
    selected: list[WindowInput] = []
    seen: set[Path] = set()
    for target in targets:
        for stage in _chain_ending_at(candidates, target):
            if stage.path not in seen:
                selected.append(stage)
                seen.add(stage.path)
    skipped = [window.path.name for window in candidates if window.path not in seen]
    return _branch_order(selected), skipped


def _read_start(path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    """Coordinates, in angstroms, and shell corrections from ``.re`` or ``.npz``."""

    if path.suffix.lower() == ".npz":
        data = np.load(path)
        if "positions_angstrom" not in data:
            raise ValueError(f"{path.name} has no positions_angstrom array")
        corrections = (
            np.asarray(data["polarisation_corrections"], dtype=np.float64)
            if "polarisation_corrections" in data.files
            else None
        )
        return np.asarray(data["positions_angstrom"], dtype=np.float64), corrections
    return read_q6_restart(path), read_q6_polarisation_corrections(path)


def _write_equilibrated(
    output: Path,
    positions_after: dict[str, np.ndarray],
    corrections_after: dict[str, np.ndarray],
    targets: list[str],
    fallback_corrections: np.ndarray,
) -> list[str]:
    written: list[str] = []
    multiple = len(targets) > 1
    for target in targets:
        name = f"equilibrated_{Path(target).stem}.npz" if multiple else "equilibrated.npz"
        path = output / name
        corrections = corrections_after.get(target, fallback_corrections)
        np.savez_compressed(
            path,
            positions_angstrom=positions_after[target],
            polarisation_corrections=corrections,
        )
        written.append(str(path))
    return written


def _resolve_shared_file(
    name: str,
    inputs: Path,
    override: Path | None,
) -> Path:
    if override is not None:
        path = override.resolve()
        if not path.is_file():
            raise ValueError(f"file not found: {path}")
        return path
    candidates = (
        inputs / name,
        inputs.parent / name,
        inputs.parent / "old_runs" / "run_5" / name,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    looked = ", ".join(str(candidate) for candidate in candidates)
    raise ValueError(f"could not find {name}. Looked in {looked}")


def _shared_settings(windows: list[WindowInput]) -> tuple[str, str, float, float]:
    topologies = {window.md.topology for window in windows}
    feps = {window.md.fep for window in windows}
    if len(topologies) != 1 or len(feps) != 1 or None in topologies or None in feps:
        raise ValueError("the window files do not all name one topology and one FEP")
    cutoffs = {
        (
            window.md.raw.scalar("cut-offs", "solute_solute"),
            window.md.raw.scalar("cut-offs", "q_atom"),
        )
        for window in windows
    }
    if len(cutoffs) != 1:
        raise ValueError("the window files do not share one cutoff pair")
    solute, q_atom = next(iter(cutoffs))
    if solute is None or q_atom is None:
        raise ValueError("a window file is missing solute_solute or q_atom cutoff")
    topology = next(iter(topologies))
    fep = next(iter(feps))
    assert topology is not None and fep is not None
    return topology, fep, float(solute), float(q_atom)


def _select_platform(requested: str) -> tuple[str, str | None]:
    import openmm

    available = [
        openmm.Platform.getPlatform(index).getName()
        for index in range(openmm.Platform.getNumPlatforms())
    ]
    if requested not in available:
        return "CPU", f"{requested} is not an installed OpenMM platform"
    try:
        platform = openmm.Platform.getPlatformByName(requested)
        probe = openmm.System()
        probe.addParticle(1.0)
        integrator = openmm.VerletIntegrator(0.001)
        context = openmm.Context(probe, integrator, platform)
        del context, integrator
        return requested, None
    except openmm.OpenMMException as exc:
        return "CPU", f"{requested} unavailable: {exc}"


def _section_enabled(window: WindowInput, key: str, default: bool) -> bool:
    for section in ("solvent", "water"):
        value = window.md.raw.scalar(section, key)
        if value is not None:
            return value.lower() not in {"off", "false", "no", "0"}
    return default


def _wants_polarisation(window: WindowInput, boundary) -> bool:
    return (
        boundary.sphere is not None
        and boundary.atoms_per_solvent == 3
        and _section_enabled(window, "polarisation", True)
    )


def _make_long_range(
    system,
    groups: Q6ChargeGroups | None,
    boundary,
    window: WindowInput,
    corrections: np.ndarray,
    topology: Path,
    cutoff: float,
) -> Q6LongRange | None:
    apply_lrf = window.lrf.lower() == "on"
    apply_polarisation = _wants_polarisation(window, boundary)
    if not apply_lrf and not apply_polarisation:
        return None
    if apply_lrf and groups is None:
        raise ValueError("lrf is on, but the topology has no charge groups loaded")
    sphere = boundary.sphere
    bond_length, bond_angle = (
        water_library_geometry(topology) if apply_polarisation else (0.0, 0.0)
    )
    lrf_text = window.md.raw.scalar("cut-offs", "lrf")
    interval_text = window.md.raw.scalar("intervals", "non_bond", "10") or "10"
    update_text = None
    for section in ("solvent", "water"):
        update_text = window.md.raw.scalar(section, "pol_update")
        if update_text is not None:
            break
    correction_interval = (
        int(float(update_text))
        if update_text is not None
        else max(1, int(round(100.0 / window.md.timestep_fs)))
    )
    stored_groups = groups if groups is not None else Q6ChargeGroups((), np.zeros(0, dtype=np.int64), 0)
    return Q6LongRange(
        system,
        stored_groups,
        cutoff=cutoff,
        lrf_cutoff=LRF_CUTOFF_DEFAULT if lrf_text is None else float(lrf_text),
        solute_atoms=boundary.solute_atoms,
        atoms_per_solvent=boundary.atoms_per_solvent,
        solvent_center=np.zeros(3) if sphere is None else np.asarray(sphere.solvent_center),
        solvent_radius=0.0 if sphere is None else sphere.solvent_radius,
        solvent_density=0.0 if sphere is None else sphere.solvent_density,
        corrections=corrections,
        apply_lrf=apply_lrf,
        apply_polarisation=apply_polarisation,
        bond_length=bond_length,
        bond_angle=bond_angle,
        lrf_interval=int(float(interval_text)),
        correction_interval=correction_interval,
        apply_born=_section_enabled(window, "charge_correction", apply_polarisation),
    )


def _restraint_positions(window: WindowInput, topology_positions: np.ndarray) -> np.ndarray:
    """Coordinates sequence and shell restraints pull toward.

    Q replaces the topology coordinates when ``[files]`` names ``restraint``.
    That file is a Q restart coordinate record.
    """

    name = _file_field(window.md, "restraint", window.path, required=False)
    if not name:
        return topology_positions
    path = Path(name)
    if not path.is_absolute():
        path = window.path.parent / path
    reference = read_q6_restart(path)
    if reference.shape != topology_positions.shape:
        raise ValueError(
            f"{window.path.name} restraint file {name} has {reference.shape[0]} atoms; "
            f"the topology has {topology_positions.shape[0]}"
        )
    return reference


def _configure_boundary(system, topology_positions, boundary, window, long_range=None):
    def configure(openmm_system) -> None:
        configure.summary = apply_q6_boundary(
            openmm_system,
            system,
            topology_positions,
            sphere=boundary.sphere,
            solute_atoms=boundary.solute_atoms,
            atoms_per_solvent=boundary.atoms_per_solvent,
            sequence_restraints=window.sequence_restraints,
            distance_restraints=window.distance_restraints,
            angle_restraints=window.angle_restraints,
            atom_restraints=window.atom_restraints,
            wall_restraints=window.wall_restraints,
            shake_solvent=window.shake_solvent,
            temperature_k=window.md.temperature_k,
        )
        if long_range is not None:
            long_range.install(openmm_system)

    configure.summary = None
    configure.long_range = long_range
    return configure


def _positions(engine: MappingEngine) -> np.ndarray:
    from openmm import unit

    state = engine.context.getState(getPositions=True)
    return (
        state.getPositions(asNumpy=True).value_in_unit(unit.nanometer) / ANGSTROM_TO_NM
    )


def run(arguments: argparse.Namespace) -> dict[str, object]:
    from openmm import unit

    mapping = _branch_order(_load_windows(arguments.inputs.resolve()))
    if arguments.max_windows is not None:
        mapping = mapping[: arguments.max_windows]
    ignored_inputs: list[str] = []
    skipped_inputs: list[str] = []
    if arguments.equilibration is None:
        stages: list[WindowInput] = []
        windows = mapping
    else:
        candidates, ignored_inputs = _load_equilibration(arguments.equilibration.resolve())
        stages, skipped_inputs = _select_equilibration(candidates, mapping)
        windows = _branch_order([*stages, *mapping])
    equilibration_paths = {stage.path for stage in stages}
    equilibration_finals = {stage.final for stage in stages}
    topology_name, fep_name, solute_cutoff, q_cutoff = _shared_settings(mapping)
    topology = _resolve_shared_file(topology_name, arguments.inputs, arguments.topology)
    fep = _resolve_shared_file(fep_name, arguments.inputs, arguments.fep)
    system, topology_positions = convert_q6_system(
        topology,
        fep,
        environment_cutoff=solute_cutoff,
        q_cutoff=q_cutoff,
    )
    boundary = read_q6_topology_boundary(topology)
    charge_groups = (
        read_q6_charge_groups(topology)
        if any(window.lrf.lower() == "on" for window in windows)
        else None
    )
    shell_count = (
        0
        if boundary.sphere is None
        else len(polarisation_shells(boundary.sphere.solvent_radius))
    )
    file_corrections = np.zeros(shell_count)
    initial_positions = topology_positions
    restart_path = None if arguments.restart is None else arguments.restart.resolve()
    if restart_path is not None:
        restarted, loaded_corrections = _read_start(restart_path)
        if restarted.shape != initial_positions.shape:
            raise ValueError(
                f"restart {restart_path.name} has {restarted.shape[0]} atoms; "
                f"the topology has {initial_positions.shape[0]}"
            )
        initial_positions = restarted
        if loaded_corrections is not None:
            if loaded_corrections.shape != file_corrections.shape:
                raise ValueError(
                    f"restart {restart_path.name} has {loaded_corrections.shape[0]} "
                    f"polarisation shells; the topology has {file_corrections.shape[0]}"
                )
            file_corrections = loaded_corrections
    platform, fallback = _select_platform(arguments.platform)
    if arguments.minimize_iterations:
        from openmm import LocalEnergyMinimizer

        root = windows[0]
        root_weights = np.asarray(root.md.lambdas, dtype=np.float64)
        root_long_range = _make_long_range(
            system,
            charge_groups,
            boundary,
            root,
            file_corrections,
            topology,
            solute_cutoff,
        )
        minimizer = MappingEngine(
            system,
            initial_positions,
            root_weights,
            temperature_k=root.md.temperature_k,
            timestep_fs=root.md.timestep_fs,
            platform=platform,
            seed=arguments.seed,
            configure_openmm=_configure_boundary(
                system,
                _restraint_positions(root, topology_positions),
                boundary,
                root,
                root_long_range,
            ),
        )
        if root_long_range is not None:
            root_long_range.update(
                minimizer.context, initial_positions, root_weights, step_index=0
            )
        LocalEnergyMinimizer.minimize(
            minimizer.context, 10.0, int(arguments.minimize_iterations)
        )
        initial_positions = _positions(minimizer)
        del minimizer
    positions_after: dict[str, np.ndarray] = {}
    corrections_after: dict[str, np.ndarray] = {}
    records: list[dict[str, object]] = []
    energies: list[np.ndarray] = []
    mappings: list[float] = []
    lambdas: list[np.ndarray] = []
    names: list[str] = []
    starting_lrf = None
    carried_velocities = None
    starting_polarisation = None
    starting_openmm_long_range = None

    for index, window in enumerate(windows):
        parent = positions_after.get(window.restart)
        positions = initial_positions if parent is None else parent
        inherited = corrections_after.get(window.restart)
        corrections = file_corrections if inherited is None else inherited
        steps = window.md.steps if arguments.steps is None else arguments.steps
        weights = np.asarray(window.md.lambdas, dtype=np.float64)
        long_range = _make_long_range(
            system,
            charge_groups,
            boundary,
            window,
            corrections,
            topology,
            solute_cutoff,
        )
        reference = _restraint_positions(window, topology_positions)
        configure = _configure_boundary(
            system, reference, boundary, window, long_range
        )
        engine = MappingEngine(
            system,
            positions,
            weights,
            temperature_k=window.md.temperature_k,
            timestep_fs=window.md.timestep_fs,
            platform=platform,
            seed=arguments.seed + index,
            configure_openmm=configure,
        )
        if long_range is not None:
            long_range.update(engine.context, positions, weights, step_index=0)
        if carried_velocities is None:
            engine.context.setVelocitiesToTemperature(
                window.md.temperature_k * unit.kelvin,
                arguments.seed + index,
            )
        else:
            engine.context.setVelocities(
                unit.Quantity(carried_velocities, unit.nanometer / unit.picosecond)
            )
        record_samples = window.path not in equilibration_paths
        if record_samples and starting_lrf is None and long_range is not None:
            starting_lrf = long_range.lrf_kcal_mol
            starting_polarisation = long_range.polarisation_kcal_mol
            plain = MappingEngine(
                system,
                positions,
                weights,
                temperature_k=window.md.temperature_k,
                timestep_fs=window.md.timestep_fs,
                platform=platform,
                seed=arguments.seed,
                configure_openmm=_configure_boundary(
                    system, reference, boundary, window
                ),
            )
            starting_openmm_long_range = (
                engine.evaluate().mapping_energy - plain.evaluate().mapping_energy
            )
            del plain
        started = perf_counter()
        collected: list[np.ndarray] = []
        completed = 0
        while completed < steps:
            increment = min(arguments.sample_interval, steps - completed)
            if long_range is None:
                engine.step(increment)
                completed += increment
            else:
                for _ in range(increment):
                    if completed > 0:
                        long_range.update(
                            engine.context,
                            _positions(engine),
                            weights,
                            step_index=completed,
                            refresh_lrf=completed % long_range.lrf_interval == 0,
                        )
                    engine.step(1)
                    completed += 1
            evaluation = engine.evaluate()
            collected.append(evaluation.state_energies.copy())
            if record_samples:
                energies.append(evaluation.state_energies.copy())
                mappings.append(evaluation.mapping_energy)
                lambdas.append(weights.copy())
                names.append(window.path.name)
        positions_after[window.final] = _positions(engine)
        carried_velocities = np.array(
            engine.context.getState(getVelocities=True)
            .getVelocities(asNumpy=True)
            .value_in_unit(unit.nanometer / unit.picosecond),
            copy=True,
        )
        if long_range is not None:
            corrections_after[window.final] = long_range.corrections.copy()
        elapsed = perf_counter() - started
        del engine
        records.append(
            {
                "input": window.path.name,
                "lambdas": weights.tolist(),
                "role": "equilibration" if window.path in equilibration_paths else "mapping",
                "restart": window.restart,
                "started_from_restart": parent is None and restart_path is not None,
                "started_from_topology": parent is None and restart_path is None,
                "started_from_equilibration": (
                    window.path not in equilibration_paths
                    and window.restart in equilibration_finals
                ),
                "final": window.final,
                "temperature_k": window.md.temperature_k,
                "steps": steps,
                "seconds": elapsed,
                "final_state_energies_kcal_mol": collected[-1].tolist(),
                "q6_boundary": configure.summary,
            }
        )
        label = "equilibration" if window.path in equilibration_paths else "mapping"
        print(
            f"{label}  {window.path.name}  λ={weights.tolist()}  "
            f"{elapsed:.1f}s  E={collected[-1].tolist()}",
            flush=True,
        )

    output = arguments.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    equilibrated_files: list[str] = []
    if stages:
        equilibrated_files = _write_equilibrated(
            output,
            positions_after,
            corrections_after,
            _external_restarts(mapping),
            file_corrections,
        )
    np.savez_compressed(
        output / "samples.npz",
        state_energies_kcal_mol=np.asarray(energies),
        mapping_energies_kcal_mol=np.asarray(mappings),
        lambdas=np.asarray(lambdas),
        windows=np.asarray(names),
    )
    requested_steps = sorted({window.md.steps for window in windows})
    step_note = (
        f"each stage ran {arguments.steps} steps"
        if arguments.steps is not None
        else "each stage ran the step count written in its input file"
    )
    mapping_windows = [window for window in windows if window.path not in equilibration_paths]
    root = mapping_windows[0]
    root_positions = positions_after.get(root.restart, initial_positions)
    restraint_energy = q6_restraint_energies(
        system,
        root_positions,
        _restraint_positions(root, topology_positions),
        sphere=boundary.sphere,
        solute_atoms=boundary.solute_atoms,
        atoms_per_solvent=boundary.atoms_per_solvent,
        sequence_restraints=root.sequence_restraints,
        distance_restraints=root.distance_restraints,
        angle_restraints=root.angle_restraints,
        atom_restraints=root.atom_restraints,
        wall_restraints=root.wall_restraints,
        temperature_k=root.md.temperature_k,
        lambdas=np.asarray(root.md.lambdas, dtype=np.float64),
    )
    lrf_applied = any(window.lrf.lower() == "on" for window in windows)
    polarisation_applied = any(_wants_polarisation(window, boundary) for window in windows)
    unused = [
        "a Q restart's velocities are not read; the first stage draws new velocities "
        "and later stages continue them",
        f"bath_coupling {root.bath_coupling} is not used; the thermostat is Langevin middle at 1/ps",
        f"input step counts are {requested_steps}; {step_note}",
    ]
    if not lrf_applied:
        unused.append("LRF charge-group Taylor terms are not applied")
    elif any(window.lrf.lower() != "on" for window in windows):
        unused.append("LRF charge-group Taylor terms are not applied on windows with lrf off")
    if not polarisation_applied:
        unused.append("water polarisation restraints and the Born correction are not applied")
    elif any(not _wants_polarisation(window, boundary) for window in windows):
        unused.append(
            "water polarisation restraints and the Born correction are not applied on windows with polarisation off"
        )
    if arguments.minimize_iterations and (lrf_applied or polarisation_applied):
        unused.append(
            "minimization holds the LRF expansion and polarisation targets at the starting geometry"
        )
    if restart_path is None:
        for stage in stages:
            if stage.restart and stage.restart not in equilibration_finals:
                unused.append(
                    f"{stage.path.name} names restart {stage.restart}, which this run does not "
                    "produce; that stage starts from the topology coordinates"
                )
    named_topologies = {stage.md.topology for stage in stages}
    if stages and named_topologies != {topology_name}:
        rendered = ", ".join(sorted(str(name) for name in named_topologies))
        unused.append(
            f"equilibration inputs name topology {rendered}; the run uses {topology.name}"
        )
    named_feps = {stage.md.fep for stage in stages}
    if stages and named_feps != {fep_name}:
        rendered = ", ".join(sorted(str(name) for name in named_feps))
        unused.append(f"equilibration inputs name FEP {rendered}; the run uses {fep.name}")
    for stage in stages:
        solute = stage.md.raw.scalar("cut-offs", "solute_solute")
        q_atom = stage.md.raw.scalar("cut-offs", "q_atom")
        solute_differs = solute is not None and float(solute) != solute_cutoff
        q_differs = q_atom is not None and float(q_atom) != q_cutoff
        if solute_differs or q_differs:
            unused.append(
                "equilibration cutoffs that differ from the mapping inputs are not applied; "
                f"the system uses solute {solute_cutoff} Å and q-atom {q_cutoff} Å"
            )
            break
    mapping_records = [record for record in records if record["role"] == "mapping"]
    equilibration_report = None
    if stages:
        equilibration_report = {
            "directory": str(arguments.equilibration.resolve()),
            "stages": [record for record in records if record["role"] == "equilibration"],
            "skipped_inputs": skipped_inputs,
            "ignored_inputs": ignored_inputs,
            "restart_names": _external_restarts(mapping),
            "equilibrated_files": equilibrated_files,
        }
    report: dict[str, object] = {
        "inputs": str(arguments.inputs.resolve()),
        "topology": str(topology),
        "fep": str(fep),
        "restart": None if restart_path is None else str(restart_path),
        "equilibration": equilibration_report,
        "atoms": system.n_atoms,
        "states": system.n_states,
        "windows": mapping_records,
        "platform": platform,
        "platform_fallback": fallback,
        "minimization_iterations": int(arguments.minimize_iterations),
        "environment_cutoff_angstrom": solute_cutoff,
        "q_cutoff_angstrom": q_cutoff,
        "root_restraint_energy_kcal_mol": restraint_energy,
        "starting_lrf_kcal_mol": starting_lrf,
        "starting_polarisation_kcal_mol": starting_polarisation,
        "starting_long_range_openmm_kcal_mol": starting_openmm_long_range,
        "not_applied": unused,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUTS)
    parser.add_argument("--topology", type=Path, default=None)
    parser.add_argument("--fep", type=Path, default=None)
    parser.add_argument(
        "--equilibration",
        type=Path,
        default=None,
        help=(
            "directory of Q MD inputs to run before the mapping windows. "
            "The chain that writes the restart named by the mapping root is used"
        ),
    )
    parser.add_argument(
        "--restart",
        type=Path,
        default=None,
        help=(
            "coordinates for the first stage: a Q .re file or equilibrated.npz. "
            "With --equilibration this starts that chain; otherwise it starts the mapping root"
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--platform", default="CPU")
    parser.add_argument(
        "--steps",
        type=int,
        default=50,
        help="dynamics steps for every equilibration stage and mapping window (default 50)",
    )
    parser.add_argument(
        "--file-steps",
        action="store_true",
        help="use the step count written in each equilibration file and window file",
    )
    parser.add_argument(
        "--minimize-iterations",
        type=int,
        default=200,
        help="minimize before the first stage, including equilibration; 0 skips it",
    )
    parser.add_argument("--sample-interval", type=int, default=10)
    parser.add_argument(
        "--max-windows",
        type=int,
        default=None,
        help="stop after this many mapping windows; equilibration stages still all run",
    )
    parser.add_argument("--seed", type=int, default=20261117)
    arguments = parser.parse_args()
    if arguments.file_steps:
        arguments.steps = None
    elif arguments.steps <= 0 or arguments.sample_interval <= 0:
        raise SystemExit("steps and sample-interval must be positive")
    run(arguments)


if __name__ == "__main__":
    main()
