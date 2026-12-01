"""Readers for Q6 text inputs and the portable evb-openmm topology.

Q topology files are formatted sequential records rather than a stable
self-describing format. :func:`read_q_topology_numeric` intentionally exposes
only the principal numeric blocks. Production conversion should retain the
source file hash and report unparsed blocks instead of guessing.
"""

from __future__ import annotations

import json
import re
import struct
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .model import (
    Angle,
    AngleParameter,
    Atom,
    Bond,
    BondParameter,
    Boundary,
    Coupling,
    Electrostatics,
    EVBSystem,
    LJType,
    Mode,
    NonbondedSettings,
    Torsion,
    TorsionParameter,
    canonical_pair,
)

_SECTION = re.compile(r"^\s*\[([^\]]+)]\s*$")
_LINE_LABEL = re.compile(r"^\s*\d+\|")
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?")


@dataclass(frozen=True, slots=True)
class Q6SectionFile:
    sections: Mapping[str, tuple[tuple[str, ...], ...]]

    def get(self, name: str) -> tuple[tuple[str, ...], ...]:
        return self.sections.get(name.lower(), ())

    def scalar(self, section: str, key: str, default: str | None = None) -> str | None:
        key = key.lower()
        for row in self.get(section):
            if row and row[0].lower() == key:
                return " ".join(row[1:])
        return default


@dataclass(frozen=True, slots=True)
class Q6FEP:
    states: int
    q_atoms: tuple[int, ...]
    topology_atoms: tuple[int, ...]
    sections: Q6SectionFile

    @property
    def q_to_topology(self) -> dict[int, int]:
        return dict(zip(self.q_atoms, self.topology_atoms, strict=True))


@dataclass(frozen=True, slots=True)
class Q6MDInput:
    steps: int
    timestep_fs: float
    temperature_k: float
    lambdas: tuple[float, ...]
    topology: str | None
    fep: str | None
    boundary: Boundary
    raw: Q6SectionFile


@dataclass(frozen=True, slots=True)
class QTopologyNumeric:
    title: str
    forcefield: str
    solute_atoms: int
    coordinates: np.ndarray
    atom_type_codes: np.ndarray
    charges: np.ndarray
    bonds: np.ndarray
    bond_parameters: np.ndarray
    angles: np.ndarray
    angle_parameters: np.ndarray
    torsions: np.ndarray
    torsion_parameters: np.ndarray
    impropers: np.ndarray
    improper_parameters: np.ndarray
    improper_type: int
    atom_type_names: tuple[str, ...]
    atom_type_masses: np.ndarray
    atom_type_a: np.ndarray
    atom_type_b: np.ndarray
    atom_type_a14: np.ndarray
    atom_type_b14: np.ndarray
    exclusions: frozenset[tuple[int, int]]
    pairs14: frozenset[tuple[int, int]]
    combination_rule: str
    coulomb_constant: float
    el14_scale: float


def parse_section_text(text: str) -> Q6SectionFile:
    sections: dict[str, list[tuple[str, ...]]] = {}
    current: str | None = None
    for line_number, original in enumerate(text.splitlines(), 1):
        comment_positions = [
            position
            for marker in ("!", "#")
            if (position := original.find(marker)) >= 0
        ]
        content = original[: min(comment_positions, default=len(original))].strip()
        if not content:
            continue
        match = _SECTION.match(content)
        if match:
            current = match.group(1).strip().lower()
            sections.setdefault(current, [])
            continue
        if current is None:
            # Q6 accepts boundary keywords outside sections. Preserve them.
            current = "_preamble"
            sections.setdefault(current, [])
        fields = tuple(content.split())
        if fields:
            sections[current].append(fields)
        elif original:
            raise ValueError(f"could not parse line {line_number}")
    return Q6SectionFile({key: tuple(value) for key, value in sections.items()})


def read_section_file(path: str | Path) -> Q6SectionFile:
    return parse_section_text(Path(path).read_text(encoding="utf-8"))


def parse_q6_fep(path: str | Path) -> Q6FEP:
    parsed = read_section_file(path)
    states_text = parsed.scalar("fep", "states")
    if states_text is None:
        raise ValueError("Q6 FEP input is missing '[FEP] states'")
    states = int(states_text)
    atoms = parsed.get("atoms")
    if not atoms:
        raise ValueError("Q6 FEP input is missing [atoms]")
    q_atoms: list[int] = []
    topology_atoms: list[int] = []
    for row in atoms:
        if len(row) < 2:
            raise ValueError(f"invalid [atoms] row: {' '.join(row)}")
        q_atoms.append(int(row[0]))
        topology_atoms.append(int(row[1]))
    if sorted(q_atoms) != list(range(1, len(q_atoms) + 1)):
        raise ValueError("Q atom indices must be contiguous and one based")
    if len(set(topology_atoms)) != len(topology_atoms):
        raise ValueError("a topology atom is mapped to multiple Q atoms")
    return Q6FEP(states, tuple(q_atoms), tuple(topology_atoms), parsed)


def parse_q6_md(path: str | Path) -> Q6MDInput:
    parsed = read_section_file(path)

    def value(key: str, default: str) -> str:
        result = parsed.scalar("md", key, default)
        assert result is not None
        return result

    file_rows = {row[0].lower(): row[1] for row in parsed.get("files") if len(row) >= 2}
    lambda_rows = parsed.get("lambdas")
    lambdas = tuple(float(item) for row in lambda_rows for item in row)
    preamble = {field.lower() for row in parsed.get("_preamble") for field in row}
    boundary = (
        Boundary.PERIODIC
        if "periodic" in preamble or parsed.get("pbc")
        else Boundary.SPHERE
        if "sphere" in preamble
        else Boundary.VACUUM
    )
    return Q6MDInput(
        steps=int(value("steps", "0")),
        timestep_fs=float(value("stepsize", "1.0")),
        temperature_k=float(value("temperature", "300.0")),
        lambdas=lambdas,
        topology=file_rows.get("topology"),
        fep=file_rows.get("fep"),
        boundary=boundary,
        raw=parsed,
    )


def _tuple_parameters(
    rows: Iterable[Mapping[str, Any] | None],
    parameter_type: type[BondParameter] | type[AngleParameter] | type[TorsionParameter],
) -> tuple[Any | None, ...]:
    return tuple(None if row is None else parameter_type(**row) for row in rows)


def load_portable_system(path: str | Path) -> tuple[EVBSystem, np.ndarray]:
    """Load the explicit, versioned JSON representation used for reproducibility."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported portable topology schema_version")
    atoms = tuple(
        Atom(
            index=index,
            name=item["name"],
            mass=float(item["mass"]),
            charges=tuple(float(x) for x in item["charges"]),
            lj_types=tuple(item["lj_types"]),
        )
        for index, item in enumerate(data["atoms"])
    )
    lj_types = tuple(LJType(**item) for item in data["lj_types"])
    bonds = tuple(
        Bond(
            atoms=tuple(item["atoms"]),
            parameters=_tuple_parameters(item["parameters"], BondParameter),
        )
        for item in data.get("bonds", [])
    )
    angles = tuple(
        Angle(
            atoms=tuple(item["atoms"]),
            parameters=_tuple_parameters(item["parameters"], AngleParameter),
        )
        for item in data.get("angles", [])
    )
    torsions = tuple(
        Torsion(
            atoms=tuple(item["atoms"]),
            parameters=_tuple_parameters(item["parameters"], TorsionParameter),
        )
        for item in data.get("torsions", [])
    )
    couplings = tuple(
        Coupling(
            states=tuple(item["states"]),
            atoms=None if item.get("atoms") is None else tuple(item["atoms"]),
            amplitude=float(item["amplitude"]),
            mu=float(item.get("mu", 0.0)),
            reference=float(item.get("reference", 0.0)),
            eta=float(item.get("eta", 0.0)),
        )
        for item in data.get("couplings", [])
    )
    exclusions = tuple(
        frozenset(canonical_pair(*pair) for pair in state_pairs)
        for state_pairs in data.get("exclusions", [])
    )
    pairs14 = tuple(
        frozenset(canonical_pair(*pair) for pair in state_pairs)
        for state_pairs in data.get("pairs14", [])
    )
    nb_data = dict(data.get("nonbonded", {}))
    if "electrostatics" in nb_data:
        nb_data["electrostatics"] = Electrostatics(nb_data["electrostatics"])
    box_data = data.get("box_vectors")
    box_vectors = (
        None
        if box_data is None
        else tuple(tuple(float(component) for component in vector) for vector in box_data)
    )
    system = EVBSystem(
        atoms=atoms,
        lj_types=lj_types,
        bonds=bonds,
        angles=angles,
        torsions=torsions,
        exclusions=exclusions,
        pairs14=pairs14,
        soft_pairs=frozenset(canonical_pair(*pair) for pair in data.get("soft_pairs", [])),
        couplings=couplings,
        state_shifts=tuple(float(x) for x in data.get("state_shifts", [])),
        q_atoms=frozenset(int(x) for x in data.get("q_atoms", [])),
        nonbonded=NonbondedSettings(**nb_data),
        boundary=Boundary(data.get("boundary", "vacuum")),
        box_vectors=box_vectors,
        mode=Mode(data.get("mode", "q6_compat")),
        metadata=tuple(sorted((str(k), str(v)) for k, v in data.get("metadata", {}).items())),
    )
    positions = np.asarray(data["positions"], dtype=np.float64)
    if positions.shape != (system.n_atoms, 3):
        raise ValueError("portable topology has inconsistent positions")
    return system, positions


def load_example(directory: str | Path) -> tuple[EVBSystem, np.ndarray]:
    directory = Path(directory)
    system, positions = load_portable_system(directory / "system.json")
    fep_path = directory / "reaction.fep"
    if fep_path.exists():
        fep = parse_q6_fep(fep_path)
        if fep.states != system.n_states:
            raise ValueError("Q6 FEP and portable system disagree on state count")
        expected = {index + 1 for index in system.q_atoms}
        if expected and set(fep.topology_atoms) != expected:
            raise ValueError("Q6 FEP and portable system disagree on Q atoms")
    return system, positions


def _clean_numeric_line(line: str) -> str:
    return _LINE_LABEL.sub("", line).replace("D", "E").replace("d", "e")


def _collect_numbers(lines: list[str], start: int, count: int) -> tuple[list[float], int]:
    values: list[float] = []
    cursor = start
    while len(values) < count and cursor < len(lines):
        line = _clean_numeric_line(lines[cursor]).split("=", 1)[0]
        values.extend(float(item) for item in _NUMBER.findall(line))
        cursor += 1
    if len(values) < count:
        raise ValueError(f"numeric Q topology block ended after {len(values)} of {count} values")
    return values[:count], cursor


def _find_line(lines: list[str], phrase: str) -> int:
    for index, line in enumerate(lines):
        if phrase.lower() in line.lower():
            return index
    raise ValueError(f"Q topology block not found: {phrase}")


def _interaction_block(
    lines: list[str], header_phrase: str, width: int
) -> tuple[np.ndarray, int]:
    header = _find_line(lines, header_phrase)
    count = int(float(_NUMBER.findall(_clean_numeric_line(lines[header]).split("=")[0])[0]))
    values, _ = _collect_numbers(lines, header + 1, count * width)
    array = np.asarray(values, dtype=np.int64).reshape(-1, width)
    if array.size:
        array[:, :-1] -= 1
    return array, header


def _parameter_block(
    lines: list[str], header_phrase: str, width: int
) -> tuple[np.ndarray, int]:
    header = _find_line(lines, header_phrase)
    count = int(float(_NUMBER.findall(_clean_numeric_line(lines[header]).split("=")[0])[0]))
    values, _ = _collect_numbers(lines, header + 1, count * width)
    return np.asarray(values, dtype=np.float64).reshape(-1, width), header


def _pair_matrix(
    lines: list[str],
    short_phrase: str,
    long_phrase: str,
    solute_atoms: int,
) -> frozenset[tuple[int, int]]:
    short_header = _find_line(lines, short_phrase)
    bit_rows: list[str] = []
    cursor = short_header + 1
    while cursor < len(lines) and re.fullmatch(r"[01]+", lines[cursor].strip()):
        bit_rows.append(lines[cursor].strip())
        cursor += 1
    bits = "".join(bit_rows)
    if not bits or len(bits) % solute_atoms:
        raise ValueError(f"invalid Q topology pair matrix after {short_phrase!r}")
    neighbor_range = len(bits) // solute_atoms
    pairs = {
        (atom, atom + offset)
        for atom in range(solute_atoms)
        for offset in range(1, neighbor_range + 1)
        if bits[atom * neighbor_range + offset - 1] == "1"
    }

    long_header = _find_line(lines, long_phrase)
    long_count = int(
        float(_NUMBER.findall(_clean_numeric_line(lines[long_header]).split("=")[0])[0])
    )
    if long_count:
        values, _ = _collect_numbers(lines, long_header + 1, long_count * 2)
        pairs.update(
            canonical_pair(int(values[index]) - 1, int(values[index + 1]) - 1)
            for index in range(0, len(values), 2)
        )
    return frozenset(pairs)


def read_q_topology_numeric(path: str | Path) -> QTopologyNumeric:
    """Read stable numeric blocks from a formatted Q topology file.

    This supports conversion and auditing, not every historical Q topology
    variant. Indices are converted to zero based.
    """

    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    title = next((line[6:].strip() for line in lines if line.startswith("TITLE ")), "")
    forcefield = next((line[11:].strip() for line in lines if line.startswith("FORCEFIELD ")), "")

    atom_header = _find_line(lines, "Total no. of atoms")
    atom_count_text = _clean_numeric_line(lines[atom_header]).split("=")[0]
    atom_counts = [int(float(x)) for x in _NUMBER.findall(atom_count_text)]
    n_atoms = atom_counts[0]
    n_solute_atoms = atom_counts[1]
    coordinates, _ = _collect_numbers(lines, atom_header + 1, n_atoms * 3)

    iac_header = _find_line(lines, "No. of integer atom codes")
    iac, _ = _collect_numbers(lines, iac_header + 1, n_atoms)

    bond_array, _ = _interaction_block(lines, "No. of bonds, no. of solute bonds", 3)
    bond_parameter_array, _ = _parameter_block(lines, "No. of bond codes", 3)
    angle_array, _ = _interaction_block(lines, "No. of angles, no. of solute angles", 4)
    angle_parameter_array, _ = _parameter_block(lines, "No. of angle codes", 5)
    torsion_array, _ = _interaction_block(
        lines, "No. of torsions, solute torsions", 5
    )
    torsion_parameter_array, _ = _parameter_block(lines, "No. of torsion codes", 5)
    improper_array, _ = _interaction_block(
        lines, "No. of impropers, solute impr.", 5
    )
    improper_parameter_array, improper_parameter_header = _parameter_block(
        lines, "No. of improper codes", 3
    )
    improper_parameter_header_values = [
        int(float(value))
        for value in _NUMBER.findall(
            _clean_numeric_line(lines[improper_parameter_header]).split("=")[0]
        )
    ]
    improper_type = improper_parameter_header_values[1]

    charge_header = _find_line(lines, "No. of atomic charges")
    charges, _ = _collect_numbers(lines, charge_header + 1, n_atoms)

    type_header = _find_line(lines, "No. of atom types")
    n_types = int(
        float(_NUMBER.findall(_clean_numeric_line(lines[type_header]).split("=")[0])[0])
    )
    rule_line = lines[type_header + 1]
    rule_value = int(float(_NUMBER.findall(rule_line)[0]))
    scaling_line = lines[type_header + 2]
    scaling = [float(x) for x in _NUMBER.findall(scaling_line)]
    if len(scaling) < 2:
        raise ValueError("could not read Q topology electrostatic constants")

    mass_header = _find_line(lines, "Masses:")
    masses, _ = _collect_numbers(lines, mass_header + 1, n_types)
    a_header = _find_line(lines, "sqrt (Aii) normal:")
    atom_type_a, _ = _collect_numbers(lines, a_header + 1, n_types)
    b_header = _find_line(lines, "sqrt (Bii) normal:")
    atom_type_b, _ = _collect_numbers(lines, b_header + 1, n_types)
    a14_header = _find_line(lines, "sqrt (Aii) 1-4:")
    atom_type_a14, _ = _collect_numbers(lines, a14_header + 1, n_types)
    b14_header = _find_line(lines, "sqrt (Bii) 1-4:")
    atom_type_b14, _ = _collect_numbers(lines, b14_header + 1, n_types)

    type_name_header = _find_line(lines, "No. of atom types:")
    type_names: list[str] = []
    cursor = type_name_header + 1
    while len(type_names) < n_types and cursor < len(lines):
        type_names.extend(lines[cursor].split())
        cursor += 1
    if len(type_names) != n_types:
        raise ValueError(
            f"atom type name block ended after {len(type_names)} of {n_types} names"
        )

    pairs14 = _pair_matrix(
        lines,
        "No. of 1-4 neighbours.",
        "No. of long 1-4 nbrs",
        n_solute_atoms,
    )
    exclusions = _pair_matrix(
        lines,
        "No. of exclusions. exclusion list",
        "No. of long exclusions",
        n_solute_atoms,
    )

    return QTopologyNumeric(
        title=title,
        forcefield=forcefield,
        solute_atoms=n_solute_atoms,
        coordinates=np.asarray(coordinates).reshape(-1, 3),
        atom_type_codes=np.asarray(iac, dtype=np.int64) - 1,
        charges=np.asarray(charges),
        bonds=bond_array,
        bond_parameters=bond_parameter_array,
        angles=angle_array,
        angle_parameters=angle_parameter_array,
        torsions=torsion_array,
        torsion_parameters=torsion_parameter_array,
        impropers=improper_array,
        improper_parameters=improper_parameter_array,
        improper_type=improper_type,
        atom_type_names=tuple(type_names),
        atom_type_masses=np.asarray(masses),
        atom_type_a=np.asarray(atom_type_a),
        atom_type_b=np.asarray(atom_type_b),
        atom_type_a14=np.asarray(atom_type_a14),
        atom_type_b14=np.asarray(atom_type_b14),
        exclusions=exclusions,
        pairs14=pairs14,
        combination_rule="geometric" if rule_value == 1 else "arithmetic",
        el14_scale=scaling[0],
        coulomb_constant=scaling[1],
    )


def _fortran_records(path: str | Path) -> list[bytes]:
    data = Path(path).read_bytes()
    records: list[bytes] = []
    cursor = 0
    while cursor + 8 <= len(data):
        (size,) = struct.unpack_from("<i", data, cursor)
        if size < 0 or cursor + 8 + size > len(data):
            break
        cursor += 4
        payload = data[cursor : cursor + size]
        cursor += size
        (closing,) = struct.unpack_from("<i", data, cursor)
        cursor += 4
        if closing != size:
            raise ValueError(f"Q restart record length marker disagrees in {path}")
        records.append(payload)
    return records


def read_q6_restart(path: str | Path) -> np.ndarray:
    """Read coordinates, in angstroms, from a Q6 unformatted restart file.

    The restart is four Fortran records: a version integer, one integer count
    followed by coordinates, the same layout for velocities, and a short
    trailer. Velocities are left unused because their unit is not the OpenMM
    velocity unit.
    """

    records = _fortran_records(path)
    if len(records) < 2 or len(records[1]) < 4:
        raise ValueError(f"Q restart {path} does not contain a coordinate record")
    count = struct.unpack_from("<i", records[1])[0]
    coordinates = np.frombuffer(records[1], dtype="<f8", offset=4)
    if count != coordinates.size or count % 3 != 0:
        raise ValueError(
            f"Q restart {path} coordinate record has {coordinates.size} values, "
            f"not the declared {count}"
        )
    return np.array(coordinates, dtype=np.float64).reshape(-1, 3)


def read_q6_polarisation_corrections(path: str | Path) -> np.ndarray | None:
    """Read the shell angle corrections, in radians, from a Q6 restart trailer.

    Q stores one integer shell count and one double per shell after the
    velocities. A restart without that record has no corrections.
    """

    records = _fortran_records(path)
    if len(records) < 4 or len(records[-1]) < 4:
        return None
    count = struct.unpack_from("<i", records[-1])[0]
    if count <= 0 or 4 + 8 * count != len(records[-1]):
        return None
    values = np.frombuffer(records[-1], dtype="<f8", offset=4, count=count)
    return np.array(values, dtype=np.float64)
