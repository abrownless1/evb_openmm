"""Static audits for incomplete or internally inconsistent Q6 workflows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

from .q6io import Q6FEP, parse_q6_fep, parse_section_text


class Severity(IntEnum):
    INFO = 0
    WARNING = 1
    ERROR = 2


@dataclass(frozen=True, slots=True)
class AuditFinding:
    code: str
    severity: Severity
    message: str
    path: Path
    line: int | None = None


@dataclass(frozen=True, slots=True)
class Q6Audit:
    directory: Path
    findings: tuple[AuditFinding, ...]
    state_charge_sums: tuple[float, ...] | None

    @property
    def maximum_severity(self) -> Severity:
        return max((item.severity for item in self.findings), default=Severity.INFO)

    def by_code(self, code: str) -> tuple[AuditFinding, ...]:
        return tuple(item for item in self.findings if item.code == code)


def _line_of(path: Path, pattern: str) -> int | None:
    expression = re.compile(pattern, re.IGNORECASE)
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if expression.search(line):
            return number
    return None


def _charge_sums(fep: Q6FEP, path: Path, findings: list[AuditFinding]) -> tuple[float, ...] | None:
    rows = fep.sections.get("change_charges")
    if not rows:
        findings.append(
            AuditFinding(
                "NO_STATE_CHARGES",
                Severity.WARNING,
                "No [change_charges] section was found.",
                path,
            )
        )
        return None
    sums = np.zeros(fep.states)
    seen: set[int] = set()
    for row in rows:
        if len(row) != fep.states + 1:
            findings.append(
                AuditFinding(
                    "CHARGE_COLUMN_COUNT",
                    Severity.ERROR,
                    f"Expected an atom index and {fep.states} charges, got: {' '.join(row)}",
                    path,
                )
            )
            continue
        atom = int(row[0])
        if atom < 1 or atom > len(fep.q_atoms):
            findings.append(
                AuditFinding(
                    "Q_INDEX_RANGE",
                    Severity.ERROR,
                    f"Charge row references Q atom {atom}, outside 1..{len(fep.q_atoms)}.",
                    path,
                )
            )
        if atom in seen:
            findings.append(
                AuditFinding(
                    "DUPLICATE_CHARGE_ROW",
                    Severity.ERROR,
                    f"Q atom {atom} has multiple charge rows.",
                    path,
                )
            )
        seen.add(atom)
        sums += np.asarray([float(value) for value in row[1:]])
    if np.ptp(sums) > 1e-6:
        findings.append(
            AuditFinding(
                "NET_CHARGE_CHANGE",
                Severity.WARNING,
                f"State net charges differ: {sums.tolist()}.",
                path,
            )
        )
    else:
        findings.append(
            AuditFinding(
                "NET_CHARGE_CONSERVED",
                Severity.INFO,
                f"FEP-region net charge is conserved at {sums[0]:.6f}.",
                path,
            )
        )
    return tuple(float(value) for value in sums)


def _audit_q_index_sections(
    fep: Q6FEP, path: Path, findings: list[AuditFinding]
) -> None:
    n_q = len(fep.q_atoms)
    layouts = {
        "change_atoms": (0,),
        "soft_pairs": (0, 1),
        "off_diagonals": (2, 3),
    }
    for section, columns in layouts.items():
        for row in fep.sections.get(section):
            for column in columns:
                if len(row) <= column:
                    findings.append(
                        AuditFinding(
                            "MALFORMED_SECTION_ROW",
                            Severity.ERROR,
                            f"Malformed [{section}] row: {' '.join(row)}",
                            path,
                        )
                    )
                    continue
                atom = int(row[column])
                if atom < 1 or atom > n_q:
                    findings.append(
                        AuditFinding(
                            "Q_INDEX_RANGE",
                            Severity.ERROR,
                            f"[{section}] references Q atom {atom}, outside 1..{n_q}.",
                            path,
                        )
                    )


def _audit_couplings(fep: Q6FEP, path: Path, findings: list[AuditFinding]) -> None:
    rows = fep.sections.get("off_diagonals")
    if not rows:
        findings.append(
            AuditFinding(
                "NO_SAVED_COUPLING",
                Severity.ERROR,
                "No [off_diagonals] records are present.",
                path,
            )
        )
        return
    amplitudes: list[float] = []
    state_pairs: list[tuple[int, int]] = []
    for row in rows:
        if len(row) < 6:
            findings.append(
                AuditFinding(
                    "MALFORMED_COUPLING",
                    Severity.ERROR,
                    f"Malformed coupling row: {' '.join(row)}",
                    path,
                )
            )
            continue
        state_pairs.append((int(row[0]), int(row[1])))
        amplitudes.append(float(row[4]))
    if amplitudes and np.allclose(amplitudes, 0.0):
        findings.append(
            AuditFinding(
                "ZERO_SAVED_COUPLING",
                Severity.ERROR,
                "Every saved off-diagonal amplitude is zero. Qdyn therefore records H12=0; "
                "a Qfep override is required to obtain a coupled EVB surface.",
                path,
                _line_of(path, r"^\s*\[off_diagonals\]"),
            )
        )
    if len(state_pairs) != len(set(state_pairs)):
        findings.append(
            AuditFinding(
                "MULTIPLE_COUPLINGS_PER_STATE_PAIR",
                Severity.WARNING,
                "Multiple distance records target the same state pair. Confirm which single "
                "coupling coordinate Qfep is intended to use.",
                path,
                _line_of(path, r"^\s*\[off_diagonals\]"),
            )
        )


def _has_md_section(path: Path) -> bool:
    try:
        return bool(parse_section_text(path.read_text(encoding="utf-8")).get("md"))
    except (OSError, ValueError):
        return False


def _audit_workflow_files(directory: Path, findings: list[AuditFinding]) -> None:
    inputs = tuple(directory.glob("*.inp"))
    if not any(_has_md_section(path) for path in inputs):
        findings.append(
            AuditFinding(
                "MISSING_MD_WINDOWS",
                Severity.ERROR,
                "No Qdyn [MD]/[lambdas] input is present, so endpoint equilibration, "
                "window overlap, and hysteresis cannot be checked.",
                directory,
            )
        )
    qfep_candidates = tuple(directory.glob("*qfep*")) + tuple(directory.glob("qfep*.inp"))
    if not qfep_candidates:
        findings.append(
            AuditFinding(
                "MISSING_QFEP_CALIBRATION",
                Severity.ERROR,
                "No Qfep input is present. The state-energy shift controlling reaction "
                "free energy and the coupling controlling the barrier are unknown.",
                directory,
            )
        )
    if not tuple(directory.glob("*.top")):
        findings.append(
            AuditFinding(
                "MISSING_TOPOLOGY",
                Severity.ERROR,
                "No generated Q topology is present; single-point state energies cannot "
                "be reproduced.",
                directory,
            )
        )
    if not tuple(directory.glob("*.en")) and not tuple(directory.glob("*.en*")):
        findings.append(
            AuditFinding(
                "MISSING_ENERGY_OUTPUT",
                Severity.WARNING,
                "No Q energy files or free-energy result files are present.",
                directory,
            )
        )

    qprep_input = directory / "qprep.inp"
    if qprep_input.exists():
        for number, line in enumerate(
            qprep_input.read_text(encoding="utf-8").splitlines(), 1
        ):
            fields = line.split("!", 1)[0].split()
            if fields and fields[0].lower() in {"readprm", "readlib", "readpdb"}:
                referenced = directory / fields[1]
                if not referenced.exists():
                    findings.append(
                        AuditFinding(
                            "MISSING_REFERENCED_FILE",
                            Severity.ERROR,
                            f"qprep references missing file {fields[1]!r}.",
                            qprep_input,
                            number,
                        )
                    )


def _audit_qprep_provenance(directory: Path, findings: list[AuditFinding]) -> None:
    qprep_input = directory / "qprep.inp"
    qprep_output = directory / "qprep.out"
    pdb = directory / "wat_nonprot.pdb"
    if not qprep_input.exists() or not qprep_output.exists():
        return
    input_text = qprep_input.read_text(encoding="utf-8")
    output_text = qprep_output.read_text(encoding="utf-8")
    requested = re.search(
        r"boundary\s*\n\s*\d+\s*\n\s*\S+\s*\n\s*([0-9.]+)",
        input_text,
        re.IGNORECASE,
    )
    reported = re.search(
        r"Simulation radius\s*:\s*([0-9.]+)", output_text, re.IGNORECASE
    )
    if requested and reported and not np.isclose(
        float(requested.group(1)), float(reported.group(1))
    ):
        findings.append(
            AuditFinding(
                "STALE_QPREP_OUTPUT",
                Severity.ERROR,
                f"qprep input requests a {requested.group(1)} Å sphere, but qprep output "
                f"reports {reported.group(1)} Å.",
                qprep_output,
                _line_of(qprep_output, r"Simulation radius"),
            )
        )
    if pdb.exists():
        pdb_atoms = sum(
            line.startswith(("ATOM  ", "HETATM"))
            for line in pdb.read_text(encoding="utf-8").splitlines()
        )
        output_count = re.search(r"PDB file contains\s+(\d+)\s+atoms", output_text)
        if output_count and int(output_count.group(1)) != pdb_atoms:
            findings.append(
                AuditFinding(
                    "STALE_QPREP_OUTPUT",
                    Severity.ERROR,
                    f"Current PDB contains {pdb_atoms} explicit atoms, while qprep output "
                    f"reports {output_count.group(1)} input atoms.",
                    qprep_output,
                    _line_of(qprep_output, r"PDB file contains"),
                )
            )


def _audit_reactive_geometry(directory: Path, findings: list[AuditFinding]) -> None:
    pdb = directory / "wat_nonprot.pdb"
    if not pdb.exists():
        return
    coordinates: dict[tuple[str, str], np.ndarray] = {}
    for line in pdb.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        key = (line[17:20].strip(), line[12:16].strip())
        coordinates[key] = np.asarray(
            [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        )
    required = {
        ("CSW", "S"),
        ("CSW", "P"),
        ("HOW", "O1"),
        ("HOW", "H2"),
        ("ASD", "OD1"),
    }
    if not required <= coordinates.keys():
        return

    def distance(first: tuple[str, str], second: tuple[str, str]) -> float:
        return float(np.linalg.norm(coordinates[first] - coordinates[second]))

    sp = distance(("CSW", "S"), ("CSW", "P"))
    op = distance(("HOW", "O1"), ("CSW", "P"))
    h_acceptor = distance(("HOW", "H2"), ("ASD", "OD1"))
    findings.append(
        AuditFinding(
            "REACTIVE_STARTING_DISTANCES",
            Severity.INFO,
            f"Starting distances are S-P={sp:.3f} Å, incoming O-P={op:.3f} Å, "
            f"and transferring H-Asp O={h_acceptor:.3f} Å.",
            pdb,
        )
    )
    if op < 2.1 and h_acceptor < 2.0:
        findings.append(
            AuditFinding(
                "PREORGANIZED_REACTIVE_GEOMETRY",
                Severity.WARNING,
                "The starting cluster is already close to an associative O-P bond and "
                "proton-transfer geometry. Reusing it across windows without independent "
                "endpoint equilibration can bias the barrier downward.",
                pdb,
            )
        )


def _audit_parameter_provenance(directory: Path, findings: list[AuditFinding]) -> None:
    for library in directory.glob("*.lib"):
        text = library.read_text(encoding="utf-8", errors="replace")
        if "don't trust charges" in text.lower():
            findings.append(
                AuditFinding(
                    "UNTRUSTED_PARAMETER_NOTE",
                    Severity.WARNING,
                    "The library explicitly says not to trust its charges. The FEP "
                    "overrides part of this residue using charges from another parameter "
                    "source, so endpoint solvation energies need independent validation.",
                    library,
                    _line_of(library, r"don't trust charges"),
                )
            )


def _data_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for original in path.read_text(encoding="utf-8", errors="replace").splitlines():
        comment_positions = [
            position
            for marker in ("#", "!")
            if (position := original.find(marker)) >= 0
        ]
        value = original[: min(comment_positions, default=len(original))].strip()
        if value:
            lines.append(value)
    return lines


def _audit_archived_runs(directory: Path, findings: list[AuditFinding]) -> None:
    archive = directory / "old_runs"
    if not archive.exists():
        return

    mapper = archive / "q_automapper.log"
    if mapper.exists():
        text = mapper.read_text(encoding="utf-8", errors="replace")
        command = re.search(
            r"q_automapper\.py\s+([-0-9.]+)\s+([-0-9.]+)", text
        )
        alpha = re.search(r"^alpha\s+([-0-9.]+)", text, re.MULTILINE)
        coupling = re.search(r"^hij\s+([-0-9.]+)", text, re.MULTILINE)
        barrier = re.search(r"^dG\*\s+([-0-9.]+)", text, re.MULTILINE)
        reaction = re.search(r"^dG0\s+([-0-9.]+)", text, re.MULTILINE)
        if command and alpha and coupling:
            result_text = ""
            if barrier and reaction:
                result_text = (
                    f" The resulting means were ΔG‡={barrier.group(1)} and "
                    f"ΔG°={reaction.group(1)} kcal/mol."
                )
            findings.append(
                AuditFinding(
                    "PROFILE_FITTED_TO_TARGET",
                    Severity.WARNING,
                    f"q_automapper was explicitly given targets ΔG‡={command.group(1)} "
                    f"and ΔG°={command.group(2)} kcal/mol and fitted "
                    f"alpha={alpha.group(1)}, Hij={coupling.group(1)} kcal/mol."
                    f"{result_text} These outputs are calibration, not prediction.",
                    mapper,
                    _line_of(mapper, r"CMDline"),
                )
            )

    qfep_inputs = sorted(archive.glob("run_*/qfep.inp"))
    qfep_parameters: dict[Path, tuple[float, float, int]] = {}
    for path in qfep_inputs:
        lines = _data_lines(path)
        if len(lines) < 8:
            continue
        skip_fields = lines[2].split()
        alpha = float(lines[5].split()[0])
        coupling = float(lines[7].split()[2])
        skipped = int(skip_fields[1])
        qfep_parameters[path] = (alpha, coupling, skipped)
    parameter_pairs = {(alpha, coupling) for alpha, coupling, _ in qfep_parameters.values()}
    if len(parameter_pairs) > 1:
        rendered = ", ".join(
            f"{path.parent.name}: alpha={values[0]}, Hij={values[1]}"
            for path, values in qfep_parameters.items()
        )
        findings.append(
            AuditFinding(
                "INCONSISTENT_ARCHIVED_QFEP",
                Severity.WARNING,
                "Archived runs do not all use the mapper parameters: " + rendered,
                archive,
            )
        )

    md_inputs = sorted((archive / "tmp").glob("fep_*.inp"))
    if md_inputs and qfep_parameters:
        parsed = parse_section_text(md_inputs[0].read_text(encoding="utf-8"))
        timestep = float(parsed.scalar("md", "stepsize", "1.0") or 1.0)
        energy_interval = float(parsed.scalar("intervals", "energy", "1") or 1.0)
        skipped = next(iter(qfep_parameters.values()))[2]
        discarded_ps = skipped * energy_interval * timestep / 1000.0
        if discarded_ps < 20.0:
            findings.append(
                AuditFinding(
                    "MINIMAL_WINDOW_DISCARD",
                    Severity.WARNING,
                    f"Qfep skips {skipped} records, only {discarded_ps:.1f} ps per "
                    "200 ps window. This is too little to establish equilibration after "
                    "sequential lambda propagation.",
                    next(iter(qfep_parameters)),
                    3,
                )
            )

    archived_topologies = sorted(archive.glob("run_*/wt_st2.top"))
    if archived_topologies:
        header = "\n".join(
            archived_topologies[0]
            .read_text(encoding="utf-8", errors="replace")
            .splitlines()[:12]
        )
        if "PTP1B_3I80" in header:
            findings.append(
                AuditFinding(
                    "ARCHIVED_SYSTEM_MISMATCH",
                    Severity.ERROR,
                    "The archived runs use a 7,166-atom full PTP1B enzyme topology, "
                    "not the current truncated reaction-in-water model. Their fitted "
                    "profile cannot validate the water setup.",
                    archived_topologies[0],
                    2,
                )
            )

    archived_feps = sorted(archive.glob("run_*/PTP1B.fep"))
    if archived_feps:
        path = archived_feps[0]
        try:
            fep = parse_q6_fep(path)
            transferred_h = fep.q_to_topology.get(17)
            other_water_h = fep.q_to_topology.get(16)
            formed_bonds = {
                frozenset((int(row[0]), int(row[1])))
                for row in fep.sections.get("change_bonds")
                if len(row) >= 4 and int(row[2]) == 0 and int(row[3]) != 0
            }
            for row in fep.sections.get("change_torsions"):
                if len(row) < 6 or int(row[4]) != 0 or int(row[5]) == 0:
                    continue
                torsion_atoms = {int(value) for value in row[:4]}
                if (
                    transferred_h is not None
                    and other_water_h is not None
                    and other_water_h in torsion_atoms
                    and transferred_h not in torsion_atoms
                    and any(
                        transferred_h in bond
                        and bool(torsion_atoms & set(bond - {transferred_h}))
                        for bond in formed_bonds
                    )
                ):
                    findings.append(
                        AuditFinding(
                            "WRONG_TRANSFERRED_H_TORSION",
                            Severity.ERROR,
                            f"A product-state torsion uses water H {other_water_h}, but "
                            f"the proton bonded to Asp is H {transferred_h}. Row: "
                            f"{' '.join(row)}.",
                            path,
                            _line_of(path, r"2992\s+2990\s+2991\s+4843"),
                        )
                    )
                    break
        except (OSError, ValueError):
            pass

    logs = sorted(archive.glob("run_*/fep_000_0.500.log"))
    if logs:
        first_log = logs[0]
        text = first_log.read_text(encoding="utf-8", errors="replace")
        if "Failed to read polarisation restraint data" in text:
            findings.append(
                AuditFinding(
                    "POLARIZATION_RESTART_WARNING",
                    Severity.WARNING,
                    "The midpoint restart did not contain readable water-polarization "
                    "restraint state, so each branch began with reconstructed shell state.",
                    first_log,
                    _line_of(first_log, r"Failed to read polarisation restraint data"),
                )
            )
        if "No. of sequence restraints =         3" in text:
            findings.append(
                AuditFinding(
                    "REACTIVE_FRAGMENT_RESTRAINTS",
                    Severity.WARNING,
                    "Asp, phosphocysteine, and the reactive water were restrained with "
                    "force constant 0.5. Restraint sensitivity was not archived.",
                    first_log,
                    _line_of(first_log, r"No\. of sequence restraints"),
                )
            )
    if not any(
        "seed" in path.read_text(encoding="utf-8", errors="replace").lower()
        for path in logs
    ):
        findings.append(
            AuditFinding(
                "MISSING_SEED_PROVENANCE",
                Severity.WARNING,
                "No random seed is recorded for the five archived replicas, and their "
                "initial restart files are absent.",
                archive,
            )
        )


def audit_q6_directory(directory: str | Path) -> Q6Audit:
    root = Path(directory)
    findings: list[AuditFinding] = []
    fep_paths = tuple(root.glob("*.fep"))
    if not fep_paths:
        findings.append(
            AuditFinding("MISSING_FEP", Severity.ERROR, "No FEP file was found.", root)
        )
        return Q6Audit(root, tuple(findings), None)
    if len(fep_paths) > 1:
        findings.append(
            AuditFinding(
                "MULTIPLE_FEP_FILES",
                Severity.WARNING,
                "Multiple FEP files are present; auditing the first in lexical order.",
                root,
            )
        )
    fep_path = sorted(fep_paths)[0]
    try:
        fep = parse_q6_fep(fep_path)
    except (ValueError, OSError) as exc:
        findings.append(
            AuditFinding("FEP_PARSE_ERROR", Severity.ERROR, str(exc), fep_path)
        )
        return Q6Audit(root, tuple(findings), None)

    _audit_q_index_sections(fep, fep_path, findings)
    charges = _charge_sums(fep, fep_path, findings)
    _audit_couplings(fep, fep_path, findings)
    _audit_workflow_files(root, findings)
    _audit_qprep_provenance(root, findings)
    _audit_reactive_geometry(root, findings)
    _audit_parameter_provenance(root, findings)
    _audit_archived_runs(root, findings)
    findings.sort(key=lambda item: (-int(item.severity), str(item.path), item.line or 0))
    return Q6Audit(root, tuple(findings), charges)


def format_audit(audit: Q6Audit) -> str:
    lines = [f"Q6 audit: {audit.directory}"]
    for finding in audit.findings:
        location = str(finding.path)
        if finding.line is not None:
            location += f":{finding.line}"
        lines.append(
            f"[{finding.severity.name}] {finding.code} {location}: {finding.message}"
        )
    if audit.state_charge_sums is not None:
        lines.append(f"State charge sums: {list(audit.state_charge_sums)}")
    return "\n".join(lines)
