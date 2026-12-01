from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evb_openmm.audit import Severity, audit_q6_directory
from evb_openmm.q6convert import convert_q6_system
from evb_openmm.q6io import parse_q6_fep, read_q_topology_numeric

WATER_DIRECTORY = Path(__file__).parents[1] / "evb_water"
pytestmark = pytest.mark.skipif(
    not (WATER_DIRECTORY / "wat_test.top").is_file(),
    reason="evb_water inputs are local and are not in the repository",
)


def test_ptp1b_water_fep_parses_hash_comments_and_conserves_charge() -> None:
    fep = parse_q6_fep(WATER_DIRECTORY / "PTP1B_st2.fep")
    assert fep.states == 2
    assert len(fep.q_atoms) == 17
    assert max(fep.topology_atoms) == 25

    charges = np.zeros(2)
    for row in fep.sections.get("change_charges"):
        charges += np.asarray([float(value) for value in row[1:]])
    assert np.allclose(charges, [-3.0, -3.0])


def test_ptp1b_water_topology_converts_to_state_dependent_system() -> None:
    topology = read_q_topology_numeric(WATER_DIRECTORY / "wat_test.top")
    assert topology.coordinates.shape == (3403, 3)
    assert topology.bonds.shape == (3400, 3)
    assert topology.angles.shape == (1161, 4)
    assert topology.torsions.shape == (32, 5)
    assert topology.impropers.shape == (1, 5)
    assert len(topology.atom_type_names) == 59
    assert len(topology.exclusions) == 57
    assert len(topology.pairs14) == 30

    system, positions = convert_q6_system(
        WATER_DIRECTORY / "wat_test.top",
        WATER_DIRECTORY / "PTP1B_st2.fep",
    )
    assert system.n_atoms == 3403
    assert positions.shape == (system.n_atoms, 3)
    assert system.q_atoms == frozenset(range(4, 10)) | frozenset(range(14, 25))
    assert np.allclose(
        [sum(atom.charges[state] for atom in system.atoms) for state in range(2)],
        [-3.0, -3.0],
    )
    assert len(system.exclusions[0]) == len(system.exclusions[1]) == 3435
    assert len(system.pairs14[0]) == 30
    assert len(system.pairs14[1]) == 29
    assert system.lj_type_map()["O2"].soft_c == 90.0
    assert system.lj_type_map()["O2"].soft_alpha == 2.5


def test_ptp1b_water_audit_captures_calibration_and_archive_mismatch() -> None:
    audit = audit_q6_directory(WATER_DIRECTORY)
    codes = {finding.code for finding in audit.findings}
    assert audit.maximum_severity is Severity.ERROR
    assert audit.state_charge_sums is not None
    assert np.allclose(audit.state_charge_sums, [-3.0, -3.0])
    assert {
        "ZERO_SAVED_COUPLING",
        "MISSING_QFEP_CALIBRATION",
        "MISSING_MD_WINDOWS",
        "STALE_QPREP_OUTPUT",
        "PREORGANIZED_REACTIVE_GEOMETRY",
        "UNTRUSTED_PARAMETER_NOTE",
        "PROFILE_FITTED_TO_TARGET",
        "ARCHIVED_SYSTEM_MISMATCH",
        "WRONG_TRANSFERRED_H_TORSION",
        "INCONSISTENT_ARCHIVED_QFEP",
        "MINIMAL_WINDOW_DISCARD",
        "MISSING_SEED_PROVENANCE",
        "POLARIZATION_RESTART_WARNING",
        "REACTIVE_FRAGMENT_RESTRAINTS",
    } <= codes
    assert "MISSING_TOPOLOGY" not in codes
    assert "MISSING_REFERENCED_FILE" not in codes
    # Changed bonded terms use topology indices in Q6, so values greater than
    # the 17 Q atoms are valid and must not be diagnosed as Q-index errors.
    assert "Q_INDEX_RANGE" not in codes
