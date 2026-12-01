"""Immutable data model shared by parsers, reference code, and OpenMM builders.

Internal units follow Q6 input conventions: angstrom, kcal/mol, atomic mass
units, elementary charge, degrees in serialized input and radians in models.
Atom indices are always zero based after parsing.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class Boundary(str, Enum):
    VACUUM = "vacuum"
    SPHERE = "sphere"
    PERIODIC = "periodic"


class Electrostatics(str, Enum):
    CUTOFF = "cutoff"
    Q6_LRF = "q6_lrf"
    PME = "pme"


class Mode(str, Enum):
    Q6_COMPAT = "q6_compat"
    EXPERIMENTAL = "experimental"


@dataclass(frozen=True, slots=True)
class LJType:
    """Q-style square-root Lennard-Jones coefficients.

    For a geometric combination rule, pair energy is
    ``ai*aj/r**12 - bi*bj/r**6``. ``a14`` and ``b14`` are used for 1-4 pairs.
    """

    name: str
    a: float
    b: float
    mass: float
    a14: float | None = None
    b14: float | None = None
    soft_c: float = 0.0
    soft_alpha: float = 0.0

    def __post_init__(self) -> None:
        if self.mass <= 0:
            raise ValueError(f"mass must be positive for LJ type {self.name!r}")
        if min(self.a, self.b) < 0:
            raise ValueError("Q-style LJ square-root coefficients cannot be negative")
        if (self.a14 is None) != (self.b14 is None):
            raise ValueError("a14 and b14 must either both be set or both be omitted")
        if self.soft_c < 0 or self.soft_alpha < 0:
            raise ValueError("soft-pair exponential coefficients cannot be negative")

    @property
    def pair14(self) -> tuple[float, float]:
        return (
            self.a if self.a14 is None else self.a14,
            self.b if self.b14 is None else self.b14,
        )


@dataclass(frozen=True, slots=True)
class Atom:
    index: int
    name: str
    mass: float
    charges: tuple[float, ...]
    lj_types: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.index < 0 or self.mass <= 0:
            raise ValueError("atom index must be non-negative and mass positive")
        if not self.charges or len(self.charges) != len(self.lj_types):
            raise ValueError("each atom needs one charge and LJ type per state")
        if not np.all(np.isfinite(self.charges)):
            raise ValueError("charges must be finite")


@dataclass(frozen=True, slots=True)
class BondParameter:
    force_constant: float
    equilibrium: float
    morse_depth: float | None = None

    def __post_init__(self) -> None:
        if self.force_constant < 0 or self.equilibrium <= 0:
            raise ValueError("invalid bond parameter")
        if self.morse_depth is not None and self.morse_depth <= 0:
            raise ValueError("Morse depth must be positive")


@dataclass(frozen=True, slots=True)
class AngleParameter:
    force_constant: float
    equilibrium: float

    def __post_init__(self) -> None:
        if self.force_constant < 0 or not 0 <= self.equilibrium <= np.pi:
            raise ValueError("invalid angle parameter")


@dataclass(frozen=True, slots=True)
class TorsionParameter:
    force_constant: float
    periodicity: int
    phase: float
    paths: float = 1.0

    def __post_init__(self) -> None:
        if self.periodicity == 0 or self.paths <= 0:
            raise ValueError("torsion periodicity must be nonzero and paths positive")


@dataclass(frozen=True, slots=True)
class Bond:
    atoms: tuple[int, int]
    parameters: tuple[BondParameter | None, ...]


@dataclass(frozen=True, slots=True)
class Angle:
    atoms: tuple[int, int, int]
    parameters: tuple[AngleParameter | None, ...]


@dataclass(frozen=True, slots=True)
class Torsion:
    atoms: tuple[int, int, int, int]
    parameters: tuple[TorsionParameter | None, ...]


@dataclass(frozen=True, slots=True)
class Coupling:
    states: tuple[int, int]
    atoms: tuple[int, int] | None
    amplitude: float
    mu: float = 0.0
    reference: float = 0.0
    eta: float = 0.0

    def __post_init__(self) -> None:
        i, j = self.states
        if i < 0 or j <= i:
            raise ValueError("coupling states must be an ordered pair i < j")
        if self.atoms is None and any((self.mu, self.reference, self.eta)):
            raise ValueError("distance-dependent coupling requires an atom pair")

    def value(
        self,
        positions: FloatArray,
        box_vectors: tuple[
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
        ]
        | None = None,
    ) -> float:
        if self.atoms is None:
            return self.amplitude
        a, b = self.atoms
        displacement = positions[a] - positions[b]
        if box_vectors is not None:
            box = np.asarray(box_vectors, dtype=np.float64)
            fractional = displacement @ np.linalg.inv(box)
            fractional -= np.round(fractional)
            displacement = fractional @ box
        r = float(np.linalg.norm(displacement))
        dr = r - self.reference
        return self.amplitude * float(np.exp(-self.mu * dr - self.eta * dr * dr))


@dataclass(frozen=True, slots=True)
class NonbondedSettings:
    coulomb_constant: float = 332.063713299
    cutoff: float | None = None
    q_cutoff: float | None = None
    lrf_cutoff: float | None = None
    dielectric: float = 1.0
    reaction_field_dielectric: float = 78.3
    el14_scale: float = 0.5
    combination_rule: str = "geometric"
    electrostatics: Electrostatics = Electrostatics.CUTOFF

    def __post_init__(self) -> None:
        if self.combination_rule not in {"geometric", "arithmetic"}:
            raise ValueError("combination_rule must be geometric or arithmetic")
        if self.dielectric <= 0 or self.reaction_field_dielectric <= 0:
            raise ValueError("dielectric constants must be positive")
        if self.electrostatics is Electrostatics.Q6_LRF and self.lrf_cutoff is None:
            raise ValueError("q6_lrf requires lrf_cutoff")


@dataclass(frozen=True, slots=True)
class EVBSystem:
    atoms: tuple[Atom, ...]
    lj_types: tuple[LJType, ...]
    bonds: tuple[Bond, ...] = ()
    angles: tuple[Angle, ...] = ()
    torsions: tuple[Torsion, ...] = ()
    impropers: tuple[Torsion, ...] = ()
    exclusions: tuple[frozenset[tuple[int, int]], ...] = ()
    pairs14: tuple[frozenset[tuple[int, int]], ...] = ()
    soft_pairs: frozenset[tuple[int, int]] = frozenset()
    couplings: tuple[Coupling, ...] = ()
    state_shifts: tuple[float, ...] = ()
    q_atoms: frozenset[int] = frozenset()
    nonbonded: NonbondedSettings = field(default_factory=NonbondedSettings)
    boundary: Boundary = Boundary.VACUUM
    box_vectors: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] | None = None
    mode: Mode = Mode.Q6_COMPAT
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.atoms:
            raise ValueError("an EVB system must contain atoms")
        states = len(self.atoms[0].charges)
        if states < 1:
            raise ValueError("an EVB system must contain at least one state")
        if tuple(atom.index for atom in self.atoms) != tuple(range(len(self.atoms))):
            raise ValueError("atom indices must be contiguous and zero based")
        if any(len(atom.charges) != states for atom in self.atoms):
            raise ValueError("all atoms must have the same state count")
        if not self.state_shifts:
            object.__setattr__(self, "state_shifts", (0.0,) * states)
        if len(self.state_shifts) != states:
            raise ValueError("state_shifts must have one entry per state")
        for collection in (self.bonds, self.angles, self.torsions, self.impropers):
            if any(len(term.parameters) != states for term in collection):
                raise ValueError("each bonded term needs one parameter per state")
        if not self.exclusions:
            object.__setattr__(self, "exclusions", tuple(frozenset() for _ in range(states)))
        if not self.pairs14:
            object.__setattr__(self, "pairs14", tuple(frozenset() for _ in range(states)))
        if len(self.exclusions) != states or len(self.pairs14) != states:
            raise ValueError("exclusions and pairs14 need one set per state")
        known_lj = {item.name for item in self.lj_types}
        missing = {name for atom in self.atoms for name in atom.lj_types} - known_lj
        if missing:
            raise ValueError(f"undefined LJ types: {sorted(missing)}")
        self._validate_boundary()
        self._validate_environment_invariance()
        self._validate_indices()

    @property
    def n_states(self) -> int:
        return len(self.state_shifts)

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    @property
    def masses(self) -> FloatArray:
        return np.asarray([atom.mass for atom in self.atoms], dtype=np.float64)

    def lj_type_map(self) -> dict[str, LJType]:
        return {item.name: item for item in self.lj_types}

    def _validate_boundary(self) -> None:
        if self.boundary is Boundary.PERIODIC:
            if self.box_vectors is None:
                raise ValueError("periodic systems require three box vectors")
            if self.nonbonded.cutoff is None:
                raise ValueError("periodic systems require a finite environment cutoff")
            box = np.asarray(self.box_vectors, dtype=np.float64)
            if box.shape != (3, 3) or not np.all(np.isfinite(box)):
                raise ValueError("box_vectors must be a finite 3 by 3 matrix")
            if np.linalg.det(box) <= 0:
                raise ValueError("box_vectors must define a right-handed box")
        elif self.box_vectors is not None:
            raise ValueError("box_vectors are only valid for periodic systems")

    def _validate_environment_invariance(self) -> None:
        environment = set(range(self.n_atoms)) - set(self.q_atoms)
        for atom in self.atoms:
            if atom.index in environment and (
                len(set(atom.charges)) != 1 or len(set(atom.lj_types)) != 1
            ):
                raise ValueError(
                    f"non-Q atom {atom.index} changes between states; include it in q_atoms"
                )
        if self.n_states < 2:
            return
        for pair_sets, label in ((self.exclusions, "exclusion"), (self.pairs14, "1-4")):
            baseline = {pair for pair in pair_sets[0] if set(pair) <= environment}
            for state, pairs in enumerate(pair_sets[1:], 1):
                current = {pair for pair in pairs if set(pair) <= environment}
                if current != baseline:
                    difference = next(iter(current ^ baseline))
                    raise ValueError(
                        f"environment pair {difference} changes {label} class in state "
                        f"{state}; include its atoms in q_atoms"
                    )

    def _validate_indices(self) -> None:
        n = self.n_atoms
        indices: Iterable[int] = (
            index
            for collection in (self.bonds, self.angles, self.torsions, self.impropers)
            for term in collection
            for index in term.atoms
        )
        all_indices = set(indices) | set(self.q_atoms)
        all_indices.update(index for pair in self.soft_pairs for index in pair)
        for pair_sets in (self.exclusions, self.pairs14):
            all_indices.update(index for pairs in pair_sets for pair in pairs for index in pair)
        if all_indices and (min(all_indices) < 0 or max(all_indices) >= n):
            raise ValueError("interaction contains an out-of-range atom index")
        for coupling in self.couplings:
            if coupling.states[1] >= self.n_states:
                raise ValueError("coupling references an out-of-range state")
            if coupling.atoms and max(coupling.atoms) >= n:
                raise ValueError("coupling references an out-of-range atom")


def canonical_pair(i: int, j: int) -> tuple[int, int]:
    if i == j:
        raise ValueError("self pairs are invalid")
    return (i, j) if i < j else (j, i)


def validate_positions(system: EVBSystem, positions: npt.ArrayLike) -> FloatArray:
    array = np.asarray(positions, dtype=np.float64)
    if array.shape != (system.n_atoms, 3):
        raise ValueError(f"positions must have shape ({system.n_atoms}, 3)")
    if not np.all(np.isfinite(array)):
        raise ValueError("positions must be finite")
    return array
