"""Q6 charge-group LRF and water-polarisation terms.

The local reaction field is the Taylor expansion in ``lrf_update`` and
``lrf_taylor``. Polarisation is the shell restraint in ``watpol``, including
the Born correction to the target angle. Both are absent from a plain cutoff
electrostatics calculation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .model import EVBSystem
from .openmm_engine import ANGSTROM_TO_NM, KCAL_TO_KJ
from .q6io import read_q_topology_numeric

LRF_CUTOFF_DEFAULT = 99.0
POLARISATION_FORCE = 20.0
SHELL_WIDTH = 0.5
POLARISATION_LAYER = 3.0001


@dataclass(frozen=True, slots=True)
class Q6ChargeGroups:
    atoms: tuple[np.ndarray, ...]
    switch: np.ndarray
    solute_groups: int

    @property
    def group_of_atom(self) -> np.ndarray:
        count = int(max(int(item.max()) for item in self.atoms if item.size)) + 1
        groups = np.full(count, -1, dtype=np.int64)
        for index, atoms in enumerate(self.atoms):
            groups[atoms] = index
        return groups


def read_q6_charge_groups(path: str | Path) -> Q6ChargeGroups:
    """Read the charge-group block from a formatted Q topology."""

    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    header = next(index for index, line in enumerate(lines) if "No. of charge groups" in line)
    counts = [
        int(float(value))
        for value in re.findall(r"[+-]?\d+(?:\.\d+)?", lines[header].split("=")[0])
    ]
    n_groups, solute_groups, _switch_flag = counts[0], counts[1], counts[2]
    numbers: list[int] = []
    for line in lines[header + 1 :]:
        if "=" in line:
            break
        numbers.extend(int(value) for value in line.split())
    atoms: list[np.ndarray] = []
    switch = np.empty(n_groups, dtype=np.int64)
    cursor = 0
    for group in range(n_groups):
        count = numbers[cursor]
        switch[group] = numbers[cursor + 1] - 1
        cursor += 2
        atoms.append(np.asarray(numbers[cursor : cursor + count], dtype=np.int64) - 1)
        cursor += count
    return Q6ChargeGroups(tuple(atoms), switch, solute_groups)


def polarisation_shells(solvent_radius: float) -> list[tuple[float, float]]:
    """Outer and inner radius of each polarisation shell, in angstroms."""

    shell_count = int(-0.5 + math.sqrt(2.0 * POLARISATION_LAYER / SHELL_WIDTH + 0.25))
    shells: list[tuple[float, float]] = []
    outer = solvent_radius
    for index in range(1, shell_count + 1):
        width = SHELL_WIDTH * index
        shells.append((outer, outer - width))
        outer -= width
    return shells


def lrf_energy(
    positions: np.ndarray,
    charges: np.ndarray,
    groups: Q6ChargeGroups,
    *,
    cutoff: float,
    lrf_cutoff: float = LRF_CUTOFF_DEFAULT,
    coulomb: float = 332.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the LRF energy and the per-group Taylor coefficients.

    ``charges`` are the physical charges. Q atoms must already be zero because
    Q excludes them from both the expansion and the energy. The coefficients
    use angstroms. The energy is in kcal/mol.
    """

    xyz = np.asarray(positions, dtype=np.float64)
    charge = np.asarray(charges, dtype=np.float64)
    centers = np.vstack([xyz[item].mean(axis=0) if item.size else np.zeros(3) for item in groups.atoms])
    switches = xyz[groups.switch]
    offset = switches[:, None, :] - switches[None, :, :]
    switch_distance = np.einsum("ijk,ijk->ij", offset, offset)
    outside = (switch_distance > cutoff * cutoff) & (switch_distance <= lrf_cutoff * lrf_cutoff)
    np.fill_diagonal(outside, False)
    group_of_atom = groups.group_of_atom
    if group_of_atom.shape[0] < xyz.shape[0]:
        padded = np.full(xyz.shape[0], -1, dtype=np.int64)
        padded[: group_of_atom.shape[0]] = group_of_atom
        group_of_atom = padded
    phi0 = np.zeros(len(groups.atoms))
    phi1 = np.zeros((len(groups.atoms), 3))
    phi2 = np.zeros((len(groups.atoms), 3, 3))
    eye = np.eye(3)
    active = np.flatnonzero(charge != 0.0)
    for start in range(0, active.size, 128):
        chosen = active[start : start + 128]
        source = xyz[chosen]
        source_charge = charge[chosen]
        source_group = group_of_atom[chosen]
        mask = outside[source_group]
        displacement = source[:, None, :] - centers[None, :, :]
        distance2 = np.einsum("bgc,bgc->bg", displacement, displacement)
        distance2 = np.maximum(distance2, 1e-12)
        inverse_distance = 1.0 / np.sqrt(distance2)
        inverse_cube = inverse_distance / distance2
        inverse_fifth = inverse_cube / distance2
        weight = source_charge[:, None] * mask
        phi0 += np.sum(weight * inverse_distance, axis=0)
        phi1 -= np.sum(weight[:, :, None] * inverse_cube[:, :, None] * displacement, axis=0)
        outer = displacement[:, :, :, None] * displacement[:, :, None, :]
        phi2 += np.sum(
            (3.0 * weight * inverse_fifth)[:, :, None, None] * outer,
            axis=0,
        )
        phi2 -= np.sum((weight * inverse_cube)[:, :, None, None] * eye, axis=0)
    receivers = group_of_atom >= 0
    relative = centers[group_of_atom[receivers]] - xyz[receivers]
    group = group_of_atom[receivers]
    quadratic = np.einsum("ia,iab,ib->i", relative, phi2[group], relative)
    potential = (
        phi0[group]
        + np.einsum("ia,ia->i", phi1[group], relative)
        + 0.5 * quadratic
    )
    energy = 0.5 * coulomb * float(np.sum(charge[receivers] * potential))
    return energy, centers, phi0, phi1, phi2


def water_library_geometry(path: str | Path) -> tuple[float, float]:
    """Return the bond length and angle Q uses for the water dipole.

    ``wat_shells`` takes ``bnd(nbonds)`` and ``ang(nangles)``, the last bond
    and the last angle in the topology. Solvent is written last, so that bond
    is the water H–H constraint rather than an O–H bond. The angle in the file
    is degrees; the returned angle is radians, which is what Q's cosine sees
    after ``topology`` converts the library.
    """

    topology = read_q_topology_numeric(path)
    if topology.bonds.size == 0 or topology.angles.size == 0:
        raise ValueError(f"{path} has no bond or angle for the water dipole")
    bond_code = int(topology.bonds[-1, 2])
    angle_code = int(topology.angles[-1, 3])
    bond_length = float(topology.bond_parameters[bond_code - 1, 2])
    angle_degrees = float(topology.angle_parameters[angle_code - 1, 2])
    return bond_length, math.radians(angle_degrees)


def polarisation_energy(
    positions: np.ndarray,
    *,
    center: np.ndarray,
    solvent_radius: float,
    solute_atoms: int,
    atoms_per_solvent: int,
    oxygen_charge: float,
    bond_length: float,
    bond_angle: float,
    q_charge: float,
    density: float,
    dielectric: float,
    corrections: np.ndarray,
    force_constant: float = POLARISATION_FORCE,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the polarisation energy, targets, constants, and per-shell averages.

    The target is zero for a water outside every shell. Corrections are the
    restart values in radians, one per shell. The shell averages are the mean
    angle and the Born constant Q stores for the slow correction update.
    """

    xyz = np.asarray(positions, dtype=np.float64)
    shells = polarisation_shells(solvent_radius)
    molecule = (xyz.shape[0] - solute_atoms) // atoms_per_solvent
    oxygen = solute_atoms + np.arange(molecule) * atoms_per_solvent
    radial = xyz[oxygen] - np.asarray(center, dtype=np.float64)
    radius = np.linalg.norm(radial, axis=1)
    dipole = xyz[oxygen + 1] + xyz[oxygen + 2] - 2.0 * xyz[oxygen]
    cosine = np.sum(dipole * radial, axis=1) / (
        np.linalg.norm(dipole, axis=1) * np.maximum(radius, 1e-12)
    )
    theta = np.arccos(np.clip(cosine, -1.0, 1.0))
    assigned = np.full(molecule, -1, dtype=np.int64)
    inner_edge = shells[-1][1]
    for index, distance in enumerate(radius):
        if distance <= inner_edge:
            continue
        shell = 0
        for candidate in range(len(shells) - 1, 0, -1):
            if distance <= shells[candidate][0]:
                shell = candidate
                break
        assigned[index] = shell
    epsilon = 1.0 - 1.0 / dielectric
    dipole_moment = -oxygen_charge * bond_length * math.cos(0.5 * bond_angle)
    targets = np.zeros(molecule)
    constants = np.zeros(molecule)
    shell_mean = np.zeros(len(shells))
    shell_born = np.zeros(len(shells))
    for shell, (outer, inner) in enumerate(shells):
        shell_radius = (0.5 * (outer**3 + inner**3)) ** (1.0 / 3.0)
        born = q_charge * epsilon / (density * dipole_moment * 4.0 * math.pi * shell_radius**2)
        shell_born[shell] = born
        members = np.flatnonzero(assigned == shell)
        if members.size == 0:
            continue
        shell_mean[shell] = float(np.mean(theta[members]))
        order = members[np.argsort(theta[members])]
        correction = float(corrections[shell]) if shell < len(corrections) else 0.0
        for rank, water in enumerate(order, start=1):
            argument = 1.0 + (1.0 - 2.0 * rank) / members.size
            target = math.acos(float(np.clip(argument, -1.0, 1.0)))
            target -= 1.5 * math.sin(target) * born
            target = min(math.pi, max(0.0, target))
            targets[water] = target - correction
            constants[water] = force_constant
    difference = theta - targets
    energy = 0.5 * float(np.sum(constants * difference * difference))
    return energy, targets, constants, shell_mean, shell_born


class Q6LongRange:
    """OpenMM forces for the LRF expansion and the polarisation restraint."""

    def __init__(
        self,
        system: EVBSystem,
        groups: Q6ChargeGroups,
        *,
        cutoff: float,
        lrf_cutoff: float,
        solute_atoms: int,
        atoms_per_solvent: int,
        solvent_center: np.ndarray,
        solvent_radius: float,
        solvent_density: float,
        corrections: np.ndarray,
        apply_lrf: bool,
        apply_polarisation: bool,
        bond_length: float = 0.0,
        bond_angle: float = 0.0,
        lrf_interval: int = 10,
        correction_interval: int = 100,
        apply_born: bool = True,
    ) -> None:
        self.model = system
        self.groups = groups
        self.cutoff = cutoff
        self.lrf_cutoff = lrf_cutoff
        self.solute_atoms = solute_atoms
        self.atoms_per_solvent = atoms_per_solvent
        self.solvent_center = np.asarray(solvent_center, dtype=np.float64)
        self.solvent_radius = solvent_radius
        self.solvent_density = solvent_density
        self.bond_length = bond_length
        self.bond_angle = bond_angle
        self.lrf_interval = max(1, int(lrf_interval))
        self.correction_interval = max(1, int(correction_interval))
        self.apply_lrf = apply_lrf
        self.apply_polarisation = apply_polarisation
        self.apply_born = apply_born
        shell_count = len(polarisation_shells(solvent_radius)) if apply_polarisation else 0
        stored = np.asarray(corrections, dtype=np.float64).reshape(-1)
        self.corrections = np.zeros(shell_count)
        self.corrections[: min(shell_count, stored.size)] = stored[:shell_count]
        self._shell_theta_sum = np.zeros(shell_count)
        self._shell_born = np.zeros(shell_count)
        self._lrf_force = None
        self._polarisation_force = None
        self.lrf_kcal_mol = 0.0
        self.polarisation_kcal_mol = 0.0

    def install(self, openmm_system) -> None:
        import openmm

        if self.apply_lrf:
            force = openmm.CustomExternalForce(
                "scale*(phi0+phi1x*(cx-x)+phi1y*(cy-y)+phi1z*(cz-z)"
                "+0.5*(pxx*(cx-x)^2+pyy*(cy-y)^2+pzz*(cz-z)^2"
                "+2*pxy*(cx-x)*(cy-y)+2*pxz*(cx-x)*(cz-z)+2*pyz*(cy-y)*(cz-z)))"
            )
            for name in (
                "scale",
                "cx",
                "cy",
                "cz",
                "phi0",
                "phi1x",
                "phi1y",
                "phi1z",
                "pxx",
                "pyy",
                "pzz",
                "pxy",
                "pxz",
                "pyz",
            ):
                force.addPerParticleParameter(name)
            for atom in self.model.atoms:
                force.addParticle(atom.index, [0.0] * 14)
            openmm_system.addForce(force)
            self._lrf_force = force
        if self.apply_polarisation and self.atoms_per_solvent == 3:
            dipole = "(x2+x3-2*x1)*(x1-cx)+(y2+y3-2*y1)*(y1-cy)+(z2+z3-2*z1)*(z1-cz)"
            magnitude = (
                "((x2+x3-2*x1)^2+(y2+y3-2*y1)^2+(z2+z3-2*z1)^2)"
                "*((x1-cx)^2+(y1-cy)^2+(z1-cz)^2)+1e-12"
            )
            theta = f"acos(max(-0.999999,min(0.999999,({dipole})/sqrt({magnitude}))))"
            force = openmm.CustomCompoundBondForce(3, f"0.5*k*({theta}-target)^2")
            force.addGlobalParameter("cx", self.solvent_center[0] * ANGSTROM_TO_NM)
            force.addGlobalParameter("cy", self.solvent_center[1] * ANGSTROM_TO_NM)
            force.addGlobalParameter("cz", self.solvent_center[2] * ANGSTROM_TO_NM)
            force.addPerBondParameter("k")
            force.addPerBondParameter("target")
            molecules = (self.model.n_atoms - self.solute_atoms) // self.atoms_per_solvent
            for index in range(molecules):
                oxygen = self.solute_atoms + index * self.atoms_per_solvent
                force.addBond([oxygen, oxygen + 1, oxygen + 2], [0.0, 0.0])
            openmm_system.addForce(force)
            self._polarisation_force = force

    def update(
        self,
        context,
        positions: np.ndarray,
        lambdas: np.ndarray,
        *,
        step_index: int = 0,
        refresh_lrf: bool = True,
    ) -> None:
        charges = _mapped_charges(self.model, lambdas)
        if self._lrf_force is not None and refresh_lrf:
            q_atoms = np.zeros(self.model.n_atoms, dtype=bool)
            q_atoms[list(self.model.q_atoms)] = True
            lrf_charges = charges.copy()
            lrf_charges[q_atoms] = 0.0
            energy, centers, phi0, phi1, phi2 = lrf_energy(
                positions,
                lrf_charges,
                self.groups,
                cutoff=self.cutoff,
                lrf_cutoff=self.lrf_cutoff,
                coulomb=self.model.nonbonded.coulomb_constant,
            )
            self.lrf_kcal_mol = energy
            group_of_atom = self.groups.group_of_atom
            scale = 0.5 * self.model.nonbonded.coulomb_constant * KCAL_TO_KJ
            for atom in range(self.model.n_atoms):
                group = int(group_of_atom[atom]) if atom < group_of_atom.shape[0] else -1
                if group < 0:
                    self._lrf_force.setParticleParameters(atom, atom, [0.0] * 14)
                    continue
                center = centers[group] * ANGSTROM_TO_NM
                tensor = phi2[group] * 100.0
                linear = phi1[group] * 10.0
                self._lrf_force.setParticleParameters(
                    atom,
                    atom,
                    [
                        scale * charges[atom] * (0.0 if q_atoms[atom] else 1.0),
                        float(center[0]),
                        float(center[1]),
                        float(center[2]),
                        float(phi0[group]),
                        float(linear[0]),
                        float(linear[1]),
                        float(linear[2]),
                        float(tensor[0, 0]),
                        float(tensor[1, 1]),
                        float(tensor[2, 2]),
                        float(tensor[0, 1]),
                        float(tensor[0, 2]),
                        float(tensor[1, 2]),
                    ],
                )
            self._lrf_force.updateParametersInContext(context)
        if self._polarisation_force is not None:
            oxygen = self.solute_atoms
            # Q's Born charge is the lambda-weighted Q-atom charge. Turning the
            # charge correction off zeros it, which is Q's wpol_born = .false.
            q_charge = (
                float(sum(charges[atom] for atom in self.model.q_atoms))
                if self.apply_born
                else 0.0
            )
            if (
                step_index > 0
                and step_index % self.correction_interval == 0
            ):
                mean = self._shell_theta_sum / self.correction_interval
                self.corrections += mean - np.arccos(np.clip(self._shell_born, -1.0, 1.0))
                self._shell_theta_sum[:] = 0.0
            energy, targets, constants, shell_mean, shell_born = polarisation_energy(
                positions,
                center=self.solvent_center,
                solvent_radius=self.solvent_radius,
                solute_atoms=self.solute_atoms,
                atoms_per_solvent=self.atoms_per_solvent,
                oxygen_charge=float(self.model.atoms[oxygen].charges[0]),
                bond_length=self.bond_length,
                bond_angle=self.bond_angle,
                q_charge=q_charge,
                density=self.solvent_density,
                dielectric=self.model.nonbonded.reaction_field_dielectric,
                corrections=self.corrections,
            )
            self._shell_theta_sum += shell_mean
            self._shell_born = shell_born
            self.polarisation_kcal_mol = energy
            for index, (target, constant) in enumerate(zip(targets, constants, strict=True)):
                oxygen_index = self.solute_atoms + index * self.atoms_per_solvent
                self._polarisation_force.setBondParameters(
                    index,
                    [oxygen_index, oxygen_index + 1, oxygen_index + 2],
                    [constant * KCAL_TO_KJ, float(target)],
                )
            self._polarisation_force.updateParametersInContext(context)


def _mapped_charges(system: EVBSystem, lambdas: np.ndarray) -> np.ndarray:
    weights = np.asarray(lambdas, dtype=np.float64)
    return np.asarray(
        [float(np.dot(atom.charges, weights)) for atom in system.atoms],
        dtype=np.float64,
    )
