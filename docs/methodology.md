# EVB methodology: scope, failure modes, and improvement program

## What this implementation means by EVB

An empirical valence bond model selects a small set of classical diabatic
states and constructs a real symmetric Hamiltonian

\[
H_{ii}(R)=V_i(R)+\alpha_i,\qquad H_{ij}(R)=h_{ij}(R).
\]

The lowest eigenvalue is interpreted as a ground-state reactive potential.
Q6 normally samples lambda-weighted mapping potentials and performs this
diagonalization during analysis. It does not normally propagate dynamics on
the lowest eigenvalue itself.

This is a calibrated reactive force field, not a first-principles electronic
structure calculation. Its main strength is affordable condensed-phase
sampling. Its accuracy is conditional on the state set, force field,
couplings, calibration data, boundary treatment, and sampled ensemble.

## Inherent limitations

### Selected states and mechanism

A smooth two-state profile does not prove that two states are sufficient.
Omitted ionic, radical, tautomeric, protonation, water-relay, metal
coordination, or intermediate states can change the mechanism. A mutation or
new solvent can move the system outside the selected-state subspace.

Competing mechanisms and state sets should therefore be explicit model
alternatives. Mechanism uncertainty cannot be represented by a narrow error
bar from one Hamiltonian.

### Calibration and non-identifiability

Fitting an energy shift to a reaction free energy and a coupling to one
barrier gives roughly two scalar constraints. Charges, bonded terms, coupling
shape, and solvent response can compensate one another. Multiple parameter
sets can fit the same two observables but disagree elsewhere.

Parameters should be fit to multiple energies, forces, geometries, and
environments with priors or regularization. Report posterior or ensemble
predictive uncertainty, not only the optimizer's local covariance.

### Transferability

Transferring parameters from a matched solution reaction to an enzyme is a
useful controlled approximation. It is least reliable when protonation,
coordination, mechanism, charge transfer, or polarization differs between the
reference and target. Held-out substrates, mutants, solvents, and enzyme
scaffolds are required tests of transferability.

### Coupling dimensionality

A constant or single-distance coupling can fit a barrier while giving the
wrong transition-state curvature, location, or response to orthogonal
coordinates. Diabatic representations are not unique, so a fitted coupling is
not directly an observable.

Geometry-dependent couplings should be trained and tested against solvated
QM/MM energies and forces. Increased flexibility must be controlled by
regularization and held-out validation.

### Force-field, polarization, and charge transfer

Every diagonal state inherits fixed-charge force-field errors in conformer
balance, water and ion response, metal coordination, dispersion, and bonded
parameters. State mixing describes discrete charge redistribution but does
not supply continuous intrastate induction or arbitrary environment-to-solute
charge transfer.

Adding polarization without refitting can double-count effects already
absorbed into charges and couplings. A practical alternative is sparse QM/MM
delta correction on configurations selected from broad EVB sampling.

### Sampling and reaction coordinates

The diabatic energy gap is often better than a bond distance because it
contains environmental reorganization, but it is sufficient only if slow
orthogonal coordinates equilibrate conditionally. Water networks, loops,
ions, side chains, protonation states, and alternate conformers may remain
hidden.

Required diagnostics include independent starts, forward/reverse mappings,
first-half/second-half stability, an unbroken overlap matrix, and sensitivity
to restraints. More windows do not repair a missing slow coordinate.

### Electrostatics and boundaries

Sphere radius, frozen atoms, boundary restraints, cutoffs, ionic strength, and
long-range electrostatics can shift a barrier. Periodic PME is not
automatically superior for charge-changing transformations: finite-size and
net-charge artifacts require convergence studies or analytical corrections.

Q6 LRF and PME results are different models and must be labeled separately.

### Nuclear quantum effects

Classical nuclei omit zero-point energy, tunneling, and isotope-dependent
delocalization. Proton and hydride transfer, and especially kinetic isotope
effects, require a validated quantum correction or path-integral treatment.
Nuclear quantum corrections cannot repair an incorrect electronic state
model.

### Excited states

Upper eigenvalues from a ground-state EVB Hamiltonian are not validated
electronic excited states. Photochemistry, spin changes, conical
intersections, and nonadiabatic transfer need purpose-built states, reference
data, and dynamics.

## Improvement ladder

Engineering improvements should be evaluated separately from model
improvements.

1. **GPU mapping engine:** preserve the Hamiltonian and improve ns/day.
2. **Sampling efficiency:** independent replicas, adaptive windows,
   Hamiltonian replica exchange, and MBAR/BAR.
3. **Electrostatic convergence:** compare Q6 LRF with box-size-converged PME
   and charge corrections.
4. **State-set expansion:** add plausible protonation, intermediate, and
   mechanism alternatives.
5. **Coupling calibration:** fit multidimensional couplings to solvated QM/MM
   energies and forces.
6. **QM/MM delta correction:** learn a regularized correction with
   uncertainty-aware active selection.
7. **Polarization and NQE:** add only with refitting and targeted observables
   such as electric fields and isotope effects.

Direct lowest-eigenvalue dynamics is useful for dynamical studies but is not
intrinsically more accurate than Q6 mapping. It also samples a different
ensemble and must be validated as a separate method.

## Validation design

Split data by chemistry family and enzyme scaffold, not random configurations.
Keep test barriers, mutants, substrates, and temperatures out of calibration.
Use at least five independent starts for biomolecular claims and increase that
count until uncertainty stabilizes.

Report:

- absolute and relative activation free energies;
- reaction free energies;
- mutation and substrate effects;
- isotope effects and temperature trends where available;
- mechanism ranking and intermediate stability;
- reactive geometry, water occupancy, and conformer populations;
- sampling, parameter, force-field, electrostatics, state-set, and
  experimental uncertainty separately.

Initial held-out targets are an absolute-barrier RMSE no worse than
`2 kcal/mol`, a relative-barrier RMSE no worse than `1 kcal/mol`, and a
between-replica 95% confidence half-width no larger than `0.5 kcal/mol`.
Predictive intervals must be calibrated; a 90% interval should cover roughly
85–95% of held-out observations.

A proposed improvement should beat the preregistered baseline with at least
95% paired-bootstrap or hierarchical posterior probability, without
increasing catastrophic errors or failing mechanism checks.

## Core references

- Warshel and Weiss, *JACS* (1980), DOI
  [10.1021/ja00540a008](https://doi.org/10.1021/ja00540a008).
- Åqvist and Warshel, *Chemical Reviews* (1993), DOI
  [10.1021/cr00023a010](https://doi.org/10.1021/cr00023a010).
- Bauer et al., Q6, *SoftwareX* (2018), DOI
  [10.1016/j.softx.2017.12.001](https://doi.org/10.1016/j.softx.2017.12.001).
- The [Q6 source and manual](https://github.com/qusers/Q6/tree/master).
