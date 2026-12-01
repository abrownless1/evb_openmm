# Q6 compatibility contract

Compatibility is defined by observables, not by reproducing a trajectory
bit-for-bit. Q6 uses compiler-dependent Fortran records, thermostat random
streams, and restart state that is not fully serialized.

## Implemented

- Section-oriented Q6 FEP and MD parsing, including preservation of unknown
  sections for audit.
- Explicit normalization from Q's one-based Q-atom/topology-atom conventions
  to zero-based internal indices.
- Numeric extraction of coordinates, atom codes, charges, bonds, bond
  parameters, combination rule, 1-4 electrostatic scaling, and Coulomb
  constant from formatted Q topology files.
- Linear lambda-weighted diabatic mapping potentials.
- State-dependent charge, Q-style Lennard-Jones, harmonic/Morse bond, angle,
  torsion, exclusion, 1-4, and Q exponential soft-pair terms.
- Constant, exponential, and Gaussian distance-dependent off-diagonal
  couplings.
- Qfep-style Hamiltonian construction and stable symmetric diagonalization.
- Periodic triclinic boxes and minimum-image custom bonded/Q-pair terms.
- State-invariant protein and solvent interactions evaluated once rather than
  once per diabatic state.

## Deliberate differences

- Portable JSON, NPZ, and HDF5 replace compiler-specific Fortran records.
- OpenMM Langevin dynamics is not Q6's exact thermostat or random stream.
- Multistate diagonalization uses LAPACK through NumPy rather than Qfep's
  embedded tridiagonal/QL implementation.
- Atom masses are explicit and validated rather than implicitly inherited from
  multiple possible input locations.
- For arithmetic/Lorentz–Berthelot environments, normalized mapping windows
  use OpenMM's optimized `NonbondedForce`. Lambda values must sum to one in
  this path. Geometric Q-style environments retain the custom kernel and
  support non-normalized lambda combinations.

## Important limitation: Local Reaction Field

The current `q6_lrf` expression implements the pairwise shifted
reaction-field polynomial with Q6's configured dielectric and cutoff. Full Q6
LRF also constructs charge-group environment Taylor terms and omits Q atoms
from that expansion. Exact reproduction requires charge-group and switching
atom data from the complete Q topology conversion. Until those terms are
implemented and validated, `q6_lrf` must be considered a compatibility
approximation. Vacuum and explicit cutoff fixtures are the current strict
parity surface.

This restriction is intentional. Calling OpenMM PME instead would not fix the
parity gap; PME defines a different Hamiltonian and belongs to experimental
mode.

## Validation gates

For deterministic microcases in double precision:

- relative energy error: at most `1e-5`;
- relative force error: at most `1e-4`;
- eigenvalue error: at most `1e-8 kcal/mol`.

For sampled free-energy profiles, compare independent replicas and require the
profile difference to be below `0.2 kcal/mol` only when the combined sampling
uncertainty is smaller than that threshold. A small profile difference from
two under-sampled runs is not evidence of compatibility.

## Unsupported Q6 features

The window runner's current list is in the repository README. Relative to a
Qdyn plus Qfep EVB run, these remain:

- Q's charge-group neighbor list. Direct electrostatics are cut atom by atom.
- The third-order local-reaction-field force. The energy and the force use
  the quadratic expansion Q accumulates in the energy.
- Distance restraints written as `residue:atom`. The sections Q reads are
  applied when atoms are numbered in the topology.
- A geometry-dependent H₁₂ inside `evb-openmm profile`. The profile uses a
  constant coupling.
- Berendsen temperature scaling, Q restart velocities, and Q's binary energy
  and restart records.
- Morse progress coupling into angle, torsion, and improper terms.
- General Q6 softcore transformations beyond `[soft_pairs]` exponential repulsion.
- Historical topology variants and force-field-specific improper conventions.
- A device-side rebuild of the reaction-field and polarisation coefficients.
  OpenMM evaluates the forces. The coefficients are still updated from Python.

Unsupported input must be rejected or reported; it must never be silently
approximated in `q6_compat`.
