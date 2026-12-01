# evb-openmm

`evb-openmm` is a working repository for a faster empirical valence bond (EVB)
engine. OpenMM evaluates the forces, so the same run can use a CUDA, HIP, or
OpenCL GPU, or the CPU when no GPU is available.

Dynamics follow the Q6 mapping-window workflow. Each window is a fixed set of
λ weights on the diabatic surfaces. The EVB matrix is diagonalized afterward,
during analysis. The aim is to sample those windows faster than Q while
keeping the same surfaces, restraints, and long-range terms.

This is version 0.1.0. The command-line interface and the set of Q terms are
still changing. A short run is a diagnostic of the converted system. It is
not a production free energy, and a published Q free energy has not been
reproduced end to end.

## Installation

```bash
python -m pip install -e '.[test,openmm,analysis]'
pytest
```

OpenMM is optional at install time so the parsers and the NumPy reference
still run on a machine without it. Dynamics need the `openmm` extra.
`pytest` uses the checked-in four-atom example. Tests that read a personal
Q topology expect those files on the local disk; they are listed in
`.gitignore` and are not part of the repository.

## Prepare the system in Q

Q still prepares the system. This repository reads that output. It does not
build a topology, assign a force field, or pack a solvent sphere.

1. Run Q's topology preparation so the formatted topology contains
   coordinates, parameters, and charge groups. A droplet also needs the
   sphere record: exclusion radius, solvent radius, density, and the solute
   and solvent centres.
2. Write the FEP file: the number of states, the Q atoms, and the
   state-dependent charges and bonded terms.
3. Write the equilibration MD inputs, usually `dyn_*.inp`, when the mapping
   run should start from a relaxed structure. This code can propagate that
   chain. A Q restart (`.re`) is still accepted when equilibration was already
   run in Q. With neither, the topology coordinates are the start.
4. Write one MD input per window, named `fep_*.inp`. Each file needs λ, the
   temperature, the timestep, the cutoffs, and the topology and FEP names.
   Put `lrf on` in `[md]` to include the charge-group local reaction field.
   For a three-point water sphere, polarisation and the Born correction are
   on unless a `[solvent]` or `[water]` section sets `polarisation off`.

Sequence, distance, and angle restraints in those inputs are applied.
Sequence restraints can hold each atom, the geometric centre, or the mass
centre. A centre restraint uses the energy Q accumulates. Its force is the
gradient of that energy.

## Run a generic system

From the repository root, point the window runner at the Q files:

```bash
python experiments/run_evb_water_inputs.py \
  --inputs /path/to/windows \
  --equilibration /path/to/equilibration \
  --topology /path/to/full.top \
  --fep /path/to/system.fep \
  --output /path/to/run \
  --platform CUDA \
  --steps 1000 \
  --minimize-iterations 0 \
  --sample-interval 100
```

`--equilibration` is the directory of Q MD inputs that precede the windows.
The runner follows the restart names and keeps the chain that writes the
restart named by the mapping root. Side inputs that write a different final,
or a second copy of the same final, are skipped and listed in `report.json`.
The coordinates and shell corrections at the end of that chain are written to
`equilibrated.npz`. A later run can load that file with `--restart` instead
of repeating the equilibration. `--restart` also still accepts a Q `.re`
file. Pass `--restart` without `--equilibration` to start the mapping root
from coordinates that were already relaxed.

`--platform` accepts `CUDA`, `HIP`, `OpenCL`, or `CPU`. If the requested
platform is missing, the run uses CPU and records the fallback in
`report.json`.

`--steps` overrides the step count in the equilibration files and the window
files. The default is 50. `--file-steps` uses the count written in each
input, which is often 100000 for a window and much longer for equilibration.
`--minimize-iterations 0` starts from the restart or topology coordinates.
The default, 200, minimizes before the first stage. Pass the
paths explicitly. The script can also look beside the inputs, but a generic
system should not rely on that search.

The output directory receives `report.json` and `samples.npz`. `samples.npz`
holds the mapping windows only. Equilibration stages are summarized under
`equilibration` in the report. State energies are derivatives of the mapping
potential with respect to λ. The `not_applied` list in the report names every
requested Q term the run skipped. `starting_lrf_kcal_mol` and
`starting_polarisation_kcal_mol` are the long-range energies at the first
mapping window's starting geometry.

The free-energy step that Qfep would do is:

```bash
evb-openmm profile /path/to/run/samples.npz \
  --alpha -46.41 \
  --hij 96.84 \
  --bins 50 \
  --min-points 10 \
  --skip 0
```

`--alpha` with one number is the shift of state 2, and the other states stay
unshifted. `--hij` is a constant coupling. The profile orders windows by λ,
computes the same forward and reverse perturbation sum Qfep prints, and bins
the energy gap. `reaction_free_energy_kcal_mol` is the difference between the
highest-gap and lowest-gap occupied bins. `activation_free_energy_kcal_mol`
is the highest bin relative to the lowest-gap bin. A coupling that depends
on a distance is not applied here, because the samples do not store that
distance.

A four-atom vacuum system in `examples/two_state` checks the engine without a
Q topology:

```bash
evb-openmm validate examples/two_state --platform CPU
evb-openmm benchmark examples/two_state --steps 1000 --platform CPU
```

`validate` compares the NumPy mapping energy and forces with OpenMM.
`evb-openmm audit-q6 /path/to/q6-directory` checks a Q input directory for
missing or inconsistent files.

## What is present

- Conversion of a formatted Q topology and FEP file into one OpenMM system
  with fixed λ weights.
- State-dependent charges, bonds, angles, torsions, exclusions, 1–4
  interactions, and Q's exponential soft repulsion for pairs that are bonded
  in only some states.
- Geometric and arithmetic Lennard-Jones combination rules. For the
  arithmetic rule, the shared protein and solvent interactions use OpenMM's
  nonbonded kernel once, rather than once per state.
- Mapping dynamics in one OpenMM context on CUDA, HIP, OpenCL, or CPU.
- Equilibration from the Q MD inputs that a mapping root restarts from.
  The same restraints, SHAKE setting, temperature, and timestep are taken
  from each stage. The result is `equilibrated.npz`, which can replace a Q
  restart on a later run.
- Every restraint section Q reads from an MD input. Sequence restraints hold
  atoms to the topology coordinates, the geometric centre, or the mass centre.
  Distance restraints are flat-bottom, angle restraints are harmonic, and
  atom restraints are anisotropic. Wall restraints use Q's harmonic exterior
  and Morse interior about the solvent centre. The sphere surface restraint
  and the shell and excluded-atom restraints are applied as well. A
  `restraint` file named in `[files]` supplies the coordinates those sequence
  and shell restraints target.
- Velocities carried from one stage to the next. The first stage still draws
  new velocities at its temperature.
- Solvent SHAKE, using the topology bond lengths. Solute bonds stay
  harmonic.
- The charge-group local reaction field through second order, rebuilt on Q's
  `non_bond` interval when the window says `lrf on`.
- Three-point water polarisation with the Born correction. Shell angle
  corrections are read from the restart and updated on Q's polarisation
  interval.
- A NumPy reference for the mapping energy, and analysis helpers for the EVB
  eigenvalues, window overlap, and MBAR. `evb-openmm profile` turns
  `samples.npz` into the Qfep perturbation summary and the binned gap profile.
- A separate four-state phosphoryl-transfer protocol under
  [`ptp1b_multistate`](ptp1b_multistate/README.md). Those scripts build their
  own states and do not yet call the sphere, reaction-field, or polarisation
  terms that the window runner applies.

## What is deliberately different

These are choices for a GPU sampling engine, not missing pieces of the
Hamiltonian.

- The thermostat is OpenMM's Langevin middle integrator with a friction of
  1/ps. Q can run Langevin as well. Q's Berendsen thermostat, and its separate
  solute and solvent velocity scaling, do not sample a canonical ensemble, so
  they are not copied.
- The first stage draws velocities at its temperature. Later stages continue
  the velocities from the stage before. A Q `.re` file's velocity record is
  not read.
- Output is `samples.npz`, `equilibrated.npz`, and `report.json`. Q's binary
  energy and restart records, and Q's random stream, are not reproduced.
  Trajectories are not bit-for-bit with Q.
- The reaction-field force is the derivative of the quadratic energy Q
  accumulates. Q also adds a third-order term to the force and leaves it out
  of that energy. The force here stays consistent with the energy.
- Q still prepares the topology, the force field, and the solvent sphere.
  This repository reads that output.

## What is still approximate

- The direct Coulomb cutoff is atom by atom. Q keeps every atom pair between
  two charge groups once the groups' switch atoms lie inside the cutoff.
- The reaction-field coefficients and the polarisation targets are rebuilt in
  Python, on Q's intervals, and sent back to the device. OpenMM evaluates the
  forces on the GPU. That host update is still on the clock during a long run.
- `evb-openmm profile` has not been shown to reproduce a published Qfep
  number on a production trajectory. The formula is Qfep's. The sampled
  ensemble still differs where the cutoff and the thermostat differ.
- The four-state protocol under `ptp1b_multistate` does not yet use the
  sphere, reaction field, or polarisation terms the window runner applies.

Scientific limits of the EVB model itself are in
[docs/methodology.md](docs/methodology.md).
