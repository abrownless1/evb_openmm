# Four-state PTP1B phosphoryl transfer

This directory samples a different model from `PTP1B_st2.fep`. The two endpoint states remain the reactant and the product. Two more diabats carry the missing chemical steps:

| State | P–S | nucleophilic P–O | proton |
| --- | --- | --- | --- |
| reactant | bonded | absent | on water |
| associative | bonded | bonded | on water |
| dissociative | broken | absent | on water |
| product | broken | bonded | on Asp |

Water is the calibration system. The enzyme is the prediction. Couplings are Gaussian functions of the O–P distance, the P–S distance, and

```text
x_proton = r(H–OD1) − r(H–OW)
```

with distances in angstroms. A negative `x_proton` means the proton is still on the nucleophilic water. Amplitudes and the three state shifts are fit to a water QM/MM surface. They are then transferred to the enzyme. A fit to two free-energy targets is refused, including the archived enzyme values α = −46.41 kcal/mol and H₁₂ = 96.84 kcal/mol.

The mapping dynamics run in one OpenMM context through `evb_openmm`. Ask for `--platform auto` on a machine with CUDA, HIP, or OpenCL. The host used for development falls back to CPU when OpenCL has no device.

## What is still provisional

`charges_provisional.json` holds a charge-conserving hypothesis for the phosphorane and the metaphosphate. Endpoint charges still come from the FEP files. Until `charges_qmmm.json` replaces that hypothesis, every report is a sampling diagnostic. Spherical boundary restraints and the full Q6 local-reaction-field expansion are still absent, in water and in the enzyme.

The enzyme input is the archived 7,166-atom topology. Product terms that put the transferred proton on the spectator water hydrogen are rewritten onto the transferred hydrogen. Phosphate terms that keep the other hydrogen are left as written.

Heavy atoms are held by a flat-bottom restraint to the prepared coordinates: no force within 0.5 Å, then 50 kcal/mol/Å². The reactant Coulomb force on the nucleophilic oxygen is about 120 kcal/mol/Å, so a 1 kcal/mol/Å² restraint cannot keep it in the reactive cluster, and 100 kcal/mol/Å² made the 1 fs integrator unstable. Hydrogens, including the transferred proton, are unrestrained. The archived enzyme coordinates contain steric clashes of several thousand kcal/mol/Å, so that run is energy-minimized before dynamics. A pair that is a bonded exclusion in only some states uses Q's exponential soft repulsion in the states where it is not excluded.

## Run

From the repository root:

```bash
python ptp1b_multistate/run_water.py --check --platform auto
python ptp1b_multistate/run_enzyme.py --check --platform auto
```

`--check` builds the four-state system and evaluates the reactant window. A short dynamics smoke test is:

```bash
python ptp1b_multistate/run_water.py --smoke --platform auto
python ptp1b_multistate/qmmm_select.py
```

Fill the requested `adiabatic_kcal_mol` values from a water QM/MM calculation, save the file as `ptp1b_multistate/water_reference.json`, and fit:

```bash
python ptp1b_multistate/calibrate_water.py
python ptp1b_multistate/run_enzyme.py --platform auto
python ptp1b_multistate/predict_enzyme.py
```

The enzyme script does not refit α or the couplings. `prediction_allowed` stays false while the charges are still the provisional hypothesis, or while the water fit has an RMSE above 5 kcal/mol.
