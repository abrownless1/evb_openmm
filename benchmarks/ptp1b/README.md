# Solvated PTP1B performance benchmark

This benchmark uses the protein chain from the PTP1B phosphopeptide complex
[1PTU](https://www.rcsb.org/structure/1PTU). It measures whether state count
multiplies the cost of the full solvent/protein environment.

It is **not** a PTP1B reaction model. The crystallographic C215S mutation is
retained, the peptide and crystallographic heterogens are removed, and the two
benchmark EVB states have identical parameters. Residues 181, 215, and 221 are
marked as the Q region solely to exercise localized Q-environment kernels.

Run:

```bash
python benchmarks/ptp1b/benchmark.py --platform CPU --steps 1000
```

The script downloads 1PTU when necessary, repairs missing protein atoms,
solvates it, and compares:

1. ordinary OpenMM;
2. one-state `evb-openmm`;
3. two-state `evb-openmm`.

Use CUDA, HIP, or OpenCL on a machine with a compatible GPU. Results generated
on the Reference platform are correctness checks, not performance results.

## Recorded CPU result

`results.json` records a 200-step run for a 40,152-atom periodic system with a
47-atom Q region:

- ordinary OpenMM: 12.10 steps/s;
- one-state mapping: 10.19 steps/s;
- two-state mapping: 10.12 steps/s.

On this host, the second state added about 0.6% over the one-state mapping
engine, while two-state EVB cost about 1.20 times ordinary OpenMM. The run used
the OpenMM CPU platform and is too short for production throughput claims, but
it demonstrates that the full protein/solvent cost is no longer multiplied by
the number of states. A longer CUDA/HIP benchmark remains necessary.
