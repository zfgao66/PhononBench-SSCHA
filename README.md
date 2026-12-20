# PhononBench-SSCHA

Paired harmonic and quantum-anharmonic phonons for high-pressure hydrides. The benchmark tests how well a symmetry-constrained correction to a dynamical matrix reproduces the static SSCHA free-energy Hessian on the same potential.

Data and analysis code for *Recovering Hydride Superconductor Candidates Missed by Harmonic Screening* by Ze-Feng Gao, Lei Wang and Zhong-Yi Lu.

**[Release v1.0.0](https://github.com/zfgao66/PhononBench-SSCHA/releases/tag/v1.0.0)** · [Data dictionary](docs/data-dictionary.md) · [Reproduction guide](docs/reproduce.md) · [中文说明](docs/guide-zh.md)

## Start with the data

- [Benchmark index](benchmark/index.csv) lists 549 calculations for 326 structure identifiers. 394 tasks have a converged SSCHA reference. The [input table](benchmark/inputs.csv) excludes target labels.
- [Frequency errors](benchmark/frequency_errors.csv) reports errors in THz. On the 99 reference phonon paths, the harmonic and corrected mean absolute errors are 1.67 and 0.86 THz.
- [Screening records](screening/all_structures.csv) cover 2,276 relaxed structures and pressure revisits. The [retained proposals](screening/generated.csv) and [ordered substitutions](screening/substitutions.csv) are separate tables.
- [PBE wave vectors](screening/pbe_wavevectors.csv) list local curvatures and sampling intervals. [LiH6 at 25 pressures](screening/LiH6.csv) illustrates the dependence on pressure, sampling and competing structures.

## Downloads

| What you need | File | Size |
| --- | --- | ---: |
| Structures, frequencies and predicted transition temperatures | [Material catalog with CIFs](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/Material-catalog.zip) | 1.4 MiB |
| Fitted model and a runnable prediction from saved forces | [CPU model example](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA-model.zip) | 9.8 MiB |
| Paired input matrices, force probes, targets and validation | [Benchmark](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA.zip) | 554.1 MiB |

All 24 ZIP files together occupy 10.40 GB. The [manifest](data-manifest.json) groups them by use and records the size, URL and SHA-256 digest of every archive. The [guide](docs/reproduce.md) explains which packages to combine. The GitHub source download contains the tables, example and scripts. The large numerical arrays are attached to the release.

## Read a real example

The [example](examples/record.json) is the 200 GPa primitive-cell Γ calculation for LaSc₂H₂₄ on MatterSim-5M. It has 78 optical modes and a 64-configuration probe. Run the following from the root of this repository with Python 3.10 or newer and NumPy.

```bash
python scripts/read_example.py
```

This Γ calculation does not test the rest of the dispersion. Different potentials, pressure relaxations and electronic meshes can yield different signs for the same nominal phase.

## Interpretation

Negative frequencies encode imaginary modes by a signed square root. At Γ the three rigid translations are excluded. A generated proposal enters the retained table when its harmonic minimum is below −0.10 THz and its corrected minimum is at least −0.10 THz on the same path and mesh. This numerical tolerance includes one small negative value. Identify structures by ID, pressure and geometry hash.

WC and JLU are separate high-pressure SuperconGNN estimates in kelvin. Experimental transition temperatures and electron–phonon calculations require independent evidence. A positive curvature at a specified wave vector does not establish dynamical stability across the full Brillouin zone, phase stability or superconductivity.

## Citation and provenance

Ze-Feng Gao, Lei Wang and Zhong-Yi Lu. [*PhononBench-SSCHA*, version 1.0.0](https://github.com/zfgao66/PhononBench-SSCHA/releases/tag/v1.0.0) (dataset and code). Machine-readable citation details are in [CITATION.cff](CITATION.cff).

Please cite the original studies and honor the source-specific terms in the archive documentation. See [provenance and reuse](docs/reproduce.md#provenance-and-reuse) for details.
