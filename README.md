# PhononBench-SSCHA

PhononBench-SSCHA predicts how nuclear quantum motion and anharmonicity change the phonon spectrum of a compressed hydride. The model combines a harmonic dynamical matrix with forces from a 64-configuration probe. It selects structures with imaginary harmonic modes for explicit stochastic self-consistent harmonic approximation (SSCHA) calculations.

This repository accompanies *Recovering Candidate Superconducting Hydrides Missed by Harmonic Screening* by Ze-Feng Gao, Lei Wang and Zhong-Yi Lu. It includes the matrix regression, frozen coefficients, training IDs, six CPU examples, candidate tables and scripts for reproducing the figures. The [v1.0.0 release](https://github.com/zfgao66/PhononBench-SSCHA/releases/tag/v1.0.0) contains the original paired benchmark and supporting calculations. Version 1.1.0 adds [two first-principles follow-ups](epc) to the source tree. [中文说明](docs/guide-zh.md)

## Installation

```bash
conda env create -f environment.yml
conda activate phononbench-sscha
```

Alternatively, use Python 3.12 and run `python -m pip install -r requirements-cpu.txt -r requirements-figures.txt`. Run the commands below from the repository root.

## Predict a phonon dispersion

```bash
python -m phononbench_sscha.inference --case CaNap300_5M --out outputs/predictions
python -m phononbench_sscha.inference --case all --out outputs/predictions
```

Each [example structure](examples/cifs) has a [cached force response](examples/probes) at 300 GPa. The CPU command reads the response and the [5M coefficients](checkpoints/transfer_5M.json). A new CIF first requires relaxation, harmonic force constants and a force probe. See [model inputs](docs/model.md) for that workflow.

For CaNa₂H₂₄, the lowest signed frequency on the sampled path changes from −17.9035 to +0.3907 THz. The output `explicit_SSCHA_requested` flags this structure for further calculation. The paper uses the following rule on the same sampled wave vectors.

```text
retained = (harmonic_min < -0.10 THz) and (corrected_min >= -0.10 THz)
```

At Γ we remove the three rigid translations. Negative signed frequencies represent imaginary modes. The six examples predict phonons at a nuclear temperature of 0 K.

## Data and frozen splits

The [benchmark index](benchmark/index.csv) covers 549 tasks for 326 structure IDs. A structure can occur in more than one protocol. All tasks with a converged reference enter the corresponding [mean absolute error](benchmark/frequency_errors.csv), in THz.

| Evaluation | Tasks | Converged | Harmonic MAE | Corrected MAE |
| --- | ---: | ---: | ---: | ---: |
| Pilot Γ, MatterSim-1M | 46 | 40 | 2.853 | 2.346 |
| Pilot Γ, MatterSim-5M | 66 | 64 | 1.733 | 0.940 |
| External Γ, MatterSim-5M | 207 | 191 | 1.975 | 1.221 |
| Dispersion, MatterSim-5M | 230 | 99 | 1.672 | 0.858 |

In the external Γ set, harmonic screening discards 47 of 133 structures with positive SSCHA results. These 47 structures span 41 metal pairs. Requiring positive minima under all four [product and residual checks](docs/reproduce.md) leaves 44 harmonic rejections among 130 passes. This count describes the zone center of one hydride family at 300 GPa. The 99 converged path calculations come from 168 harmonic rejections. The two sets share 92 structure IDs.

[Task assignments](data/splits/tasks.csv) and [training IDs](data/splits/training_ids.csv) specify each fit. The external Γ fit uses 21 pilot labels. The path model uses up to 64 converged pilot labels and excludes the query metal pair. The [input-only table](benchmark/inputs.csv) omits the target frequencies.

The [harmonic subspace table](benchmark/gamma_sectors.csv) shows why the model predicts a matrix. Five structures have a negative direction in the full SSCHA Hessian even though both diagonal blocks pass when the originally soft modes are separated from the rest.

The [stationarity checks](benchmark/gamma_stationarity.csv) repeat the comparison using both cubic products and a perturbation of the variational equation. Of 130 structures passing all four tests, the harmonic screen excludes 44. Among 124 with positive lower [sampling bounds](benchmark/gamma_intervals.csv) in all four, it excludes 38. See the [protocol and limitations](docs/reproduce.md#residual-forces-at-fixed-trial-distribution).

Download the [paired benchmark](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA.zip) (554 MiB) and [candidate CIFs](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/Material-catalog.zip) (1.4 MiB) directly. The same files can be retrieved from the repository root.

```bash
python scripts/download.py --group core --group catalog
```

Run the same command again to resume an interrupted transfer. The downloader verifies [SHA-256 checksums](SHA256SUMS.txt). The [release guide](docs/reproduce.md) lists separate downloads for the force ensembles, InvDesFlow-AL, SuperconGNN, explicit SSCHA and PBE calculations.

## Training

```bash
python -m phononbench_sscha.fit --data downloads/PhononBench-SSCHA.zip --out outputs/checkpoints
python -m phononbench_sscha.inference --case LaScp300_5M --weights outputs/checkpoints/transfer_5M.json
```

The [fitting code](phononbench_sscha/fit.py) reconstructs the external Γ fit, the full 5M fit and 17 leave-one-pair-out fits from the archived force probes and pilot Hessians. It compares the coefficients with the [released checkpoints](checkpoints).

## Reproduce the figures and screening

```bash
python scripts/reproduce_figures.py --out outputs/figures
python scripts/reproduce_screening.py --out outputs/generated.csv
```

The [plotting script](scripts/reproduce_figures.py) and [source data](figures) reproduce the harmonic screening counts, the two dispersion examples, and the mode analysis of KYH₁₉. Both commands work from a checkout without large downloads.

![The frequency errors and lowest phonon branches of CaNa₂H₂₄ and NaSc₂H₂₄ at 300 GPa](figures/fig2-dispersion.png)

Of [2,276 screening records](screening/all_structures.csv), 777 pass the harmonic threshold directly. The correction retains [82 further records](screening/generated.csv) spanning 63 formulas. Of these, 81 have a strictly positive corrected minimum. YH₆ (G0633) remains at −0.067 THz, inside the tolerance. [Wave-vector comparisons](screening/candidate_frequencies.csv) give the predicted frequency at the original harmonic minimum and explicit 5M SSCHA calculations where available. For KYH₁₉ the prediction at K is +5.53 THz, while the minimum moves close to Γ at +0.23 THz. The [24 ordered substitutions](screening/substitutions.csv) are reported separately.

## First-principles checks

The [two-candidate follow-up](epc) includes PBE forces, independent SSCHA samples and the electronic matrix elements for cubic LiH₆ and SrH₁₀. The [summary](epc/results/summary.csv) distinguishes the model temperatures from the [free-energy curvatures](epc/results/sampled_sectors.csv). At the densest electronic and momentum meshes the unstable harmonic subspaces carry 42.85% and 10.40% of the [projected electronic trace](epc/results/electronic_trace.csv), respectively, at 0.020 Ry broadening. These percentages are not fractions of the electron–phonon coupling constant.

On the [directly sampled grid](epc/results/Li160/refit_intervals.csv), all eight LiH₆ wave vectors have positive nontranslational frequencies after reoptimization. The [conditional gap solutions](epc/results/Li160/conditional_gaps.csv) give 405.6 and 392.0 K at μ* = 0.10 and 0.13 for the static 160 GPa volume. The independent trial distribution has two detectable residuals, and the [interpolation tests](epc/results/Li160/refit_meshes.csv) disagree on the denser grids. The finite-grid solutions do not establish a stable phase or a converged transition temperature.

```bash
python -m pip install -r epc/requirements.txt
python epc/reproduce.py --check
```

See [the PBE workflow](epc/README.md) to rebuild the Hessians, repeat the pressure readouts and inspect the geometry and convergence tests. The [temperature training audit](screening/temperature_overlap.csv) lists catalog entries that share composition, pressure and space group with records used by either temperature regression.

## Verification

```bash
python -m unittest discover -s tests -v
python scripts/read_example.py
python -m phononbench_sscha.verify_paths --data downloads/PhononBench-SSCHA.zip
```

The tests exercise the six model examples, split membership, pressure checks, material selection and all three figures. The last command reconstructs all 230 path predictions from the core archive. For an independent check of the catalog against the original screening partitions, see [screening verification](docs/reproduce.md#screening-and-physical-checks).

## Output columns

`summary.json` gives the fitted fold, signed minima and screening decision. `mesh_minima.csv` contains eight commensurate wave vectors. `path_minima.csv` contains 189 path positions, including repeated endpoints. `phonons.npz` stores the matrices and all branches.

In the candidate tables, `Tc_WC_K` and `Tc_JLU_K` are two SuperconGNN estimates on the specified geometry. Join records by structure ID, pressure and CIF hash. See the [data dictionary](docs/data-dictionary.md), [PBE wave-vector results](screening/pbe_wavevectors.csv) and [LiH₆ pressure series](screening/LiH6.csv).

## Citation

If you use these data or models, please cite the version you used. A [CITATION.cff](CITATION.cff) file is included.

```bibtex
@misc{GaoPhononBenchSSCHA,
  author = {Gao, Ze-Feng and Wang, Lei and Lu, Zhong-Yi},
  title  = {{PhononBench-SSCHA}: Paired phonon data for high-pressure hydrides},
  year   = {2026},
  note   = {Dataset and code, version 1.1.0},
  url    = {https://github.com/zfgao66/PhononBench-SSCHA/releases/tag/v1.1.0}
}
```

## License and intended use

The model prioritizes structures for explicit calculations. A positive curvature at selected wave vectors cannot establish stability throughout the Brillouin zone. Predicted transition temperatures require independent confirmation. Upstream software, data and weights retain their original terms. See [provenance and reuse](docs/reproduce.md#provenance-and-reuse).
