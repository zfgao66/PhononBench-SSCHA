# Reproducing the results

Use the current checkout with the [v1.0.0 data release](https://github.com/zfgao66/PhononBench-SSCHA/releases/tag/v1.0.0). This guide describes the published filenames. Some archive notes refer to working figure numbers or to the original local filenames. Use the structure ID, pressure, potential, sampling protocol and geometry hash to join records.

## Choose a subset

From the root of the repository, use Python 3.10 or newer. The downloader uses the standard library, writes ZIP files to `downloads/` and verifies each against [the manifest](../data-manifest.json). It does not extract archives or execute downloaded files. An existing file must match the expected checksum. Move any mismatched copy aside before retrying. Version 1.0.0 of the data remains unchanged. The current downloader resumes interrupted transfers from hidden `.part` files in that directory. Repeat the command to continue, and allow only one download per destination file.

```bash
python scripts/download.py --list
python scripts/download.py --group catalog --group example
python scripts/download.py --group core
python scripts/download.py --group core --check
```

Use `--dir PATH` to change the destination. For a single archive use `--file PBE-SSCHA.zip`. The `--all` option transfers 10,402,638,692 bytes before extraction. The same digests are in [SHA256SUMS.txt](../SHA256SUMS.txt).

| Group | Approximate size | Use |
| --- | ---: | --- |
| `core` | 554 MiB | 549 benchmark tasks, input probes, reference data and fitted coefficients |
| `example` | 9.8 MiB | Run a saved force probe through the fitted correction |
| `catalog` | 1.4 MiB | CIFs, frequencies, pressure-resolved scores and local PBE tests |
| `forces` | 3,020 MiB | Supporting benchmark force ensembles, controls and path calculations |
| `generation` | 322 MiB | High-pressure SuperconGNN and two rounds of InvDesFlow-AL |
| `screening` | 4,084 MiB | Seven screening partitions, input structures, competing phases, pressure readouts and the catalog |
| `validation` | 1,339 MiB | Binary transfer, explicit 5M calculations and PBE force calculations |
| `pressure` | 593 MiB | Pressure controls, mode tests and the catalog |

Groups share some files. The downloader checks each unique file only once per invocation.

## Benchmark and model

1. To preview a single Γ task, install NumPy and run `python scripts/read_example.py` from this repository. All inputs for this example reside in `examples/`.
2. Extract `PhononBench-SSCHA.zip` into an empty directory. Run `python verify.py` there with NumPy installed. It checks 1,839 file digests, reconstructs the regression and checks all 549 tasks. For the 99 converged dispersion tasks the harmonic and corrected mean absolute errors are 1.6721 and 0.8579 THz, respectively. Keep missing references separate from signs of curvature.
3. For a model prediction, extract `PhononBench-SSCHA-model.zip` separately. Follow `requirements-cpu.txt` and run `python src/predict.py --case CaNap300_5M` from its root. Saved forces let this example run on a CPU.
4. For the full benchmark ensembles extract `Benchmark-support.zip`, `Benchmark-ensembles.zip` and `Benchmark-path-ensembles.zip` into **one empty directory**. The paths of the three parts are disjoint. Follow the included environment notes and run `python src/check_release.py --strict` there. `FULL-SHA256SUMS.txt` covers the merged calculation files.

## Screening and physical checks

For a direct cross-check leave the downloaded ZIP files intact and run from the repository root.

```bash
python scripts/download.py --group screening
python scripts/verify_screening.py
```

The verifier checks 2,276 records, links the separate geometry and pressure tables, and matches the generated, substitution and local PBE rows to the CIFs. The optional `--quick` skips the full scan of unused archive members. Pass `--dir PATH` if you changed the download directory. Use a regular Python interpreter with assertions enabled.

For the following checks extract each ZIP into a separate writable directory unless the archive documentation specifies a shared root. Use the requirements or environment file in that archive and run from its root. Python 3.12 was used for the stored-output checks.

| Archive | Starting point |
| --- | --- |
| InvDesFlow-AL-Hydrides | `python replay_generation.py` checks first-round proposals and the generation index. |
| InvDesFlow-AL-round2 | `python verify_active.py` checks the frozen inputs, selection and generated records. |
| SuperconGNN-HP | See `README.md` for the WC and JLU training protocols and saved predictions. |
| Pressure-readouts | `python replay_scores.py` evaluates the stored graph features. |
| Search-inputs and Competition | Use the shared paths described in the Competition README to reconstruct the restricted hull. |
| SSCHA-binary-validation | `python repro/replay.py` reproduces the binary transfer and local validation tests. |
| 5M-SSCHA | See its README for explicit variational calculations, including the shared inputs from Search-inputs. |
| PBE-SSCHA | `python check_completed.py --strict` checks completed estimates and preserves the record of incomplete runs. |
| Pressure-series and Mode-tests | Start with their READMEs for pressure dependence and force resampling. Each has its own replay directory layout. |

WC and JLU estimates depend on the structure supplied to each readout. Report the geometry ID and pressure with each value. A result at one wave vector has local scope. The pressure series can contain several evaluations of the same ordering.

## Provenance and reuse

The generator builds on [Han et al., InvDesFlow-AL](https://doi.org/10.1038/s41524-025-01830-z). The frozen tensors are a subset of [Xiao-Qi Han's deposited checkpoint](https://doi.org/10.5281/zenodo.15469341) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The additional weights were adapted on hydride data and structural feedback. The two generation archives include attribution in `SOURCES.md`, source and revision records in `upstream.json`, and `fetch_pinned.py` for inputs needed for a fresh generator run. The saved-output checks above do not need to fetch those files.

Administrative identifiers and machine-specific paths were removed from public computation records. The affected inventories and their original and public checksums are recorded in `publication_changes.json` or `forecast_publication_changes.json` where applicable. Numerical arrays, crystal structures and physical settings were preserved.

The study tables, fitted parameters, analysis code and force records are provided for inspection and reproduction. Upstream data, software and pretrained models retain their own terms. No blanket license is assigned to the collection.

## Additional checks in the current checkout

```bash
python scripts/download.py --group core
python -m phononbench_sscha.gamma
python scripts/download.py --group screening
python scripts/download.py --file 5M-SSCHA.zip
python scripts/candidate_frequencies.py
```

The first analysis recomputes the harmonic subspace tests, the exclusion fraction and its bounds using the 16 missing labels. The second reads `Screen-A.zip` through `Screen-G.zip`, `Material-catalog.zip` and `5M-SSCHA.zip` for the [wave-vector comparison](../screening/candidate_frequencies.csv). Both produce CSV files under `outputs/`. See the [column definitions](data-dictionary.md#frequencies-at-a-specified-wave-vector) for the sampling conventions.

## Residual forces at fixed trial distribution

```bash
python scripts/download.py --group core
python scripts/download.py --file Benchmark-ensembles.zip
python scripts/gamma_stationarity.py
python scripts/gamma_intervals.py
```

The [stationarity table](../benchmark/gamma_stationarity.csv) checks the fitted variational equations for the 191 external Γ references. It uses the independent validation pairs and both SSCHA estimators, with no refitting. The harmonic screen rejects 47 out of 133 cross-product passes. Requiring positive frequencies for both products, with and without the shift by the force-averaged residual, leaves 130 passes. Of these, the harmonic screen rejects 44. This is a sensitivity check on a finite-sample, fixed-potential reference.

The root-mean-square dimensionless residual `eta` is below 0.10 in all 47 reversals. A precise force average can nevertheless resolve a small difference from stationarity. The column `any_Holm_005` flags 189 of 191 structures with at least one such trial multiplet, including all 47 reversals. The standard errors here condition on the fitted distribution. They exclude uncertainty from SSCHA optimization and the choice of potential. For the 104 harmonic rejections, `soft_t` is the trace per mode of the residual in the originally rejected subspace divided by its paired standard error. Its magnitude exceeds three for 11 of the 47 reversals. The four signed frequencies, in THz, are tabulated before and after adding the residual to each fixed response. The shifted values are diagnostics only.

The [sampling intervals](../benchmark/gamma_intervals.csv) are reconstructed directly from the same archived validation forces. The CPU calculation deletes one of eight equally sized blocks of displacement pairs in turn. Each cross product still uses all distinct pairs in the retained sample. On each replicate we recompute the two products and their residual-shifted versions. We take the jackknife standard error of the lowest eigenvalue in THz², multiply it by the two-sided 95% Student critical value with seven degrees of freedom, then transform the endpoints by the signed square root. All four lower bounds are positive for 124 structures, with 38 harmonic rejections. These are pointwise intervals conditional on each trial distribution. They exclude uncertainty from the optimizer and from the potential.

## PBE response and force checks

The [v1.1.0 supplement](../epc) keeps its small input archives directly in the repository. They are independent of the 24 original release archives. `python epc/reproduce.py --check` performs the mesh, projection and sign checks in the [follow-up instructions](../epc/README.md). Add `--all-populations --response` to reconstruct the stored static Hessians and evaluate the fourth-order sensitivity.

Add `--full` to include all eight electronic broadenings and to reproduce every row in the [conditional gap table](../epc/results/Li160/conditional_gaps.csv). An excluded spectrum has no corresponding gap solution. Check the [interpolation table](../epc/results/Li160/refit_meshes.csv) for the signed minima and the [independent decision](../epc/results/Li160/endpoint.json) for residuals in the trial distribution.

The [temperature overlap audit](../scripts/temperature_overlap.py) reads the registry of 840 labeled training examples from the original SuperconGNN-HP archive. It deliberately excludes anchors and external test examples. The [temperature replay](../epc/pressure_replay.py) verifies the PBE geometry hashes against the archived graph features and uses the original frozen readout weights.
