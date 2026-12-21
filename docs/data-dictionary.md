# Data dictionary

## Benchmark

Each `task` identifies a calculation. Reused `structure_id` values link different protocols. The 112 pilot and 207 external primitive-cell tests are joined by 230 dispersion tasks. Use `has_reference` before computing any error. Missing targets include unconverged or unsampled cases. Excluding a task without a reference does not give it a physical stability label.

The paths in `benchmark/index.csv` are relative to the extracted **PhononBench-SSCHA.zip** archive. The standalone example maps one row to local files under `examples/`. The three coefficient files in `benchmark/` preserve the fitted and cross-validation parameters. To reproduce held-out predictions, follow the recorded split and fit. Keep both orderings of a metal pair together across pressures and potentials.

| Field | Definition |
| --- | --- |
| `p_GPa`, `T_K`, `q_test` | External pressure, nuclear temperature and reciprocal-space scope |
| `input_file` | Model input at fixed geometry, including the quantum displacement response |
| `prediction_file` | Signed frequencies for the harmonic, ablation and corrected predictions |
| `target_file` | Independent variational reference when available |
| `harm_THz`, `mixed_THz` | Minimum signed frequencies for harmonic and corrected calculations |
| `cross_THz`, `ordinary_THz` | Estimates using distinct-block products and the ordinary product of the cubic vertex |
| `*_mae_THz` | Mean absolute frequency errors for a single task relative to the reference specified by its protocol |

At Γ, `H` and `F` are the mass-weighted harmonic and free-energy matrices in the optical basis `U`, in THz². `F_ordinary` is an alternative estimator. `auxiliary` describes the optimized trial density. `delta = F - H`. Atomic masses are in u, lattice vectors and Cartesian displacements in Å, and probe forces in Ry/Å. The path inputs have eight directly sampled wave vectors. Each path spectrum contains 9 segments of 21 points with repeated endpoints. Tables average errors within each task before averaging tasks equally.

## Discovery calculations

Join `all_structures.csv` and `all_scores.csv` on `uid`. The shorter tables use `id`. `harmonic` denotes a direct pass, `retained` denotes an initial harmonic rejection followed by a pass under the corrected threshold, and `rejected` denotes a remaining rejection. An ordering revisited at another pressure receives another identifier. The 82 retained records have 63 distinct formula strings. The substitution series contains a separate 24 records. The candidate archive stores CIFs under the relative paths in `cif_in_catalog`.

The PBE table has 25 catalog and comparison rows plus 9 reference rows. A row resolves a particular geometry, wave vector, cell and electronic sampling. Several rows may refer to the same material. Use the paired intervals rather than the sign of a single point estimate. WC and JLU estimates in the PBE table use the PBE-relaxed geometry. In the generated table they use the screening geometry.

The LiH₆ series contains 25 pressure points of one cubic ordering. The 128-pair pool includes the initial 32 pairs. The 96-pair check contains only the three subsequent batches. The replacement pool adds a different 32-pair batch to those 96. The two 128-pair pools share samples. The original screen retains its initial classification.

## Frequencies at a specified wave vector

[Candidate frequencies](../screening/candidate_frequencies.csv) joins one row per generated structure to the transition-temperature predictors, the original harmonic minimum and the subsequent phonon calculations. The field `model_at_harmonic_q_THz` is the predicted lowest signed frequency at `harmonic_q`. The column `corrected_min_THz` minimizes over the entire original set of wave vectors. They may differ substantially if the minimum moves.

The fields beginning `sscha0` and `sscha1` refer to independent fixed-centroid runs with 1024 and 2048 final configurations. Those starting `sschaC` use relaxed centroids with 2048 final configurations. The suffixes `cross_q_THz` and `ordinary_q_THz` refer to the harmonic minimum wave vector. Suffixes ending `min_THz` refer to the minimum over the sampled path and mesh. A blank denotes an unavailable result. The sampling grid interpolates the eight commensurate sectors of the 5M calculation. The separate commensurate K calculation of KYH₁₉ appears in [the mode data](../data/figures/KYH19_K.csv).

## Harmonic subspaces

[Zone-center sectors](../benchmark/gamma_sectors.csv) includes all 104 harmonically rejected external records with converged 5M references. Diagonalize the harmonic matrix after removing rigid translations. Partition its eigenvectors at the −0.10 THz threshold. For each SSCHA matrix, calculate the minimum signed frequency in the original rejected subspace (`soft`), its orthogonal complement (`complement`), and the full space. A `mixing` case passes both restricted tests but fails in the full space. For labels, check the full result first. If it fails, the order of testing is soft, complement, mixing. The `cross` and `ordinary` prefixes distinguish the products used in the cubic response.

## First-principles follow-up

The [two PBE ensembles](../epc/README.md) use independent static cell relaxations. In [the result table](../epc/results/summary.csv), `screen_id` refers back to the original 5M cell. The PBE `cif_sha256` is different. The static pressure labels the relaxation. The pressure inferred from the zero-temperature sampled stress is reported separately.

- `raw_interval_criterion` compares two sets of eight pointwise sampling intervals for a single independent 2 × 2 × 2 force population. A positive assignment requires both lower bounds to be positive at every momentum. A negative assignment requires both upper bounds below zero at a common momentum. All other results are unresolved.
- `stationarity_checked_sign` also requires optimization convergence and no flagged trial multiplet at the 0.05 Holm threshold. A warning leaves the result unresolved. Neither test certifies stability at other momenta, at nonzero temperature or after full centroid and cell relaxation.
- `WC_model_K` and `JLU_model_K` are pressure-dependent estimates at the PBE coordinates. `WC_excluded_fold_K` uses a different ensemble trained with the entire fold containing the corresponding chemical group omitted. The three values are not calculated from the DFPT electronic response.
- [Training overlap](../screening/temperature_overlap.csv) joins each screen ID and its original geometry hash to the two temperature training sets. Each column counts training rows with the indicated matching fields. `chemical_group` compares the set of nonhydrogen elements. `composition` compares stoichiometry reduced to coprime counts. `composition_pressure` also requires the same pressure, and `composition_pressure_SG` adds the same space-group number. The last column for each fit gives those training IDs. The table contains no structural novelty labels.

### LiH₆ conditional pairing data

The [gap table](../epc/results/Li160/conditional_gaps.csv) contains 144 numerical settings of the same structure. Select `mesh=q2`, `interpolation=direct`, `approximation=refit_ordinary`, `width_Ry=0.02` and `normalization=Nq-1` to reproduce the main example. These values use zero-temperature SSCHA phonons and DFPT matrix elements at the static cell and centroids.

- `mesh` specifies the phonon, electronic and double-delta meshes. The linear sizes are 2/16/48, 4/12/36, 4/16/48 and 6/18/54 for `q2`, `q4`, `q4k16` and `q6k18`. Only the first grid has direct SSCHA sampling.
- `fixed_ordinary` and `fixed_cross` use the population drawn independently from the trial distribution. `refit_ordinary` and `refit_auxiliary` give the free-energy and auxiliary matrices after optimizing on that population. The [deletion data](../epc/results/Li160/refit_blocks.csv) have `omitted=-1` for all 1,536 configurations and 0–7 for eight block deletions.
- `normalization` is the denominator of the nonzero wave-vector weights. `Elog_K` and `E2_K` give the logarithmic and root-mean-square energies divided by the Boltzmann constant. `lambda_total` is dimensionless. The fields beginning with `ME_K` and `AD_K` give the linearized Eliashberg and Allen–Dynes solutions in kelvin. The suffixes `mu10` and `mu13` mean μ* = 0.10 and 0.13. Additional cutoff checks are stored for the reference broadening and refitted ordinary spectrum.
- [The sign checks](../epc/results/Li160/refit_meshes.csv) include both interpolations. `jointly_admissible` records whether all four complete spectra pass the checks on that mesh, the finer mesh and the directions near Γ. This flag controls only the conditional calculation. The independent stability assignment is retained separately in [endpoint.json](../epc/results/Li160/endpoint.json).

## Sampling uncertainty at Γ

Each row of [gamma_intervals.csv](../benchmark/gamma_intervals.csv) corresponds to one converged external structure. Each of the ordinary and cross products has an unshifted and a residual-shifted estimate. The columns ending in `se_THz2` give the delete-one-block jackknife standard error in squared cyclic frequency. The bounds and deletion extrema are in signed THz. The two flags require strictly positive lower bounds for both unshifted products, or for all four estimates. These flags describe a sensitivity check and leave the original labels unchanged.
