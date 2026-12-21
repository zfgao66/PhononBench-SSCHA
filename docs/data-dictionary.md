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
