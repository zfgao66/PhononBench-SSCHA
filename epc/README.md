# First-principles follow-up

Two structures from the [screening catalog](../screening/generated.csv) were re-relaxed with PBE. O00006 is cubic LiH₆ at 160 GPa. D02007 is cubic SrH₁₀ at 300 GPa. The pressures refer to the static cells. The [earlier 38 K estimate at 150 GPa](https://doi.org/10.1107/S2053229613028337) applies to rhombohedral LiH₆. The pairing calculation below concerns the cubic geometry. The force ensembles keep the cell and centroids fixed at a nuclear temperature of 0 K.

With 1,536 PBE configurations of LiH₆, the lowest ordinary SSCHA frequencies are +19.49, +8.87 and +11.23 THz at Γ, N and H. Both estimates have positive 95% sampling bounds on this mesh. Two of 36 trial-mode groups at N have detectable residuals. All nine reoptimizations on the same population converge and retain positive minima. SrH₁₀ has a residual in one trial multiplet and a mean force on the 32f hydrogen coordinate. The independent structural assignments remain unresolved for both candidates.

For cubic LiH₆, the [conditional solutions](results/Li160/conditional_gaps.csv) on the directly sampled 2 × 2 × 2 grid give 405.6 and 392.0 K at μ* = 0.10 and 0.13. The row identifiers are `q2`, `direct`, `refit_ordinary`, `Nq-1` and 0.020 Ry. The PBE static cell corresponds to 160 GPa. The estimated variational pressure is 177.84 GPa. The coupling is 8.751 and the logarithmic energy divided by the Boltzmann constant is 749.7 K. The [mesh checks](results/Li160/refit_meshes.csv) show why a transition cannot be assigned to the material. Interpolation of the full matrix gives 397.8 K on the 6 × 6 × 6 grid at μ* = 0.10, while interpolating its correction to the harmonic matrix leaves 136 of 216 momenta unstable. No gap equation is solved for that construction. These calculations cannot establish a converged transition temperature or a stable phase.

The [numerical criteria](endpoint_rules.md) were set after the exploratory calculations. The [two-candidate study](sampling_limit.md) ended with Li05 and Sr04. Its results remain in [the Li05 decision](results/Li160/Li05_endpoint.json) and [the Sr04 decision](results/Sr300/endpoint.json). The [independent LiH₆ follow-up](li_followup.md) used Li05 to optimize the force constants, then drew one new population of 768 opposite pairs, Li06. The [variational check](variational_check.md) uses those same new forces to assess how reoptimization affects the result.

## Reproduce the checks

Run from the repository root with Python 3.12. The two small input archives are in this checkout. The main phonon benchmark download is optional here.

```bash
python -m pip install -r epc/requirements.txt
python epc/reproduce.py --check
```

The command verifies the input digests, reconstructs the seven DFPT grids, checks space-group covariance and compares projected linewidths with the code output. It also checks the integrated electronic weights, identifies the original displacement populations for each update, recomputes stationarity from paired forces and applies the curvature criteria. The example Einstein spectrum tests the gap solvers separately from the two materials.

Results appear in `outputs/epc/results/`. The corresponding paper tables are in [results](results).

| Table | What it records |
| --- | --- |
| [summary.csv](results/summary.csv) | One row per relaxed cubic cell, signed minima, residuals, two neural-network readouts and domain flags |
| [sampled_sectors.csv](results/sampled_sectors.csv) | The three inequivalent momenta of each 2 × 2 × 2 primitive supercell with sampling intervals |
| [electronic_trace.csv](results/electronic_trace.csv) | All seven meshes and eight double-delta widths for each mesh |
| [refit_intervals.csv](results/Li160/refit_intervals.csv) | LiH₆ static free-energy and auxiliary modes after variational reoptimization, with leave-one-block-out intervals |
| [refit_meshes.csv](results/Li160/refit_meshes.csv) | Full-matrix and correction interpolation tests with every mode included |
| [conditional_gaps.csv](results/Li160/conditional_gaps.csv) | Couplings, moments and gap temperatures for complete admissible spectra at fixed cubic geometry |

The material folders contain the sequence of updates and the sampling pressures. The ensemble tables include independent multiplet checks on the original trial distributions. For LiC1 the multiplet representatives refer to the conventional reciprocal basis. Its sectors table unfolds the results to primitive momenta. The electronic-mesh comparison uses the first displacement pair and the root-mean-square force on the 5 × 5 × 5 grid as the denominator. Each ensemble has a full-mesh `sectors.csv` and symmetrized mean forces in `centroid.csv`. For the final samples, `stationarity.csv` resolves residuals by multiplet and `endpoint.json` records the resulting sign. The stability and exclusion tables distinguish direct interpolation of the free-energy matrix from interpolation of its correction to the harmonic matrix. Interpolated points do not add independent PBE configurations.

## Reconstruct the matrices from forces

Install the CPU build of PyTorch 2.7.1 in the same environment for the force contractions. No GPU is required.

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python epc/reproduce.py --all-populations --check --response --full
```

Use `--forces` for just the final force populations or `--material Li160` and `--material Sr300` for a single system. `--all-populations` rebuilds each archived Hessian, including the Li04 split-sample diagnostic and the separate 112-atom check. The jackknife acts on the smallest nontranslational eigenvalue in squared cyclic frequency before the signed root is applied. Where included, `--response` tests the fourth-order vertex in each independent momentum sector. A nonpositive denominator is flagged and that inversion is omitted.

For the optional force-constant optimization replay, use a separate environment with python-sscha 1.6.2, CellConstructor 1.6.2 and ASE. After the first command has unpacked the archives, run

```bash
python epc/sscha_replay.py Li01 Li02 Li03 Li04 Li05 Sr01 Sr02 Sr03
python epc/variational.py
```

The script starts from the archived displacements, masses and force constants. It checks the sample weights and updated force constants independently of the published final frequencies. The first populations supply a preconditioned update only. LiC1 uses a transported trial matrix in the conventional cell and does not enter the optimization. Independent samples, including unsuccessful checks, are never pooled across distributions. The second command repeats the nine optimizations of Li06. They use the full population and eight deletions of equal blocks of opposite-displacement pairs. This calculation measures the sensitivity to force-constant optimization on the same population. The independent sign assignment is made at the trial distribution from Li05.

## Conditions for a gap solution

The file [refit_status.json](results/Li160/refit_status.json) records the status of the independent sample and the reoptimized variational calculation separately. A stationary, positive curvature claim at the sampled momenta requires both checks. No electronic calculation is used as evidence of structural stability.

The [conditional gap solver](conditional.py) requires accepted variational fits with at least half the effective sample size, and positive central values in all four complete spectra on the original mesh. It tests both direct interpolation of the free-energy matrix and interpolation of its difference from the harmonic matrix before including finer meshes. The original eight momenta require no interpolation. A nonpositive mode in any of the four spectra on a mesh, in the supplementary 12 × 12 × 12 interpolation or along the nine checks near Γ excludes that construction for all four spectra. A solution on a particular mesh is conditional on that spectrum, fixed cell, fixed centroids and the electronic integration. It cannot resolve uncertainty in the sign of the curvature. Add `--full` to check all electronic broadenings and two normalizations. The reference broadening is 0.020 Ry. `ME_K_mu10` and `ME_K_mu13` denote linearized isotropic Eliashberg solutions for μ* = 0.10 and 0.13. `AD_K_mu10` and `AD_K_mu13` are Allen–Dynes estimates for the same inputs.

## What was measured

For each nonzero momentum the mass-weighted Cartesian electron–phonon response is projected onto the entire negative eigenspace of the harmonic dynamical matrix. `trace_negative_pct` gives the ratio of the projected trace to the total, summed over momenta. `printed_negative_pct` uses the independently printed QE linewidths with the star multiplicities. A line width parameter on an imaginary mode is an electronic weight here. It is not a lifetime.

The hydrogen-only geometric reference is `hydrogen_geometric_pct`. The site control in `trace_site_blocks_pct` retains the 3 × 3 Cartesian block of every atom at every momentum. This fixes the atom masses, directional diagonal blocks and total trace. Only interatomic terms are set to zero. `ratio_full_to_site` is the ratio of the two projections. The squared energy scale associated with `sqrt_I_meV` is a trace moment. For any orthonormal, positive set of modes at the same geometry and weights it equals the sum of the mode couplings times their squared energies. This moment alone specifies neither the coupling constant nor the transition temperature.

The double-delta integration omits Γ and assigns each other momentum weight 1/(Nq − 1). The table also gives the scale for weights 1/Nq. Γ remains in the stability test after projecting out only the three translations. A spectrum with a nonpositive mode is never made usable by taking absolute frequencies or deleting branches. See the [SSCHA electronic response tutorial](https://sscha.eu/Tutorials/tutorial_07_simple_electron_phonon/) and [Quan, Ghosh and Pickett](https://doi.org/10.1103/PhysRevB.100.184505).

## Input files and units

The [LiH₆](inputs/Li160.zip) and [SrH₁₀](inputs/Sr300.zip) archives are listed in [SHA256SUMS.txt](inputs/SHA256SUMS.txt). The JSON index in each archive identifies the original screen ID, PBE geometry, pseudopotential hashes, grid partitions, sample sizes, random seeds, update lineage and stopping status.

- `static/` contains structural relaxation inputs. The JSON index includes the final cell, fractional coordinates, force and pressure checks and energies. LiH₆ also includes the rhombohedral energy reference.
- `checks/` contains electronic-mesh, force-cutoff and Γ-point checks. `jobs/` contains input decks, Cartesian dynamical matrices and the double-delta response for each irreducible momentum. A recorded inverse atom permutation restores the original SrH₁₀ order for one momentum. Each full-grid momentum must appear exactly once.
- `epc_v1/<population>/samples.npz` contains displacements, coordinates and cell vectors in Å, atomic numbers, the trial force constants in Ry/bohr², and reciprocal vectors in the CellConstructor convention. Multiplying these vectors by the direct cell gives reduced coordinates. Each consecutive pair of displacements sums to zero.
- `forces.npz` contains eV per supercell, forces in eV/Å and pressure-positive stress components in GPa in the order xx, yy, zz, yz, xz, xy. The corresponding `probe_*.in` file illustrates one displaced configuration per electronic mesh. Other configurations use the archived Cartesian centers plus their displacements.
- `stats.npz` stores mass-weighted matrices in THz². `trial` is the Gaussian matrix, `avg` the mean force response, `plug` the ordinary bubble result and `cross` the distinct-block product. `jack` stores leave-one-block-out matrices. `jk` stores the central value and lower and upper interval endpoints in THz, then the standard error in THz².
- The pseudopotentials are identified by SHA-256 and the [PseudoDojo source archive](https://www.pseudo-dojo.org/pseudos/nc-sr-04_pbe_standard_upf.tgz). This release contains derived data and QE inputs and response files. It does not redistribute the pseudopotentials or wave functions.

## Replay the temperature readouts

Use [SuperconGNN-HP.zip](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/SuperconGNN-HP.zip) from the original data release. Check its digest against [the release manifest](../SHA256SUMS.txt) and extract to `downloads/SuperconGNN-HP/`. With PyTorch installed, run

```bash
python epc/pressure_replay.py downloads/SuperconGNN-HP
python scripts/temperature_overlap.py downloads/SuperconGNN-HP
```

The first command checks the [CIFs](models/cifs), the [cached graph features](models/compact), the [two pressure readouts](models/scores.csv) and [WC predictions trained without the fold containing Li–H or Sr–H](models/wc_excluded_fold.csv). The standard deviation over seeds is not a confidence interval. Both cubic structures lie beyond the structural support of the JLU fit. LiH₆ is also outside its training pressure range.

The [training overlap table](../screening/temperature_overlap.csv) covers all 82 generated records and the 24 separate substitutions. A shared formula, pressure and space group does not ensure identical coordinates. Missing matches do not establish novelty. The comparison concerns only the labeled temperature fits.
