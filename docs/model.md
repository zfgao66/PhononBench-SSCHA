# Model inputs and training

## Run the six examples

The files under `examples/probes/` are the original `inputs/path/` members of the [paired benchmark](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA.zip). Their [CIFs](../examples/cifs/) identify the structures. The model reads only the corresponding response arrays, fractional positions and coefficients.

| Case | Formula | Harmonic minimum (THz) | Corrected minimum (THz) |
| --- | --- | ---: | ---: |
| CaNap300_5M | CaNa₂H₂₄ | −17.9035 | +0.3907 |
| KZrp300_5M | KZr₂H₂₄ | −1.8960 | +0.2483 |
| LaScp300_5M | LaSc₂H₂₄ | −4.0304 | +0.2840 |
| NaScp300_5M | NaSc₂H₂₄ | −12.1869 | +0.3018 |
| SrVp300_5M | SrV₂H₂₄ | −13.5432 | −6.0243 |
| SrZrp300_5M | SrZr₂H₂₄ | −3.7501 | −0.1431 |

All six cases use 300 GPa, MatterSim-5M and 0 K. The first four satisfy the paper threshold. SrZr₂H₂₄ remains below the threshold even though its independent SSCHA reference has a positive minimum. The additional review flag records a sensitivity test and does not change the primary selection.

For any of the 230 published path probes, extract the core archive to `downloads/core`, keep the filename intact, and run for example

```bash
python -m phononbench_sscha.inference --input downloads/core/inputs/path/NaScp300_5M.npz --pressure 300 --out outputs/predictions
```

The exact positions in `data/path_positions.npz` are the `pos` arrays from `data/acq/<structure_id>/bare.npz` in `Benchmark-support.zip`. Recomputing fractional coordinates from Cartesian coordinates can change a site at a cell boundary by a roundoff error and change its periodic image in the interpolation. The workflow checks that the original positions match the probe before constructing the supercell.

## From forces to frequencies

For each of eight commensurate wave vectors, the input stores the harmonic matrix H, trial matrix T, projected basis U, average response A and cubic correction B. The model uses dimensionless features built from these matrices, the hydrogen projector and the external pressure. The scaled, symmetrized residual is added to H. At Γ, the basis omits the mass-weighted translation subspace. The [matrix code](../phononbench_sscha/matrix.py) implements the feature map and iteratively reweighted fit.

The [dispersion code](../phononbench_sscha/dispersion.py) inverts the eight matrices to force constants and interpolates the nine path segments Γ–M, M–K, K–Γ, Γ–A, A–L, L–H, H–A, L–M and K–H. Each segment has 21 points, including both endpoints. The signed square root of an eigenvalue gives its frequency. Full arrays retain all modes. Reported screening minima remove rigid translations at Γ.

The `static` model uses harmonic features, `avg` adds the mean response, and `mixed` also uses the cubic response. The `center` output tests sensitivity to subtraction of block means.

## Frozen cohorts

The [fit memberships](../data/splits/training_ids.csv) use structure IDs from the pilot Γ tasks. The `frozen` fit contains the original 21 labels for the independent Γ test. The full path fit uses all 64 converged 5M pilot tasks. For a pair represented in the pilot data, both orderings and all sampled pressures for the same metal pair are withheld. For La–Sc, this leaves 60 training rows. The 1M and 5M pilot cross-validation coefficients are preserved separately.

```bash
python scripts/download.py --group core
python -m phononbench_sscha.fit --data downloads/PhononBench-SSCHA.zip
python -m phononbench_sscha.verify_paths --data downloads/PhononBench-SSCHA.zip
```

The fitting command reads training labels from the pilot cohort only. It verifies the weights after fitting. The path verification compares predicted branches and minima to the recorded predictions, independent of whether an SSCHA label converged.

## Prepare another force probe

The [model archive](https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/PhononBench-SSCHA-model.zip) includes the separate simulation sources under `src/`. Its structure builder supports two distinct elements from the supplied metal list on the 1b and 2c sites of the hexagonal P6/mmm AB₂H₂₄ prototype at 150–300 GPa. The simulation step requires the 5M MatterSim checkpoint, python-sscha, CellConstructor, Phonopy, PyTorch and a CUDA environment. Obtain the checkpoint from [MatterSim](https://github.com/microsoft/mattersim) subject to its source terms.

From the extracted model archive, place the original checkpoint at `checkpoints/ms5M.pth` and follow its README. For example, the command below constructs the symmetry-constrained structure, relaxes it, evaluates finite displacements and samples 32 opposite displacement pairs.

```bash
python src/make_probe.py Ca Na 300 --output fresh
python src/predict.py --probe fresh/CaNap300_5M/query.npz --output prediction_fresh
```

The saved `query.npz` in the archive is an independent probe. Different samples may change soft-mode estimates. The cached CPU demonstration and the simulation workflow deliberately use separate inputs.
