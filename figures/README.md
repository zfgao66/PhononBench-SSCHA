# Main-text figures

Run `python scripts/reproduce_figures.py --out outputs/figures` in the repository root to create the three figures as PDFs and PNGs. The script uses the [benchmark index](../benchmark/index.csv) and the bundled [figure inputs](../data/figures).

## Figure 1. Which candidates does harmonic screening discard?

![For LaH10 three negative harmonic frequencies become positive. In the external Γ set 47 of 133 structures passing the SSCHA screen had a negative harmonic mode below the threshold.](fig1-hydrides.png)

The [LaH₁₀ data](../data/figures/LaH10_163GPa.csv) are representative Γ, X and L sectors of the 88-atom 1M calculation at 163 GPa. They use the ordinary SSCHA product. The full sector table is `repro/binary_transfer.csv` in `SSCHA-binary-validation.zip`, with ID `La10Hp163_1M` and indices 0, 1 and 4.

Panel (b) counts 191 of 207 external Γ tasks with a converged 5M result at 300 GPa. [Rows](fig1-counts.csv) are the two harmonic outcomes, reject then pass. Columns give the corresponding SSCHA outcomes using independent products of cubic force estimates. Of the 133 structures that pass the latter test, 47 had failed the harmonic screen. All 16 tasks without a converged label failed the harmonic test. The proportion concerns Γ in this structure family. It cannot quantify missed superconductors.

## Figure 2. Spectrum prediction and two examples at 300 GPa

![Per-task mean absolute errors for all 191 external Γ records and 99 converged paths. In CaNa2H24 and NaSc2H24, the model and the SSCHA reference both remove the negative branch.](fig2-dispersion.png)

Each marker represents one task. The 99 path references come from 168 harmonic rejections, and 92 structures also appear in the Γ comparison. The [CaNa₂H₂₄](../data/figures/CaNap300_5M.npz) and [NaSc₂H₂₄](../data/figures/NaScp300_5M.npz) arrays copy `q`, `harm` and `mixed` from `prediction/path/` and `cross` from `targets/path/` in `PhononBench-SSCHA.zip`. The [plotted frequencies](fig2-dispersion.csv) follow the lowest branch on the first seven connected segments, Γ–M–K–Γ–A–L–H–A. Repeated vertices are merged. Figures show the acoustic modes at Γ. Screening excludes its three rigid translations and uses all nine segments.

## Figure 3. Frozen K mode of KYH₁₉ at 300 GPa

![Double well along one real component of the K mode and signed lowest frequency on the basal-plane path.](fig3-KYH19.png)

The [energy profile](../data/figures/KYH19_energy.csv), [path](../data/figures/KYH19_path.csv) and [commensurate K results](../data/figures/KYH19_K.csv) come from `evidence/N02011/` in `Material-catalog.zip`. Panel (a) converts the archived energies from meV per atom to meV per 63-atom cell. One in three direct points is plotted. Panel (b) shows the first 97 path samples with acoustic endpoints at Γ. The red and dark points at K are the direct harmonic and SSCHA results of the 63-atom cell. The lines interpolate the smaller reciprocal grid.

Panel (c) uses [projected curvatures](../data/figures/KYH19_width.csv) for the same hydrogen doublet. The bars give 95% intervals over eight blocks of paired displacements. The static value is deterministic. The symbol K denotes the two soft polarizations. Each comparison uses a separate restriction on the displacements. Their effects need not add, and the mean potential curvature differs from the free-energy Hessian.

## Supplemental control

The [LaSc₂H₂₄ classifications](../data/figures/LaSc2H24_literature.csv) are qualitative signs read from Fig. S4 in [He et al., PNAS 121, e2401840121 (2024)](https://doi.org/10.1073/pnas.2401840121). The comparison uses the pressures reported by that study.

The [archived spectra](../data/figures/LaScp200_5M.npz) are the file `data/grid/LaScp200_5M_D2_T0_c0_s5101_full/path_5M.npz` in `Benchmark-support.zip`. The supplemental control uses the lowest branch from `harm`, `centpred` and `centcross`, with acoustic modes retained. Both corrected curves use block centering. This 200 GPa control is separate from the 300 GPa prediction examples.
