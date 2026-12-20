# Revised Supplementary Fig. 3c–d (Worms 2–4)

The minimum reproducible code set for the Communications Biology ISOP microscopy revision.

## Current figure numbering

The current Supplementary Information assigns neuronal-activity and behavior time series to **Supplementary Fig. 3c** and pairwise correlation matrices to **Supplementary Fig. 3d**. Panels 3a (maximum-intensity projections) and 3b (cell detection) are outside this notebook's scope.

| Content | Current figure | Earlier aggregate source-data workbook sheet |
| --- | --- | --- |
| Reordered activity and behavior of Worms 2–4 | Supplementary Fig. 3c | `Supplementary Fig. 3b` |
| Correlation matrices of Worms 2–4 | Supplementary Fig. 3d | `Supplementary Fig. 3c` |

The earlier sheet names refer to the supplied `ISOP_Supplementary Data_v11(CommunBiol).xlsx` snapshot. The separate `SuppFig3c_3d_SourceData_v2.xlsx` workbook and the notebook/output filenames already use 3c/3d. This mapping records a numbering change; it does not change neuronal identities or numerical data.

## Contents

- `SuppFig3c_3d_Worm2to4.ipynb` — **only notebook needed** to recompute zero-lag Pearson correlations, sort neurons, assign new display IDs, and generate Fig. 3c/3d panels.
- `SuppFig3c_3d_Worm2to4_data/Worm2.csv` — processed neuronal activity and behavioral states, with **original** neuron IDs.
- `SuppFig3c_3d_Worm2to4_data/Worm3.csv` — as above.
- `SuppFig3c_3d_Worm2to4_data/Worm4.csv` — as above.
- `SuppFig3c_3d_Worm2to4_data/correlation_palette.csv` — approximate red–white–blue correlation palette sampled from the submitted figure's PDF. This palette affects **display only**, not the correlation values.
- `SuppFig3c_3d_Worm2to4_manifest.json` — figure mapping, input-data checksums, missing-value counts, analysis choices, and checksums of the notebook and this README.

## Install and reproduce

Requirements: Python 3.9+ with `numpy`, `pandas`, `matplotlib`, `jupyter` (or `jupyterlab`). For example:

```bash
python -m pip install numpy pandas matplotlib jupyterlab
jupyter lab Other_Codes/SuppFig3c_3d_Worm2to4.ipynb
```

In Jupyter select **Restart Kernel and Run All Cells**. The notebook can also be run when the current directory is the repository root. Output is generated in `Other_Codes/SuppFig3c_3d_Worm2to4_output/` and can be ignored in Git. It includes:

- `SuppFig3c_Worm2to4_reordered.{png,pdf,svg}`
- `SuppFig3d_Worm2to4_Pearson_r.{png,pdf,svg}`
- `SuppFig3c_Worm[2-4]_reordered_activity.csv`
- `SuppFig3d_Worm[2-4]_Pearson_r.csv`
- `SuppFig3_new_to_original_neuron_ID.csv`

These outputs should be compared to the PowerPoint-composed final Supplementary Fig. 3 and the corresponding deposited Source Data. The notebook does not reproduce PowerPoint text/layout modifications.

## Exact analysis choices

- Input: **previously processed** neuronal activity (no additional background, bleaching or smoothing correction in this notebook) and original behavior codes `0=Coiling`, `1=Forward`, `2=Backward`, `3=Pause` (original files once called code 3 `Pose`).
- Behavioral indicator: 1 if the behavioral state is present and 0 otherwise (for each behavior separately).
- Coefficients: **Pearson r at zero lag**. For each pair, remove time points with missing values in either variable; undefined correlations are retained as NaN, never replaced with zero.
- Priority selection: `abs(r)>0.3` (strictly greater), including positive and negative correlations.
- Reordering: use exclusive behavior overlap groups in **F, B, P, C priority order**; within each group, sort by descending maximum `abs(r)`; unselected neurons retain original order.
- The row order is shared by Fig. 3c and both axes of Fig. 3d. Display neurons are renumbered `Neuron1...` **after** sorting. A CSV mapping preserves original IDs; do not treat the new numbers as anatomical identities or as labels in unmodified segmentation files.
- Worm3 had no Coiling events: **do not display C** in either Fig. 3c or Fig. 3d.
- Color in Fig. 3c follows the four-anchor LUT used by `Other_Codes/signal_plots_v2.ipynb`; the behavior colors follow `Other_Codes/ColorBar_BehaviorType.ipynb` (green/amber/blue/purple). The Fig. 3d correlation LUT is approximate, based on the submitted PDF; the original code used for plotting the correlation color scale was not identified. Exact RGB correspondence to the submitted PDF is not claimed.
- Numerical correlation matrices have not been limited to the plotted color scale (`-0.6` to `+0.6`).

## Missing data and effective sample counts

Each input record has 1,000 time points. The 18 missing neuronal-activity values in the supplied CSV files are preserved. The effective sample count for a Pearson coefficient is the number of time points at which both variables are finite, so it can be lower than the record length.

| Individual | Neurons | Record length | Missing activity values | Effective n for finite, off-diagonal correlations |
| --- | ---: | ---: | ---: | ---: |
| Worm 2 | 40 | 1,000 | 0 | 1,000 |
| Worm 3 | 52 | 1,000 | 2 | 998–1,000 |
| Worm 4 | 72 | 1,000 | 16 | 991–1,000 |

The effective-n ranges cover neuron–neuron and neuron–behavior pairs in the displayed matrices. All behavior codes are present at all recorded time points; Worm 3 never exhibits Coiling, so that constant indicator is omitted from the displayed matrix. The new-to-original neuron-ID mapping retains the connection between the sorted figure labels and the input CSV columns.

## Data provenance

The four input CSV files are byte-for-byte copies of those in `ISOP_SuppFig3_GitHub_minimal.zip`. No activity values, time stamps, missing values, original neuron IDs, behavior codes, or palette values have been altered in this update. Checksums are recorded in `SuppFig3c_3d_Worm2to4_manifest.json`. The source-data workbooks are reference materials and are not required to run the notebook.

All notebook code cells were executed sequentially with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, and Matplotlib 3.10.8. The three generated correlation matrices match `SuppFig3c_3d_SourceData_v2.xlsx` to floating-point precision (maximum absolute difference, 3.34 × 10⁻¹⁶), and all 164 new-to-original neuron-ID assignments match exactly. The original Worm 2 CSV has a pre-existing activity-value difference of up to 2.0 × 10⁻⁷ from that workbook; the supplied CSV is preserved. Worm 3 and Worm 4 activity values agree to floating-point precision. Final PowerPoint composition and the approximate correlation palette remain separate from numerical reproduction.

## Relation to the initial-submission repository

Copy the supplied `Other_Codes/` contents into the existing repository's `Other_Codes/` directory, preserving the filenames, alongside the original Jupyter analyses:

- `Other_Codes/signal_plots_v2.ipynb` — activity-heatmap colors
- `Other_Codes/ColorBar_BehaviorType.ipynb` — behavior-state colors
- `Other_Codes/CorrelationMatrixSheet.ipynb` — original correlation calculation approach (not its display palette)

This repository addition reproduces revised Supplementary Fig. 3c/d from the supplied processed time series. Older notebooks remain available for their original analyses.
