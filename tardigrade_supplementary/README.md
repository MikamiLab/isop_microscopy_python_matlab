# Tardigrade muscle dynamics — Supplementary Fig. 10

Time-series reproduction for panels d–f of the ISOP microscopy study, following the numbering and labels in Supplementary Information v24. The figure contains six muscle fibers in three *Hypsibius exemplaris* individuals. Tardigrade 1 L-4 is the measurement also shown in Fig. 3c. The remaining five fibers provide the additional time series.

## Fiber identifiers

The two fibers in T3 are putatively assigned to the right third leg. Inner and outer indicate their relative spatial positions in the overlaid bright-field and fluorescence images. No specific muscle cell identity is inferred. The revised labels leave all measurements and ROI assignments unchanged.

Use the `muscle_id` field to join both measurement tables to [manifest.csv](manifest.csv). These stable machine identifiers retain `Leg4-L`, `Leg4-R` and `Leg3-R`. The manifest's `display_leg` and `muscle_label` fields give the current publication labels, using L-4, R-4 and R-3. Plot titles use `muscle_label`. The manifest also links each fiber to its current figure panel and historical source cells.

[identifier_history.csv](identifier_history.csv) preserves the original identifier and label mappings from the two earlier releases. Its `new_muscle_id` is the stable current identifier, and its `new_label` records the previous release's label. The added `current_display_label` and `current_figure_panel` fields record the labels and numbering used here. Map the two T3 assignments directly from their original keys in one pass. All four T1 and T2 identifiers from the minimal release remain unchanged.

| Original T3 label | Stable current `muscle_id` | Current publication label |
|---|---|---|
| Leg3-R, 1st segment | `T3_Leg3-R_inner_seg1` | R-3 (inner), 1st segment |
| Leg2-R, 1st segment | `T3_Leg3-R_outer_seg1` | R-3 (outer), 1st segment |

## Run

Use a separate Python 3.12 environment. In this directory, run the following commands.

```sh
python -m pip install -r requirements.txt
python verify_files.py
python reproduce_suppfig.py
```

The script validates the data and writes `output/correlations.csv` and `output/SuppFig10d_f_timeseries.pdf`, `.svg` and `.png`. The same functions can be run interactively using `tardigrade_supplementary.ipynb` (open the notebook from this directory). To validate without writing figures:

```sh
python reproduce_suppfig.py --validate-only
```

## Data

- `data/muscle_timeseries.csv`: 3,730 rows, one row per volume per fiber (3,065 rows for the five other fibers and 665 for the reused Fig. 3c fiber). Fields: muscle identifier, zero-based reconstructed volume index, elapsed time (s), muscle length (µm), mean mCherry and GCaMP6s fluorescence intensities (a.u.), and GCaMP6s/mCherry ratio. Fluorescence intensities are **already offset-corrected**; do not subtract 100 again. The ratio for the Fig. 3c fiber is recalculated from its existing channel means, rather than using the rounded ratio in the Fig. 3c sheet.
- `data/endpoint_measurements.csv`: for the five other fibers only, geometric centroid coordinates of both manually annotated endpoint ROIs (native reconstructed array order z,y,x; units: voxels) and the extracted distal mean intensities before offset subtraction. These measurements allow independent verification of the endpoint separation and ratio. The T2 L-4 intermediate CSV had rounded numeric precision; the maximum length reconstruction difference is <2e-6 µm. The plotted length values are preserved in the time-series table.
- `data/T2_camera_ch1_timestamps.txt` and `data/T3_camera_ch1_timestamps.txt`: original camera timestamp logs for Tardigrades 2 and 3. The conversion used to produce the plotted times skips the first six metadata values, uses the first timestamp in each successive group of 15 camera frames, subtracts the first timestamp, and converts µs to s. The original Fig. 3c elapsed times are retained for both T1 fibers. The timestamp conversion matches the plotted data; confirm the camera/reconstruction specification if reusing this rule for other recordings.
- `analysis_settings.json`: stable muscle identities, current display labels and panel assignments, historical source workbook, expected row counts and correlations, voxel size, offset, timestamp conversion settings, and display ranges.

For the five other fibers, length is the Euclidean distance between geometric centroids (0.4095 µm isotropic voxel spacing). The ratio is the offset-corrected distal mean GCaMP6s intensity divided by the offset-corrected distal mean mCherry intensity. No additional clipping, baseline normalization or temporal smoothing is applied in this reproduction. Pearson's r is calculated at zero lag for each fiber over its entire displayed record, as a descriptive measure. Time points and fibers from the same animal are not independent biological replicates.

The worksheet names and cell ranges in the manifest refer to the supplied source workbook `ISOP_Supplementary Data_v11(CommunBiol).xlsx`. Its worksheet for the additional fibers is named `Supplementary Fig. 11d-f`, reflecting the earlier numbering. That historical worksheet name is retained in `source_sheet`; `panel` identifies the current Supplementary Fig. 10d–f. The reused T1 L-4 source remains `Fig. 3c`. The five additional time series agree numerically with those source cells throughout; the reused Fig. 3c ratio is recalculated as noted above. A later renumbered workbook may use a different worksheet name.

This package reproduces the numerical traces and descriptive correlations from the supplied measurement tables. The original PowerPoint typography and projection images (a–c) are outside its scope. Full reconstructed 3D images and voxel-level ROI masks are not included, and the extraction of fluorescence from those images cannot be rerun from this folder alone. The timestamp logs verify the fluorescence time axes. Bright-field frames and their alignment records are not included, so this package alone cannot reproduce Supplementary Movies 6 and 7 or independently verify bright-field/fluorescence synchronization.


## Panels and expected results

| Panel | Animal | Fiber | muscle_id | Volumes | Pearson’s r |
|---|---|---|---|---:|---:|
| 10d | T1 | L-4, 1st segment | `T1_Leg4-L_seg1` | 665 | -0.718 |
| 10d | T1 | R-4, 2nd segment | `T1_Leg4-R_seg2` | 665 | +0.301 |
| 10e | T2 | L-4, 1st segment | `T2_Leg4-L_seg1` | 600 | -0.377 |
| 10e | T2 | R-4, 1st segment | `T2_Leg4-R_seg1` | 600 | -0.477 |
| 10f | T3 | R-3 (inner), 1st segment | `T3_Leg3-R_inner_seg1` | 600 | -0.635 |
| 10f | T3 | R-3 (outer), 1st segment | `T3_Leg3-R_outer_seg1` | 600 | -0.696 |

The plot titles use the same fiber labels as the manifest. The SHA-256 hashes in `MANIFEST_SHA256.txt` cover all distributed files except the hash list itself. Run `python verify_files.py` on a fresh copy to check file integrity before analysis. Relative to the preceding Fig. 11 package, all files in `data/` retain exactly the same bytes. Changes in this revision concern figure numbering, publication labels, their recorded history, and the code and documentation that display them.
