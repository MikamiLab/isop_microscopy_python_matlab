# Image-scanning light-sheet microscopy for high-speed volumetric imaging of complex biological dynamics


The figure and movie references in this index follow the revised manuscript
and Supplementary Information (revision 1, December 2026). Historical script
filenames are retained. The [publication reference map](PUBLICATION_REFERENCE_MAP.md)
records the previous and current numbering, including the newly added
Supplementary Movies 6 and 7.

[Notebook Python versions](NOTEBOOK_VERSIONS.tsv) are taken from saved notebook metadata. These identify notebook environments only. For acquisition software, use the hardware-specific configuration described in Methods.

## Source data and additions for revision 1

| Current manuscript item | Data, code, and instructions |
| --- | --- |
| Fig. 2d and Supplementary Fig. 7 (Worm 1) | [TDE-RICA workflow](Spin/README.md) and [seven motifs and amplitudes](Spin/results/README.md) |
| Fig. 2g | [Plot the final speeds and tracking error rates](Other_Codes/Local_velocity_ErrorRate.ipynb) |
| Supplementary Fig. 3c: neuronal-activity and behavioral-state time series for Worms 2–4; Supplementary Fig. 3d: correlation maps | [Worms 2–4 notebook and source data](Other_Codes/SuppFig3c_3d_Worm2to4_README.md) |
| Supplementary Fig. 10d–f: six muscle fibers from three tardigrades, including the Fig. 3c fiber | [Tardigrade source data, identifier mapping, and reproduction code](tardigrade_supplementary/README.md) |
| Supplementary Movies 6 and 7: Tardigrades 2 and 3 | [Brightfield/fluorescence synchronization and export tool](Video/SyncStudio/README.md) |
| Supplementary Fig. 12 and Movie 10: computationally efficient tracking evaluated offline | [Tracking notebook usage and input notes](realtime_tracking/README.md) |
| 3DeeCellTracker modules used for the neuronal analyses | [Local module overview and input conventions](stardist_notebook/CellTracker/README.md) |

The Worms 2–4 and tardigrade packages contain the processed numerical data
and code needed to regenerate their plots. The movie synchronization tool
includes a synthetic demonstration; its README distinguishes the tool from
the recording-specific projects and frame maps required to reproduce the
final submitted movies. Source-data worksheet names retained in provenance
records may predate the current manuscript numbering.

---

# Repository Contents

---

## Velocity Analysis

- **[velocity_profile/velocity_timetrace_spin.ipynb](velocity_profile/velocity_timetrace_spin.ipynb)**  
  - For *Spinning-Disk Confocal Microscope*.  
  - Calculate velocity profile from tracking stage log file.  
  - Used in: *Supplementary Fig. 8a and 8b*

- **[velocity_profile/velocity_timetrace_tardigrade.ipynb](velocity_profile/velocity_timetrace_tardigrade.ipynb)**  
  - For *ISOP Microscope*.  
  - Calculate velocity profile from tracking stage log file.  
  - Used in: *Supplementary Fig. 9*

- **[velocity_profile/velocity_timetrace_chlamydomonas.ipynb](velocity_profile/velocity_timetrace_chlamydomonas.ipynb)**  
  - For *ISOP Microscope*.  
  - Calculate velocity profile.  
  - Used in: *Fig. 4b and 4c*

- **[velocity_profile/velocity_timetrace_celegans.ipynb](velocity_profile/velocity_timetrace_celegans.ipynb)**  
  - For *ISOP Microscope*.  
  - Calculate velocity profile from tracking stage log file.  
  - Used in: *Supplementary Fig. 5*

---

## Stage Tracking Control

- **[tracking_stage/main10.py](tracking_stage/main10.py)**  
  - Main code to control automated stage tracking system.

- **[tracking_stage/app_module.py](tracking_stage/app_module.py)**  
  - Functions for `main10.py`.

---

## HDF5 Data Conversion and Visualization

- **[HDF5/Transform_binary_to_hdf5.ipynb](HDF5/Transform_binary_to_hdf5.ipynb)**  
  - Read custom binary microscopy data and transform into HDF5 format (metadata + compression).  
  - Used in: *Fig. 2a, 3a, 3b, 3d, 4a, and 4d; Supplementary Fig. 3a; Supplementary Movies 2–5*

- **[HDF5/binary2hdf5.py](HDF5/binary2hdf5.py)**  
  - Functions to convert single binary microscopy files into HDF5 and read volumes at specific time points.  
  - Used in: *Fig. 2a, 3a, 3b, 3d, 4a, and 4d; Supplementary Fig. 3a; Supplementary Movies 2–5*

- **[HDF5/Transform_HDF5_to_tiff.ipynb](HDF5/Transform_HDF5_to_tiff.ipynb)**  
  - Convert HDF5 file into TIFF file.  
  - Used in: *Fig. 2a, 3a, 3b, 3d, 4a, and 4d; Supplementary Fig. 3a; Supplementary Movies 2–5*

- **[HDF5/Transform_tiff_to_hdf5.ipynb](HDF5/Transform_tiff_to_hdf5.ipynb)**  
  - Convert TIFF file into HDF5 file.  
  - Used in: *Supplementary Fig. 8*

- **[HDF5/making_orthogonal_view_fluoimages_labelimages.ipynb](HDF5/making_orthogonal_view_fluoimages_labelimages.ipynb)**  
  - Create orthogonal view images combining fluorescence and label images.  
  - Used in: *Fig. 2a, 2b, 3a, 3b and 3d; Supplementary Fig. 3a and 3b; Supplementary Movies 2–5*

---

## Tracking & Signal Analysis

- **[Chlamydomonas_3DU16/3DU16_v3.py](Chlamydomonas_3DU16/3DU16_v3.py)**  
  - Tracking algorithms for Chlamydomonas data.  
  - Create trajectory images.  
  - Used in: *Fig. 4a; Supplementary Fig. 11*

- **[stardist_notebook/Extract_calcium_signal-v3-allbrightness.ipynb](stardist_notebook/Extract_calcium_signal-v3-allbrightness.ipynb)**  
  - Extract brightness values from ROIs.  
  - Used in: *Fig. 2c and 3c; Supplementary Fig. 3c and 6b*

- **[stardist_notebook/Calculate_label_movement.ipynb](stardist_notebook/Calculate_label_movement.ipynb)**  
  - Calculate 3D movement distance of ROIs.  
  - Used in: *Fig. 2g*

- **[stardist_notebook/Calculate_cell_movement_tardigrade.ipynb](stardist_notebook/Calculate_cell_movement_tardigrade.ipynb)**  
  - Calculate 3D distance between two ROIs.  
  - Used in: *Fig. 3c*

---

## Posture & Behavior Analysis

See [the study-specific TDE-RICA workflow](Spin/README.md) for dependencies, required brightfield input, excluded frames and output interpretation. Use [Spin/test20240711_posture.m](Spin/test20240711_posture.m) for the seven-component analysis (Fig. 2d and Supplementary Fig. 7).

- **[Spin/test20240710_skeletonize2.m](Spin/test20240710_skeletonize2.m)**  
  - Extract worm centerline (posture) from brightfield images.  
  - Used in: *Fig. 2d; Supplementary Fig. 7a, 7b, 7c, and 7d*

- **[Spin/test20240711_posture_combination.m](Spin/test20240711_posture_combination.m)**  
  - Compatibility wrapper for the study-specific posture function above.  
  - Used in: *Fig. 2d; Supplementary Fig. 7a, 7b, and 7d*

---

## Computationally efficient cell tracking

- **[realtime_tracking/realtime_celltracking_v1.ipynb](realtime_tracking/realtime_celltracking_v1.ipynb)**  
  - Evaluate a computationally efficient cell-tracking algorithm offline on prerecorded images. See [usage and input notes](realtime_tracking/README.md).
  - Used in: *Supplementary Fig. 12; Supplementary Movie 10*.

- **[realtime_tracking/util](realtime_tracking/util)**  
  - Include functions for `realtime_celltracking_v1.ipynb`.

---

## Processing Supplementary Movies

- **[Video/3Dimage_bleach_correct_v2.ipynb](Video/3Dimage_bleach_correct_v2.ipynb)**  
  - Apply bleach correction to images.  
  - Used in: *Supplementary Movie 2-4*

- **[Video/Boundaries_Frames_ScaleBar_MP4.ipynb](Video/Boundaries_Frames_ScaleBar_MP4.ipynb)**  
  - Generate orthogonal-view worm videos with boundaries, scale bar, and padding.  
  - Used in: *Supplementary Movie 2 and 3*

- **[Video/Merge_FL_BL_newTimestamp_v2.ipynb](Video/Merge_FL_BL_newTimestamp_v2.ipynb)**  
  - Merge fluorescence and brightfield videos, align timestamps, and add scale bar.  
  - Used in: *Supplementary Movie 2*

- **[Video/Worm2-4_merge.ipynb](Video/Worm2-4_merge.ipynb)**  
  - Integrate Worm2–4 videos with scale bars.  
  - Used in: *Supplementary Movie 3*

- **[Video/Video4_maker.ipynb](Video/Video4_maker.ipynb)**  
  - Integrate ISOP (worm1) and spinning-disk confocal microscopy videos, and add scale bars.  
  - Used in: *Supplementary Movie 4*

- **[Video/video5_new_layout_centered.ipynb](Video/video5_new_layout_centered.ipynb)**  
  - Merge fluorescence and brightfield videos, align timestamps, and add scale bar.
  - Used in: *Supplementary Movie 5*

- **[Video/movie8.ipynb](Video/movie8.ipynb)**  
  - Process and output annotated movie.  
  - Used in: *Supplementary Movie 10*. The historical filename `movie8.ipynb` is retained.

---

## Other Analyses

- **[Other_Codes/Behavior5_Neuorn_plot.ipynb](Other_Codes/Behavior5_Neuorn_plot.ipynb)**  
  - Visualize waveform patterns of Behavior5 and neural signals (Vector format image output).  
  - Used in: *Fig. 2d*

- **[Other_Codes/Behavior5_waveform.ipynb](Other_Codes/Behavior5_waveform.ipynb)**  
  - Visualize waveform patterns of Behavior5 and neural signals.  
  - Used in: *Fig. 2d; Supplementary Fig. 7c and 7d*

- **[Other_Codes/Motif#5_timeseries_head_bends_marker.ipynb](Other_Codes/Motif%235_timeseries_head_bends_marker.ipynb)**  
  - Plot neural motifs aligned with head-bend markers.  
  - Used in: *Supplementary Fig. 7c and 7d*

- **[Other_Codes/CorrelationMatrixSheet.ipynb](Other_Codes/CorrelationMatrixSheet.ipynb)**  
  - Visualize correlation matrices between neural activity and behavior.  
  - Used in: *Supplementary Fig. 6a*

- **[Other_Codes/Local_velocity_ErrorRate.ipynb](Other_Codes/Local_velocity_ErrorRate.ipynb)**  
  - Plot the 34 final speed values and their paired error rates at 5 and 50 volumes/s. The notebook uses the plotted values from the source data. It does not estimate speed from images.<br>
  - Used in: *Fig. 2g*

- **[Other_Codes/tardigrade_3D_distance_mCherry_GCaMP6s_Ratio.ipynb](Other_Codes/tardigrade_3D_distance_mCherry_GCaMP6s_Ratio.ipynb)**  
  - Correlate fluorescence ratio signals with 3D cellular distances.  
  - Visualize time-series.  
  - Used in: *Fig. 3c*

- **[Other_Codes/ColorBar_BehaviorType.ipynb](Other_Codes/ColorBar_BehaviorType.ipynb)**  
  - Plot behavioral time series with fixed color bar.  
  - Used in: *Fig. 2c; Supplementary Fig. 3c and 6b*

- **[Other_Codes/signal_plots_v2.ipynb](Other_Codes/signal_plots_v2.ipynb)**  
  - Create heatmaps of ratio signals.  
  - Used in: *Fig. 2c; Supplementary Fig. 3c and 6b*
 
- **[Other_Codes/SGfilter-PhothobleachCorrection_v2.ipynb](Other_Codes/SGfilter-PhothobleachCorrection_v2.ipynb)**  
  - Perform Savitzky–Golay filtering and double-exponential photobleaching correction on tdTomato and GCaMP6f fluorescence signals, while preserving original NaN gaps by temporarily interpolating them and then restoring the missing values after processing.  
  - Used in: *Fig. 2c; Supplementary Fig. 3c and 6b*
