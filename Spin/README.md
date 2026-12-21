# Worm head posture and TDE-RICA

Y. Toyoshima provided the study-specific MATLAB functions for Worm 1 (Fig. 2d and Supplementary Fig. 7). They use MATLAB `rica` and local delay-embedding functions. No separate TDE-RICA checkout is required.

## Use the original results

[Worm1_TDE_RICA.mat](results/Worm1_TDE_RICA.mat) contains the seven normalized motifs and their aligned amplitude traces. See [array definitions and MATLAB examples](results/README.md) to inspect the results without refitting. The fitted model object and random state are not included.

## Refit from the brightfield stack

The analysis input for recording 20240508-185610 is `rec matching10fps_8bit.tif` (640 × 480 pixels, 1,999 grayscale frames, nominally 10 Hz). Use this time-matched stack rather than passing an AVI or fluorescence HDF5 file directly to the function. The stack is separate from this code archive.

TIFF SHA-256: `a4f35c9cfad0cd8786c6929c85372207ed426ba7666d4f364e38e1eac0435f83`.

Use MATLAB (R2023b is listed in the study reporting summary), Image Processing Toolbox, Statistics and Machine Learning Toolbox and Signal Processing Toolbox.

## Run

Add the absolute path to Spin to the MATLAB path. Set the current folder to a fresh writable directory containing the matched recording named exactly `rec matching10fps_8bit.tif`. Keep enough space for five diagnostic stacks and two MAT files. Repeating a run can overwrite outputs.

```matlab
addpath('C:/work/isop_microscopy_python_matlab/Spin')
cd('D:/data/recording')
test20240710_skeletonize2
test20240711_posture
```

1. The skeletonization function reads the TIFF in the current directory, filters and thresholds the stack, extracts and smooths the centerline, and writes `rec matching10fps_8bit_skeletonize.mat`. The personal absolute input path was replaced with a current-folder path.
2. The posture function loads that MAT file, samples 100 points, centers the 99 segment angles per frame, and builds overlapping eight-frame windows (0.1 s sampling interval). It fits seven components with rica, displays diagnostic figures and saves `test20240711_posture.mat`. Inspect `icaWorm2` and `ampIca2Nan` for the normalized motifs and aligned amplitudes. The historical entry point `test20240711_posture_combination` delegates to this function. Use only one entry point.
3. The original frameError mask and manual behavioral intervals refer to this recording and index through frame 1999. Adapt both before using a different recording. Frame 1902 occurs in both forward and backward lists in the supplied code. The forward overlay is commented out. The fitting code does not fix the random seed. Compare motif shapes, signs and ordering before assigning a component number to a new fit. The scripts do not reproduce the final figure layout.

The supplied posture function enables diagnostic plots that were commented out in the previous repository version. The numerical steps are retained. The wrapper changes the historical output basename to the one above.
