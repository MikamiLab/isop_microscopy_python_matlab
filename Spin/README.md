# Worm head posture and TDE-RICA

These are Y. Toyoshima’s study-specific MATLAB functions for Fig. 2d and Supplementary Fig. 7. The upstream [TDE-RICA project](https://github.com/YuToyoshima/TDE-RICA) describes the general method. The implementation here uses MATLAB rica and local delay-embedding functions.

## Recording and environment

Use MATLAB (R2023b is listed in the study reporting summary), Image Processing Toolbox, Statistics and Machine Learning Toolbox and Signal Processing Toolbox. The functions read a multipage, 8-bit grayscale brightfield TIFF sampled at 10 Hz. They do not read fluorescence HDF5 files. The original example refers to recording 20240508-185610tdTomato-10mW-1. The input, fitted model and original random state are not bundled here.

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
