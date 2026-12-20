# Computationally efficient cell tracking

[`realtime_celltracking_v1.ipynb`](realtime_celltracking_v1.ipynb) and
[`util/`](util/) contain the reconstruction, detection, tracking, and profiling
code associated with **Supplementary Fig. 12 and Supplementary Movie 10**
in the revised manuscript. The demonstration was evaluated **offline on
prerecorded C. elegans images**. The folder name describes the intended
computational use; the reported experiment is not a closed-loop acquisition
or feedback-control demonstration.

## Entry point and workflow

Open the notebook with `realtime_tracking/` as the working directory so the
local `util` imports resolve. The notebook is a research workflow with
recording-specific paths and settings, including several alternative export
and diagnostic sections. Review the selected sections and update paths before
execution; running every cell unchanged is not a portable demonstration.

1. Set `folder` to the recording directory. Update the later output,
   HDF5, and diagnostic-log paths if those optional sections are needed.
2. Prepare the recording's binary data and crop parameters. The notebook
   contains `divide_csv`, frame extraction, and volume reconstruction helpers.
3. Confirm the expected intermediate image directories, volume indexing,
   start volume, and analysis length before running the tracking cells.
4. Run the selected tracking/profiling section. Parameters include tracking
   ROI sizes, detection thresholds, the number of cells, GPU use, and output
   switches.
5. Inspect the saved tracking coordinates and per-stage timing logs. The
   later cells provide coordinate transformation, visualization, and
   diagnostic comparisons.

## Inputs and outputs

| Item | Role in the notebook |
| --- | --- |
| `img-ch1.bin` (and channel 2 data for relevant optional steps) | Custom binary microscope frames for reconstruction |
| `cropparameters.csv` | Crop parameters before channel separation |
| `cropparameter_ch1.csv` | Channel 1 parameters used by `Cutting` |
| `imgs/raw images/raw_image_t*.tiff` | Raw frame stacks expected by the tracking sections |
| `imgs/reconst volumes/ch1/volume_t*.tiff` and related affine-volume directories | Intermediate volumes used by selected visualization/diagnostic sections |
| `timestamp-ch1.csv` | Recording timestamps used by the final diagnostic comparison |
| `log/<date>/<run>/` | Tracking coordinates, timing profiles, parameters, and optional annotated movies |

The reconstruction helpers and the tracking sections contain different
historical intermediate-path conventions. Point them to the same intended
recording and intermediate files. The acquisition binaries, crop metadata,
and manuscript-specific run logs are not supplied in this code directory.

## Environment and compiled extension

The notebook and imported utilities use Python with NumPy, pandas, SciPy,
scikit-image, Matplotlib, tifffile, OpenCV, PyTorch, CuPy/CUDA, Cython,
setuptools, tqdm, napari, and Jupyter/IPython; optional HDF5 sections also use
h5py. Tkinter is used for file selection. This list records imports, not a
validated dependency lockfile. Use mutually compatible versions, particularly
for Python, CUDA, CuPy, and PyTorch.

The checked-in Windows `.pyd` files are tied to the Python ABI and platform
in their names. Rebuild the extension for a different environment using the
provided source and setup script:

```powershell
cd realtime_tracking\util
python utils_crop_cython_setup.py build_ext --inplace
cd ..
```

This requires Cython, NumPy, setuptools, and a C compiler compatible with the
selected Python environment. The generated module must remain importable as
`util.utils_crop_cython_v2`.

GPU imports occur at module load time even when individual operations expose
CPU switches. A CPU setting alone does not make the unmodified notebook
independent of its GPU packages. No dependency versions or acquisition paths
are inferred from the manuscript timing results.

## Relation to the other tracking code

The comprehensive offline neuronal-activity analyses use the
[`stardist_notebook/CellTracker`](../stardist_notebook/CellTracker/README.md)
modules. They are a separate workflow from this computational-feasibility
demonstration. Historical references to Extended Data Fig. 8 or
Supplementary Movie 8 now refer to Supplementary Fig. 12 and Movie 10.
