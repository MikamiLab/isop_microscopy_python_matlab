# CellTracker modules in the ISOP analysis repository

This directory contains the local CellTracker modules used by the neuronal
image-analysis workflows. The upstream project is
[3DeeCellTracker](https://github.com/WenChentao/3DeeCellTracker).
Keep the local modules together when reproducing the analyses; replacing
individual modules with another upstream version can change their interfaces
and behavior.

This directory supports the comprehensive neuronal analyses. The separate
computationally efficient algorithm evaluated offline for Supplementary
Fig. 12 and Movie 10 is documented under
[`realtime_tracking/`](../../realtime_tracking/README.md).

## Module overview

| Module | Function |
| --- | --- |
| `stardistwrapper.py`, `stardist3dcustom.py` | Image loading, 3D StarDist configuration, segmentation, and prediction export |
| `ffn.py`, `trackerlite.py` | Feedforward-network and lightweight tracking routines |
| `tracker.py`, `track.py`, `unet3d.py` | Tracking and segmentation components used by the research workflows |
| `coord_image_transformer.py`, `analyses.py` | Coordinate/image transformations and analysis helpers |
| `preprocess.py`, `watershed.py`, `synthesize.py` | Preprocessing, segmentation, and training-data support |

Notebook examples and historical workflows are in the parent directory and
`../old_notebook/`. The signal-extraction notebooks in the parent directory
consume image/label data from the tracking workflow; their filenames are not
a substitute for the required trained models and recording-specific inputs.

## Input conventions visible in the local wrapper

`stardistwrapper.load_2d_slices_at_time` accepts a TIFF filename pattern or a
dictionary specifying an HDF5 input. For example, from a Python working
directory where `CellTracker` is importable:

```python
from CellTracker.stardistwrapper import load_2d_slices_at_time

images_path = {
    "h5_file": "path/to/recording.h5",
    "dset": "default",
    "channel": 0,
}
volume = load_2d_slices_at_time(images_path, t=1, do_normalize=True)
```

The HDF5 loader indexes the `default` dataset as
`[time, channel, z, y, x]`; `t` is one-based in the wrapper and `channel` is
zero-based. Use `dset="default"` because the image loader reads that dataset
directly, while the time-range helper reads the `dset` dictionary entry.
The optional normalization uses the 1st and 99.8th intensity percentiles.

Segmentation and tracking also require the corresponding trained model files,
dataset settings, and any required initial labels/coordinates. Review the
chosen notebook's paths and model names before execution.

## Environment

The modules import NumPy, SciPy, scikit-image, scikit-learn, TensorFlow,
StarDist, CSBDeep, Matplotlib, tifffile, Pillow, h5py, and tqdm. The upstream
project documents its installation and usage. The import list here is an
inventory of the local source, not a tested lockfile or a claim that the
latest releases of all packages can be combined. Use versions compatible
with the trained models and the local code.

For the already processed Worms 2–4 activity traces and correlation maps,
use the smaller self-contained
[Supplementary Fig. 3c,d package](../../Other_Codes/SuppFig3c_3d_Worm2to4_README.md).
It does not require rerunning image segmentation or tracking.
