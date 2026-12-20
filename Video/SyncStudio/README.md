# Sync Studio 2.0.1

A local workbench for aligning bright-field videos with fluorescence three-view movies and exporting synchronized displays. The interface is in Japanese. This source package includes the v2.0.1 confirmation-panel patch and a reproducible synthetic demonstration.

## Relation to the manuscript

| Current manuscript item | Individual | Fluorescence time-axis file |
|---|---|---|
| Supplementary Movie 6 | Tardigrade 2 (T2) | `timestamps/T2_volume_times.csv` |
| Supplementary Movie 7 | Tardigrade 3 (T3) | `timestamps/T3_volume_times.csv` |
| Supplementary Fig. 10e–f | T2 and T3 muscle time series | Same fluorescence acquisition time axes |

The `rank2 / T2` and `rank5 / T3` preset names retain the original recording aliases. The source code supports the alignment and export workflow for these recordings. This repository package does **not** contain the final experimental `session.json`, `frame_map.csv` or `export_metadata.json` for Movies 6 and 7. Their actual selected behavioral events, model, fitted offset and scale, spatial settings and export settings therefore cannot be recovered from this package alone. No new reproduction of those experimental movies is claimed here.

Source movies, experimental bright-field logs and personal project files are excluded. Preset paths point to generic local `inputs/T2/` and `inputs/T3/` folders. Use the file chooser to select your own inputs. The publication package contains no recording-specific start-frame hints.

## Windows setup and demonstration

Use 64-bit Python 3.10–3.13. From this directory, run `setup_windows.bat` to create an isolated `.venv` and install the pinned requirements. Then run `run_demo.bat`. On first launch, it generates the synthetic videos, a bright-field timestamp log, a fluorescence time-axis CSV and a project JSON under `demo/`. These files contain no research images. `run_studio.bat` opens the application for user-supplied recordings.

The equivalent commands are

```bat
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe create_demo.py
.venv\Scripts\python.exe studio.py --project demo\demo_project.json
```

For a custom demonstration folder, pass `--output-dir` to `create_demo.py`. Existing generated files are retained unless `--overwrite-generated` is explicitly supplied. The synthetic fluorescence video's playback rate intentionally differs from its physical sampling interval, exercising the separation of playback time and acquisition time.

## Inputs and time axes

Each recording requires a bright-field video, its frame-indexed timestamp log, a fluorescence three-view video and its per-volume acquisition times. Match every video frame to its corresponding log entry before alignment. The software rejects ambiguous frame-count or index mismatches. A manual acquisition-rate fallback exists for exploratory use and is selected explicitly.

The supplied fluorescence time-axis files each contain 600 volumes. The first-to-last elapsed times are 58.515727043151855 s for T2 and 58.51575708389282 s for T3. They were retained from the supplied Sync Studio archive and independently checked against the time-series tables in [`tardigrade_supplementary`](../../tardigrade_supplementary/).

The included raw camera timestamp files are byte-for-byte copies of the matching files in that dataset. For these recordings, the conversion skips the first six metadata values, takes the first timestamp in each successive group of 15 camera frames, subtracts the first selected timestamp and converts microseconds to seconds. The resulting 600 values match each supplied volume-time CSV exactly. The selected camera timestamp is the reference assigned to a volume. It does not imply that all voxels within that volume were imaged simultaneously. Verify the acquisition and reconstruction scheme before applying this conversion to other recordings.

For publication export, the program checks that the fluorescence MP4 sample count and presentation timestamps agree with the supplied volume times. The timestamp comparison tolerance is 2 microseconds. This is a file-timing consistency check and does not measure the physical alignment accuracy between modalities.

## Temporal correspondence

Select corresponding frames using identifiable behavioral events. Review the beginning, middle and end of the record and any other distinct events. The saved anchor pairs use zero-based frame indices; the user interface displays one-based frame numbers.

The code provides two correspondence models

- `affine` fits one positive-slope least-squares line to the selected anchor pairs. With measured fluorescence times, the mapping is `target_bf_time_s = offset_s + scale * fluorescence_time_s`.
- `piecewise` linearly interpolates target times between adjacent anchor pairs.

These are software options. The distributed code does not establish which model or coefficient values were used for the final experimental movies. Affine extrapolation beyond the first and last anchors requires explicit selection. Target times outside the bright-field record remain invalid.

At each mapped fluorescence volume time, the program selects the existing bright-field frame with the nearest logged timestamp. An exact tie selects the earlier frame. It performs no temporal interpolation of image pixels. The full publication export requires valid correspondence for every fluorescence frame.

Two errors are recorded separately. Anchor residuals describe the difference between the fitted target time and each manually selected anchor time. Frame-selection errors describe the difference between a mapped target time and the selected bright-field timestamp. Neither independently measures the uncertainty in identifying the same biological event, and neither establishes hardware synchronization.

## Spatial comparison and export

Use the fluorescence XY region for visual comparison. The preview supports bright-field flips, rotation, scale, translation, gains and blending. Verify the suggested XY crop against the displayed source layout. Existing references to a “Movie 5” layout describe the layout template used for comparison; the additional T2 and T3 recordings are Movies 6 and 7 in the current manuscript.

The publication compositor places the full fluorescence three-view image on the left and the whole bright-field field of view on the right. It applies the selected bright-field orientation when enabled and scales that full view for display. Preview gains, translation and the XY comparison crop are not applied to this publication composition. Input recordings are read without modification.

Full publication export produces

| File | Content |
|---|---|
| `combined_lossless_RGB.mp4` | Lossless RGB encoding of the composed decoded source frames. Spatial resizing or rotation used for composition is already included. |
| `combined_submission.mp4` | H.264/yuv420p export with the requested size limit, default 30,000,000 bytes. |
| `frame_map.csv` | Fluorescence indices and times, selected bright-field indices and timestamps, target times, selection errors, output presentation timestamps and frame durations. |
| `tracking_log_aligned.csv` | Original bright-field log rows within the fitted fluorescence interval, with derived aligned-time columns. No new animal-speed calculation is performed. |
| `session.json` | Anchors, model and timing settings, image-view settings and source information. |
| `export_metadata.json` | Export settings and numerical verification results. |
| `preview_first_frame.png` | The first composed frame. |

The two MP4 outputs use the fluorescence acquisition-time spacing with a microsecond time base. Their sample counts and presentation timestamps are checked after encoding. The final frame receives a display hold derived from the available volume intervals. That hold is an export convention rather than an independently measured acquisition end time. Outputs marked `INCOMPLETE.txt` are unfinished.

## Tests and verified scope

Run `verify_install.bat` on Windows, or run

```sh
python -m unittest discover -s tests -v
```

For headless Linux testing, set `QT_QPA_PLATFORM=offscreen`. The GUI integration tests generate their own synthetic demonstration in a temporary directory. Tests cover timestamp mapping, nearest-frame selection, invalid-input handling, image transformations, export guards, GUI load/save/export, and a 600-frame synthetic export using the T2 acquisition times. The latter checks all lossless RGB frames, MP4 timestamps and a size-limited compressed output.

This publication preparation was tested on Linux with Python 3.12.16 and the exact versions in `requirements.txt`. The suite ran 55 tests, with 54 passing and one explicitly skipped because the original experimental bright-field logs are excluded. Offscreen Qt GUI tests passed. Windows execution, real experimental video decoding, the final behavioral correspondence and the final compressed experimental movies were not tested in this environment.

## Source and package changes

The base source was `BF_Fluorescence_SyncStudio_v2_20261214.zip`; `studio.py` and its confirmation-guard test came from `SyncStudio_v2.0.1_confirmation_patch.zip`. The confirmation requirements from that patch remain active. Publication preparation replaces personal paths with local input placeholders, removes the unverified start-frame hints, generates demo files on demand, and makes the tests independent of bundled experiment logs or demo binaries. Core timing, image-composition and export algorithms are unchanged from those supplied sources.
