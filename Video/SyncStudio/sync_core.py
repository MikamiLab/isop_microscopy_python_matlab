"""Auditable temporal alignment for fluorescence / brightfield display movies.

All internal frame indices are zero based. This module never infers acquisition
time from a movie's playback frame rate. It does not sort, repair or discard log
rows and it does not extrapolate outside manually supplied anchor endpoints.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def _integer(value: Any, label: str, minimum: int = 0) -> int:
    """Accept only exact integer values; never silently truncate a frame index."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an integer, not a boolean.")
    try:
        result = int(value)
        if isinstance(value, str):
            # A CSV integer may be written as 1.0, but never 1.5 or NaN.
            number = float(value.strip())
            if not np.isfinite(number) or number != result:
                raise ValueError
        elif value != result:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{label} must be an exact integer; received {value!r}.") from None
    if result < minimum:
        raise ValueError(f"{label} must be >= {minimum}; received {result}.")
    return result


def _times(values: Any, label: str, length: int | None = None) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError(f"{label} must be a non-empty one-dimensional array.")
    if length is not None and len(array) != length:
        raise ValueError(f"{label} contains {len(array)} entries; expected {length}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} contains a missing or non-finite timestamp.")
    invalid = np.flatnonzero(np.diff(array) <= 0)
    if len(invalid):
        i = int(invalid[0])
        raise ValueError(
            f"{label} must increase strictly: entries {i + 1} and {i + 2} "
            f"are {array[i]:.12g}, {array[i + 1]:.12g}. "
            "No rollover correction, sorting or duplicate removal was performed."
        )
    return array.copy()


@dataclass
class LogData:
    frame_ids: np.ndarray
    timestamps: np.ndarray
    relative_times: np.ndarray
    encoding: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def bind(
        self, video_frame_count: int, first_log_frame_id: int | None = None
    ) -> np.ndarray:
        """Bind AVI decoded ordinals to log frame IDs, without guessing.

        Automatic binding requires a contiguous, 0- or 1-based log and exactly
        the same number of rows as AVI frames. Explicit binding supports a
        contiguous AVI subset, but every requested frame ID must exist.

        Returns seconds relative to the FIRST SELECTED row, so the first AVI
        frame is always t=0. The source LogData remains unmodified.
        """
        count = _integer(video_frame_count, "Video frame count", 1)
        ids = np.asarray(self.frame_ids)
        times = _times(self.timestamps, "Log timestamps", len(ids))
        if ids.ndim != 1 or len(ids) == 0 or np.any(np.diff(ids) <= 0):
            raise ValueError("Log frame IDs must be a non-empty, strictly increasing sequence.")
        if first_log_frame_id is None:
            if len(ids) != count:
                raise ValueError(
                    f"Log has {len(ids)} rows, but AVI reports {count} frames. "
                    "Automatic binding is unsafe. Verify which log frame ID "
                    "corresponds to the first AVI frame, or explicitly use an "
                    "independently known acquisition rate."
                )
            if int(ids[0]) not in (0, 1) or np.any(np.diff(ids) != 1):
                raise ValueError(
                    "Automatic log binding requires contiguous frame IDs starting "
                    "at 0 or 1. Confirm the log frame ID for the first AVI frame."
                )
            selected = times
        else:
            start = _integer(first_log_frame_id, "First log frame ID", 0)
            wanted = start + np.arange(count, dtype=np.int64)
            positions = np.searchsorted(ids, wanted)
            present = positions < len(ids)
            if np.any(present):
                present[present] &= ids[positions[present]] == wanted[present]
            if not np.all(present):
                missing = wanted[~present]
                preview = ", ".join(str(int(v)) for v in missing[:5])
                raise ValueError(
                    f"Cannot bind AVI to log IDs {start}..{start + count - 1}: "
                    f"missing {len(missing)} frame ID(s), including {preview}. "
                    "No row-order substitution was made."
                )
            selected = times[positions]
        return (selected - selected[0]).astype(np.float64, copy=True)


def read_bf_log(path: str | Path) -> LogData:
    """Read the instrument CSV with UTF-8-SIG or CP932, validating key fields.

    The numeric ``timestamp`` column is treated as seconds. Its calendar/clock
    epoch is intentionally not guessed. Other columns are retained by name in
    diagnostics, but are not mistaken for synchronization trigger events.
    """
    source = Path(path)
    raw = source.read_bytes()
    decoded = None
    encoding = ""
    for candidate in ("utf-8-sig", "cp932"):
        try:
            decoded = raw.decode(candidate, errors="strict")
            encoding = candidate
            break
        except UnicodeDecodeError:
            continue
    if decoded is None:
        raise ValueError("Cannot decode log as UTF-8 or CP932. Save a copy as UTF-8 CSV.")
    reader = csv.DictReader(StringIO(decoded, newline=""))
    if not reader.fieldnames:
        raise ValueError("Log CSV has no header.")
    normalized = [name.strip().lower() for name in reader.fieldnames]
    if len(normalized) != len(set(normalized)):
        raise ValueError("Log CSV has duplicate column names.")
    columns = dict(zip(normalized, reader.fieldnames))
    for required in ("frame", "timestamp"):
        if required not in columns:
            raise ValueError(f"Log CSV must contain a '{required}' column.")
    frame_ids: list[int] = []
    timestamps: list[float] = []
    for row in reader:
        if row.get(None):
            raise ValueError(f"Log CSV line {reader.line_num} has more fields than its header.")
        raw_frame = row.get(columns["frame"])
        raw_time = row.get(columns["timestamp"])
        if raw_frame is None or raw_time is None or not str(raw_frame).strip() or not str(raw_time).strip():
            raise ValueError(f"Log CSV line {reader.line_num} is missing frame or timestamp.")
        try:
            # Decimal-looking integer strings are accepted without truncation.
            frame_number = float(raw_frame)
            frame_id = _integer(frame_number, f"Log frame on CSV line {reader.line_num}", 0)
            timestamp = float(raw_time)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid frame/timestamp on CSV line {reader.line_num}: {exc}") from None
        if not np.isfinite(timestamp):
            raise ValueError(f"Non-finite timestamp on CSV line {reader.line_num}.")
        frame_ids.append(frame_id)
        timestamps.append(timestamp)
    if not frame_ids:
        raise ValueError("Log CSV contains no data rows.")
    frames = np.asarray(frame_ids, dtype=np.int64)
    differences = np.diff(frames)
    bad = np.flatnonzero(differences <= 0)
    if len(bad):
        i = int(bad[0])
        raise ValueError(
            f"Log frame IDs must increase strictly: rows {i + 1} and {i + 2} "
            f"contain {frames[i]} and {frames[i + 1]}. No sorting was performed."
        )
    absolute = _times(timestamps, "Log timestamps")
    relative = absolute - absolute[0]
    dt = np.diff(absolute)
    diagnostics: dict[str, Any] = {
        "path": str(source),
        "rows": len(frames),
        "columns": list(reader.fieldnames),
        "frame_first": int(frames[0]),
        "frame_last": int(frames[-1]),
        "frame_ids_contiguous": bool(np.all(differences == 1)),
        "missing_frame_id_count": int(np.sum(differences - 1)),
        "timestamp_first": float(absolute[0]),
        "timestamp_last": float(absolute[-1]),
        "duration_seconds": float(relative[-1]),
        "timestamp_unit": "seconds (numeric log timestamp)",
        "timestamp_epoch": "not inferred",
        "encoding": encoding,
    }
    if len(dt):
        diagnostics.update({
            "dt_min_seconds": float(np.min(dt)),
            "dt_median_seconds": float(np.median(dt)),
            "dt_max_seconds": float(np.max(dt)),
            "dt_mean_seconds": float(np.mean(dt)),
            "mean_sampling_hz": float((len(frames) - 1) / relative[-1]),
            "median_sampling_hz": float(1.0 / np.median(dt)),
            "intervals_over_1_5x_median": int(np.count_nonzero(dt > 1.5 * np.median(dt))),
        })
    return LogData(frames, absolute, relative, encoding, diagnostics)


def make_uniform_times(frame_count: int, fps: float) -> np.ndarray:
    """Explicit acquisition-rate fallback. Never called implicitly for a video."""
    count = _integer(frame_count, "Frame count", 1)
    try:
        rate = float(fps)
    except (TypeError, ValueError):
        raise ValueError("Acquisition rate must be a finite positive number.") from None
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Acquisition rate must be a finite positive number.")
    return np.arange(count, dtype=np.float64) / rate


@dataclass(frozen=True)
class Anchor:
    fluo_frame: int
    bf_frame: int


@dataclass
class MappingResult:
    target_bf_time: np.ndarray
    bf_index: np.ndarray
    valid: np.ndarray
    residual_seconds: np.ndarray
    time_error_seconds: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


def build_mapping(
    fluo_count: int,
    bf_times: np.ndarray,
    anchors: Iterable[Anchor],
    mode: str = "piecewise",
    fluo_times: np.ndarray | None = None,
    extend_affine: bool = False,
) -> MappingResult:
    """Map fluorescence frame ordinals to nearest original BF frames.

    ``piecewise`` linearly interpolates between manual anchors, exactly passing
    through their BF timestamps. ``affine`` fits one positive-slope line by
    least squares. Both are limited to the first..last anchored FLUO frames.
    With ``fluo_times=None``, the independent axis is fluorescence frame index,
    not physical time. Otherwise the provided acquisition timestamps are used.

    Invalid rows have target=NaN, bf_index=-1 and error=NaN. No meaningful
    out-of-range target is clamped. Roundoff at a BF boundary is snapped within
    a 64-ULP-scaled tolerance. Equidistant BF candidates choose the earlier one.

    ``residual_seconds`` is fitted_target - observed_anchor_BF_time, in anchor
    input order. ``time_error_seconds`` is selected_BF_time - fitted_target.
    """
    count = _integer(fluo_count, "Fluorescence frame count", 2)
    bf = _times(bf_times, "BF acquisition times")
    if len(bf) < 2:
        raise ValueError("At least two brightfield frames are required for alignment.")
    if mode not in ("piecewise", "affine"):
        raise ValueError("Alignment mode must be 'piecewise' or 'affine'.")
    if fluo_times is None:
        x = np.arange(count, dtype=np.float64)
        axis_kind = "fluorescence_frame_index"
    else:
        x = _times(fluo_times, "Fluorescence acquisition times", count)
        axis_kind = "fluorescence_acquisition_seconds"
    anchor_list = list(anchors)
    if len(anchor_list) < 2:
        raise ValueError("At least two anchor pairs are required; mark a start and an end.")
    af_list: list[int] = []
    ab_list: list[int] = []
    for number, anchor in enumerate(anchor_list, 1):
        try:
            af = _integer(anchor.fluo_frame, f"Anchor {number} fluorescence index", 0)
            ab = _integer(anchor.bf_frame, f"Anchor {number} BF index", 0)
        except AttributeError:
            raise ValueError("Each anchor must be an Anchor(fluo_frame, bf_frame).") from None
        if af >= count or ab >= len(bf):
            raise ValueError(
                f"Anchor {number} is outside the videos: FLUO index {af} / {count}, "
                f"BF index {ab} / {len(bf)} (indices are 0 based)."
            )
        af_list.append(af)
        ab_list.append(ab)
    afs = np.asarray(af_list, dtype=np.int64)
    abs_ = np.asarray(ab_list, dtype=np.int64)
    if np.any(np.diff(afs) <= 0):
        raise ValueError("Anchor fluorescence indices must be unique and strictly increasing. Sort or correct the anchor table.")
    if np.any(np.diff(abs_) <= 0):
        raise ValueError("Anchor BF indices must increase strictly with fluorescence frames. Check reversed or duplicate time points.")
    ax, ay = x[afs], bf[abs_]
    target = np.full(count, np.nan, dtype=np.float64)
    covered = (np.arange(count) >= afs[0]) & (np.arange(count) <= afs[-1])
    slope: float | None = None
    if mode == "affine" and extend_affine:
        covered[:] = True
    if mode == "piecewise":
        target[covered] = np.interp(x[covered], ax, ay)
        fitted_anchors = ay.copy()
    else:
        center_x = float(np.mean(ax))
        center_y = float(np.mean(ay))
        centered = ax - center_x
        slope = float(np.dot(centered, ay - center_y) / np.dot(centered, centered))
        if not np.isfinite(slope) or slope <= 0:
            raise ValueError("The fitted time slope is not finite and positive. Check the anchor pairs.")
        target[covered] = center_y + slope * (x[covered] - center_x)
        fitted_anchors = center_y + slope * (ax - center_x)
    residuals = fitted_anchors - ay
    tolerance = max(1e-12, 64 * np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(bf)))))
    valid = covered & np.isfinite(target) & (target >= bf[0] - tolerance) & (target <= bf[-1] + tolerance)
    near_first = valid & (target < bf[0])
    near_last = valid & (target > bf[-1])
    target[near_first] = bf[0]
    target[near_last] = bf[-1]
    target[~valid] = np.nan
    indices = np.full(count, -1, dtype=np.int64)
    error = np.full(count, np.nan, dtype=np.float64)
    if np.any(valid):
        wanted = target[valid]
        right = np.searchsorted(bf, wanted, side="left")
        right = np.minimum(right, len(bf) - 1)
        left = np.maximum(0, right - 1)
        delta_left = np.abs(wanted - bf[left])
        delta_right = np.abs(bf[right] - wanted)
        selected = np.where(delta_left <= delta_right + tolerance, left, right)
        indices[valid] = selected
        error[valid] = bf[selected] - wanted
    diagnostics: dict[str, Any] = {
        "mode": mode,
        "independent_axis": axis_kind,
        "anchor_count": len(anchor_list),
        "first_anchored_fluo_index0": int(afs[0]),
        "last_anchored_fluo_index0": int(afs[-1]),
        "valid_frame_count": int(np.count_nonzero(valid)),
        "invalid_frame_count": int(np.count_nonzero(~valid)),
        "anchor_rms_residual_seconds": float(np.sqrt(np.mean(residuals ** 2))),
        "anchor_max_abs_residual_seconds": float(np.max(np.abs(residuals))),
        "max_abs_selection_error_seconds": float(np.max(np.abs(error[valid]))) if np.any(valid) else None,
        "nearest_tie_rule": "earlier_BF_frame",
        "boundary_roundoff_tolerance_seconds": tolerance,
        "extrapolation": bool(mode == "affine" and extend_affine),
    }
    if slope is not None:
        diagnostics["affine_slope_seconds_per_independent_axis_unit"] = slope
        diagnostics["affine_intercept_seconds"] = center_y - slope * center_x
    return MappingResult(target, indices, valid, residuals, error, diagnostics)


def mapping_rows(
    result: MappingResult,
    bf_times: np.ndarray,
    fluo_times: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Return JSON/CSV-safe audit rows, retaining explicit invalid rows.

    Every row identifies both index bases. Invalid BF index is -1 and all other
    BF fields are None (empty CSV cell), never an apparently valid frame 0/1.
    Optional fluorescence times are reported relative to their first entry.
    """
    bf = _times(bf_times, "BF acquisition times")
    count = len(result.target_bf_time)
    if any(len(v) != count for v in (result.bf_index, result.valid, result.time_error_seconds)):
        raise ValueError("Mapping arrays have inconsistent lengths.")
    ft = None if fluo_times is None else _times(fluo_times, "Fluorescence acquisition times", count)
    rows: list[dict[str, Any]] = []
    for i in range(count):
        valid = bool(result.valid[i])
        index = int(result.bf_index[i])
        if valid and not 0 <= index < len(bf):
            raise ValueError(f"Valid mapping row {i} refers to an out-of-range BF frame {index}.")
        row: dict[str, Any] = {
            "fluo_index0": i,
            "fluo_frame1": i + 1,
            "bf_index0": index if valid else -1,
            "bf_frame1": index + 1 if valid else None,
            "target_bf_relative_s": float(result.target_bf_time[i]) if valid else None,
            "selected_bf_relative_s": float(bf[index]) if valid else None,
            "selection_error_s": float(result.time_error_seconds[i]) if valid else None,
            "valid": valid,
        }
        if ft is not None:
            row["fluo_acquisition_relative_s"] = float(ft[i] - ft[0])
        rows.append(row)
    return rows
